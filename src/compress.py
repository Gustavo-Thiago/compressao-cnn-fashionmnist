"""Etapa 2 – Gera as versões otimizadas do modelo a partir do baseline FP32.

Configurações (todas partem do MESMO baseline e usam o MESMO protocolo de ajuste fino):
  Poda não estruturada (magnitude global, L1)  : 50%, 70%, 90% dos pesos  + 3 épocas de FT
  Poda estruturada (canais, norma L2 de grupo)  : 30%, 50%, 70% dos canais + 5 épocas de FT
  Controle                                       : baseline + 5 épocas de FT (sem poda)
  Quantização dinâmica INT8                      : apenas camadas Linear (pesos INT8)
  Quantização estática pós-treino (PTQ) INT8     : pesos e ativações INT8, calibração
  Treino ciente de quantização (QAT) INT8        : 3 épocas de FT com fake-quant
  Combinado                                      : poda estruturada 50% + PTQ INT8

Também gera duas varreduras baratas (sem ajuste fino) para análise de sensibilidade:
  - acurácia x esparsidade (poda não estruturada, 0% a 95%)
  - acurácia x bits (quantização simulada só dos pesos: 8, 6, 4, 3 e 2 bits)

Todos os modelos finais são exportados em TorchScript congelado (torch.jit.freeze),
que é o artefato de implantação medido pelo benchmark em condições idênticas.

Uso: python src/compress.py
"""
from __future__ import annotations

import copy
import json
import os
import sys
import time
import warnings

import pandas as pd
import torch
import torch.nn as nn
import torch.nn.utils.prune as prune
import torch_pruning as tp
from torch.ao.quantization import (get_default_qat_qconfig_mapping, get_default_qconfig_mapping,
                                   quantize_dynamic)
from torch.ao.quantization.quantize_fx import convert_fx, prepare_fx, prepare_qat_fx

sys.path.insert(0, os.path.dirname(__file__))
from data import obter_tensores  # noqa: E402
from model import ResNetCompacta, contar_parametros  # noqa: E402
from train_utils import acuracia, fixar_semente, treinar  # noqa: E402

warnings.filterwarnings("ignore")
torch.backends.quantized.engine = "x86"
EXEMPLO = (torch.randn(1, 1, 28, 28),)
SEED = 42
LOG = []


def log(msg: str) -> None:
    print(msg, flush=True)
    LOG.append(msg)


def carregar_baseline(largura: int = 16) -> nn.Module:
    m = ResNetCompacta(largura)
    m.load_state_dict(torch.load("modelos/baseline_fp32.pt"))
    return m.eval()


def exportar(model: nn.Module, nome: str, meta: dict) -> None:
    """Exporta TorchScript congelado (artefato de implantação) + metadados."""
    model.eval()
    with torch.no_grad():
        ts = torch.jit.trace(model, EXEMPLO[0])
        ts = torch.jit.freeze(ts)
    torch.jit.save(ts, f"modelos/{nome}.ts")
    with open(f"modelos/{nome}.json", "w") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    log(f"  -> exportado modelos/{nome}.ts")


def camadas_podaveis(model: nn.Module):
    return [(m, "weight") for m in model.modules() if isinstance(m, (nn.Conv2d, nn.Linear))]


def esparsidade(model: nn.Module) -> float:
    tot = nz = 0
    for m, _ in camadas_podaveis(model):
        tot += m.weight.numel()
        nz += int((m.weight != 0).sum())
    return 1 - nz / tot


def macs_params(model: nn.Module) -> tuple[int, int]:
    macs, params = tp.utils.count_ops_and_params(copy.deepcopy(model).eval(), EXEMPLO[0])
    return int(macs), int(params)


# ----------------------------------------------------------------------------- poda não estruturada
def poda_nao_estruturada(base: nn.Module, taxa: float) -> nn.Module:
    m = copy.deepcopy(base)
    prune.global_unstructured(camadas_podaveis(m), pruning_method=prune.L1Unstructured, amount=taxa)
    return m  # máscaras ativas (forward pre-hook mantém os pesos podados em zero durante o FT)


def tornar_permanente(m: nn.Module) -> nn.Module:
    for mod, nome in camadas_podaveis(m):
        if prune.is_pruned(mod):
            prune.remove(mod, nome)
    return m


# ----------------------------------------------------------------------------- poda estruturada
def poda_estruturada(base: nn.Module, taxa: float) -> nn.Module:
    m = copy.deepcopy(base).eval()
    imp = tp.importance.GroupMagnitudeImportance(p=2)  # norma L2 do grupo de parâmetros acoplados
    pruner = tp.pruner.MagnitudePruner(m, EXEMPLO[0], importance=imp, pruning_ratio=taxa,
                                       ignored_layers=[m.fc], round_to=None)
    pruner.step()  # remove fisicamente os canais (o grafo de dependências trata os atalhos residuais)
    return m


# ----------------------------------------------------------------------------- quantização
def calibrar(m: nn.Module, X: torch.Tensor, n: int) -> None:
    g = torch.Generator().manual_seed(SEED)
    idx = torch.randperm(len(X), generator=g)[:n]
    with torch.no_grad():
        for i in range(0, n, 256):
            m(X[idx[i:i + 256]])


def ptq_int8(float_model: nn.Module, X_calib: torch.Tensor, n_calib: int = 2048) -> nn.Module:
    m = copy.deepcopy(float_model).eval()
    qmap = get_default_qconfig_mapping("x86")  # pesos INT8 por canal (simétrico) + ativações UINT8 por tensor
    preparado = prepare_fx(m, qmap, EXEMPLO)    # funde Conv+BN+ReLU e insere observadores
    calibrar(preparado, X_calib, n_calib)       # coleta faixas (min/max via histograma) das ativações
    return convert_fx(preparado)                # calcula scale/zero-point e gera kernels INT8


def qat_int8(float_model: nn.Module, dados: dict, epocas: int = 3, lr: float = 0.005) -> nn.Module:
    m = copy.deepcopy(float_model).train()
    qmap = get_default_qat_qconfig_mapping("x86")
    preparado = prepare_qat_fx(m, qmap, EXEMPLO)  # insere fake-quant: o treino "enxerga" o erro de arredondamento
    preparado, hist = treinar(preparado, dados, epocas, lr, seed=SEED, nome="QAT INT8")
    pd.DataFrame(hist).to_csv("resultados/historico_qat.csv", index=False)
    return convert_fx(preparado.eval())


@torch.no_grad()
def quantizar_pesos_simulado(base: nn.Module, bits: int) -> nn.Module:
    """Fake-quant só dos pesos, simétrica por canal de saída (ativações em FP32)."""
    m = copy.deepcopy(base)
    qmax = 2 ** (bits - 1) - 1
    for mod, _ in camadas_podaveis(m):
        w = mod.weight
        eixo = tuple(range(1, w.dim()))
        escala = w.abs().amax(dim=eixo, keepdim=True).clamp(min=1e-12) / qmax
        mod.weight.copy_(torch.clamp(torch.round(w / escala), -qmax - 1, qmax) * escala)
    return m


# ----------------------------------------------------------------------------- principal
def main():
    torch.set_num_threads(2)
    os.makedirs("resultados", exist_ok=True)
    fixar_semente(SEED)
    dados = obter_tensores()
    Xte, yte = dados["test"]
    base = carregar_baseline()
    macs0, params0 = macs_params(base)
    log(f"Baseline: acc_val={acuracia(base, *dados['val']):.4f} acc_teste={acuracia(base, Xte, yte):.4f} "
        f"MACs={macs0/1e6:.2f}M params={params0:,}")
    registro = {}  # nome -> metadados

    def meta(nome, descricao, tecnica, modelo_float=None, **extra):
        d = {"nome": nome, "descricao": descricao, "tecnica": tecnica}
        if modelo_float is not None:
            mc, pr = macs_params(modelo_float)
            d.update({"macs": mc, "params": pr,
                      "params_nao_nulos": contar_parametros(modelo_float, True),
                      "esparsidade": esparsidade(modelo_float)})
        d.update(extra)
        registro[nome] = d
        return d

    # 0) baseline
    exportar(base, "baseline_fp32", meta("baseline_fp32", "Original FP32", "Baseline", base))

    # 0b) controle: baseline + 5 épocas de FT (isola o efeito do ajuste fino extra)
    t = time.time()
    ctrl, hist = treinar(copy.deepcopy(base), dados, 5, 0.02, seed=SEED, nome="controle FT")
    pd.DataFrame(hist).to_csv("resultados/historico_controle.csv", index=False)
    exportar(ctrl, "controle_ft_fp32", meta("controle_ft_fp32", "Baseline + 5 ép. FT (controle)",
                                            "Controle", ctrl, tempo_otimizacao_s=time.time() - t))

    # 1) varredura de esparsidade SEM ajuste fino (sensibilidade)
    linhas = []
    for s in [0.0, 0.3, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95]:
        m = tornar_permanente(poda_nao_estruturada(base, s)) if s > 0 else base
        linhas.append({"esparsidade": s, "acc_val": acuracia(m, *dados["val"]),
                       "acc_teste": acuracia(m, Xte, yte)})
        log(f"  varredura poda s={s:.2f} acc_teste={linhas[-1]['acc_teste']:.4f}")
    pd.DataFrame(linhas).to_csv("resultados/varredura_esparsidade_sem_ft.csv", index=False)

    # 2) poda não estruturada + FT (3 épocas)
    for s in [0.5, 0.7, 0.9]:
        t = time.time()
        m = poda_nao_estruturada(base, s)
        m, hist = treinar(m, dados, 3, 0.01, seed=SEED, nome=f"poda NE {int(s*100)}%")
        m = tornar_permanente(m)
        nome = f"poda_ne{int(s*100)}_fp32"
        pd.DataFrame(hist).to_csv(f"resultados/historico_{nome}.csv", index=False)
        log(f"  {nome}: esparsidade real={esparsidade(m):.3f}")
        exportar(m, nome, meta(nome, f"Poda não estruturada {int(s*100)}% + FT", "Poda não estruturada",
                               m, tempo_otimizacao_s=time.time() - t))

    # 3) poda estruturada + FT (5 épocas)
    podados = {}
    for s in [0.3, 0.5, 0.7]:
        t = time.time()
        m = poda_estruturada(base, s)
        acc_sem_ft = acuracia(m, Xte, yte)
        m, hist = treinar(m, dados, 5, 0.02, seed=SEED, nome=f"poda E {int(s*100)}%")
        nome = f"poda_e{int(s*100)}_fp32"
        pd.DataFrame(hist).to_csv(f"resultados/historico_{nome}.csv", index=False)
        podados[s] = m
        exportar(m, nome, meta(nome, f"Poda estruturada {int(s*100)}% canais + FT", "Poda estruturada", m,
                               acc_teste_sem_ft=acc_sem_ft, tempo_otimizacao_s=time.time() - t))

    # 4) quantização dinâmica INT8 (só Linear)
    t = time.time()
    qd = quantize_dynamic(copy.deepcopy(base), {nn.Linear}, dtype=torch.qint8)
    exportar(qd, "quant_dinamica_int8", meta("quant_dinamica_int8", "Quantização dinâmica INT8 (Linear)",
                                             "Quantização", None, macs=macs0, params=params0,
                                             tempo_otimizacao_s=time.time() - t))

    # 5) PTQ estática INT8 — com varredura do tamanho do conjunto de calibração
    linhas = []
    for n in [32, 256, 2048]:
        q = ptq_int8(base, dados["train"][0], n)
        linhas.append({"n_calibracao": n, "acc_val": acuracia(q, *dados["val"]),
                       "acc_teste": acuracia(q, Xte, yte)})
        log(f"  PTQ calib={n}: acc_teste={linhas[-1]['acc_teste']:.4f}")
    pd.DataFrame(linhas).to_csv("resultados/varredura_calibracao_ptq.csv", index=False)
    t = time.time()
    q = ptq_int8(base, dados["train"][0], 2048)
    exportar(q, "ptq_int8", meta("ptq_int8", "PTQ estática INT8", "Quantização", None,
                                 macs=macs0, params=params0, tempo_otimizacao_s=time.time() - t))

    # 6) QAT INT8 (3 épocas)
    t = time.time()
    qq = qat_int8(base, dados)
    exportar(qq, "qat_int8", meta("qat_int8", "QAT INT8 (3 ép.)", "Quantização", None,
                                  macs=macs0, params=params0, tempo_otimizacao_s=time.time() - t))

    # 7) combinado: poda estruturada 50% + PTQ INT8
    t = time.time()
    comb = ptq_int8(podados[0.5], dados["train"][0], 2048)
    mc, pr = macs_params(podados[0.5])
    exportar(comb, "poda_e50_ptq_int8", meta("poda_e50_ptq_int8", "Poda estruturada 50% + PTQ INT8",
                                             "Combinado", None, macs=mc, params=pr,
                                             tempo_otimizacao_s=time.time() - t))

    # 8) varredura de bits (quantização simulada só dos pesos, sem FT)
    linhas = [{"bits": 32, "acc_teste": acuracia(base, Xte, yte)}]
    for b in [8, 6, 4, 3, 2]:
        linhas.append({"bits": b, "acc_teste": acuracia(quantizar_pesos_simulado(base, b), Xte, yte)})
        log(f"  pesos {b} bits: acc_teste={linhas[-1]['acc_teste']:.4f}")
    pd.DataFrame(linhas).to_csv("resultados/varredura_bits_pesos.csv", index=False)

    with open("resultados/registro_modelos.json", "w") as f:
        json.dump(registro, f, indent=2, ensure_ascii=False)
    with open("resultados/log_compress.txt", "w") as f:
        f.write("\n".join(LOG))


if __name__ == "__main__":
    main()
