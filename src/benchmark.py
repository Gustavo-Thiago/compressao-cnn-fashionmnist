"""Etapa 3 – Benchmark de todos os modelos exportados, em condições equivalentes.

Cada modelo (TorchScript congelado) é medido em um PROCESSO NOVO, com o mesmo número de
threads, a mesma entrada e a mesma ordem de medições, para que memória e caches de um
modelo não contaminem o outro. Métricas:
  - acurácia e F1-macro no teste (10.000 imagens) + IC 95% por bootstrap
  - teste de McNemar (exato) contra o baseline: a diferença de acertos é significativa?
  - tamanho do arquivo de implantação (.ts) e tamanho comprimido (gzip)
  - latência com lote 1 (mediana e p95 em ms; 5 rodadas x 300 inferências por execução)
  - throughput com lote 256 (imagens/s; 5 rodadas x 10 lotes)
  - memória: aumento de RSS ao carregar o modelo e pico durante a inferência com lote 256

Uso: python src/benchmark.py              (todos os modelos, 1 e 2 threads, 3 repetições em ordem aleatória)
     python src/benchmark.py --worker NOME --threads 1   (uso interno)
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import resource
import subprocess
import sys
import time

import numpy as np

ORDEM = ["baseline_fp32", "controle_ft_fp32",
         "poda_ne50_fp32", "poda_ne70_fp32", "poda_ne90_fp32",
         "poda_e30_fp32", "poda_e50_fp32", "poda_e70_fp32",
         "quant_dinamica_int8", "ptq_int8", "qat_int8", "poda_e50_ptq_int8"]


def rss_mb() -> float:
    import psutil
    return psutil.Process().memory_info().rss / 2**20


def worker(nome: str, threads: int, salvar_preds: bool = True) -> dict:
    import torch
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    torch.backends.quantized.engine = "x86"
    torch.manual_seed(0)
    lote = torch.randn(256, 1, 28, 28)
    um = torch.randn(1, 1, 28, 28)
    caminho = f"modelos/{nome}.ts"
    r = {"nome": nome, "threads": threads}

    # --- memória (medida antes de qualquer outra coisa) ---
    rss0 = rss_mb()
    model = torch.jit.load(caminho).eval()
    r["mem_modelo_mb"] = rss_mb() - rss0
    with torch.no_grad():
        for _ in range(3):
            model(lote)
    pico = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024  # KB -> MB (Linux)
    r["mem_pico_inferencia_mb"] = max(pico - rss0, 0.0)

    # --- tamanho ---
    r["tamanho_mb"] = os.path.getsize(caminho) / 2**20
    with open(caminho, "rb") as f:
        r["tamanho_gzip_mb"] = len(gzip.compress(f.read(), 9)) / 2**20

    with torch.no_grad():
        # --- latência, lote 1 ---
        for _ in range(50):
            model(um)
        tempos, medianas = [], []
        for _ in range(5):
            rod = []
            for _ in range(300):
                t = time.perf_counter()
                model(um)
                rod.append((time.perf_counter() - t) * 1e3)
            tempos += rod
            medianas.append(np.median(rod))
        r["lat_mediana_ms"] = float(np.median(tempos))
        r["lat_p95_ms"] = float(np.percentile(tempos, 95))
        r["lat_media_rodadas_ms"] = float(np.mean(medianas))
        r["lat_dp_rodadas_ms"] = float(np.std(medianas, ddof=1))

        # --- throughput, lote 256 ---
        for _ in range(3):
            model(lote)
        thr = []
        for _ in range(5):
            t = time.perf_counter()
            for _ in range(10):
                model(lote)
            thr.append(2560 / (time.perf_counter() - t))
        r["throughput_img_s"] = float(np.mean(thr))
        r["throughput_dp"] = float(np.std(thr, ddof=1))

        # --- predições no teste (para acurácia, F1, IC e McNemar) ---
        if threads == 1 and salvar_preds:
            sys.path.insert(0, os.path.dirname(__file__))
            from data import obter_tensores
            Xte, _ = obter_tensores()["test"]
            preds = torch.cat([model(Xte[i:i + 500]).argmax(1) for i in range(0, len(Xte), 500)])
            os.makedirs("resultados/preds", exist_ok=True)
            np.save(f"resultados/preds/{nome}.npy", preds.numpy())
    return r


def estatisticas(nomes: list[str]) -> list[dict]:
    from scipy.stats import binomtest
    from sklearn.metrics import f1_score
    sys.path.insert(0, os.path.dirname(__file__))
    from data import carregar_arrays
    y = carregar_arrays()[3]
    base = np.load("resultados/preds/baseline_fp32.npy") == y
    rng = np.random.default_rng(0)
    idx_boot = rng.integers(0, len(y), (2000, len(y)))
    saida = []
    for n in nomes:
        p = np.load(f"resultados/preds/{n}.npy")
        ok = p == y
        boot = ok[idx_boot].mean(1)
        b01 = int((base & ~ok).sum())   # baseline acerta, modelo erra
        b10 = int((~base & ok).sum())   # baseline erra, modelo acerta
        pval = binomtest(b01, b01 + b10, 0.5).pvalue if b01 + b10 > 0 else 1.0
        saida.append({"nome": n, "acuracia": ok.mean(), "ic95_inf": np.percentile(boot, 2.5),
                      "ic95_sup": np.percentile(boot, 97.5),
                      "f1_macro": f1_score(y, p, average="macro"),
                      "mcnemar_b01": b01, "mcnemar_b10": b10, "mcnemar_p": pval})
    return saida


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker")
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--repeticoes", type=int, default=3)
    ap.add_argument("--sem-preds", action="store_true")
    a = ap.parse_args()
    if a.worker:
        print(json.dumps(worker(a.worker, a.threads, not a.sem_preds)))
        return

    import pandas as pd
    nomes = [n for n in ORDEM if os.path.exists(f"modelos/{n}.ts")]
    # R repetições independentes, em ORDEM ALEATÓRIA, para que a posição de um modelo na fila
    # (aquecimento da CPU, estado do sistema) não favoreça nenhum deles.
    tarefas = [(n, t, r) for r in range(a.repeticoes) for t in (1, 2) for n in nomes]
    np.random.default_rng(123).shuffle(tarefas)
    linhas = []
    for i, (n, threads, rep) in enumerate(tarefas, 1):
        cmd = [sys.executable, __file__, "--worker", n, "--threads", str(threads)]
        if rep > 0:
            cmd.append("--sem-preds")
        out = subprocess.run(cmd, capture_output=True, text=True, check=True)
        r = json.loads(out.stdout.strip().splitlines()[-1])
        r["repeticao"] = rep
        linhas.append(r)
        print(f"({i}/{len(tarefas)}) [{threads}t rep{rep}] {n:22s} lat={r['lat_mediana_ms']:.3f} ms  "
              f"thr={r['throughput_img_s']:.0f} img/s", flush=True)
    bruto = pd.DataFrame(linhas)
    bruto.to_csv("resultados/benchmark_bruto.csv", index=False)
    g = bruto.groupby(["nome", "threads"])
    bench = g.agg(lat_mediana_ms=("lat_mediana_ms", "median"), lat_p95_ms=("lat_p95_ms", "median"),
                  lat_min_rep_ms=("lat_mediana_ms", "min"), lat_max_rep_ms=("lat_mediana_ms", "max"),
                  throughput_img_s=("throughput_img_s", "median"),
                  throughput_min=("throughput_img_s", "min"), throughput_max=("throughput_img_s", "max"),
                  mem_modelo_mb=("mem_modelo_mb", "median"),
                  mem_pico_inferencia_mb=("mem_pico_inferencia_mb", "median"),
                  tamanho_mb=("tamanho_mb", "first"), tamanho_gzip_mb=("tamanho_gzip_mb", "first")
                  ).reset_index()

    est = pd.DataFrame(estatisticas(nomes))
    reg = json.load(open("resultados/registro_modelos.json"))
    meta = pd.DataFrame([{k: v for k, v in reg[n].items()} for n in nomes])
    b1 = bench[bench.threads == 1].drop(columns="threads")
    b2 = bench[bench.threads == 2][["nome", "lat_mediana_ms", "throughput_img_s"]].rename(
        columns={"lat_mediana_ms": "lat_mediana_ms_2t", "throughput_img_s": "throughput_img_s_2t"})
    tab = meta.merge(est, on="nome").merge(b1, on="nome").merge(b2, on="nome")
    ref = tab[tab.nome == "baseline_fp32"].iloc[0]
    tab["delta_acc_pp"] = (tab.acuracia - ref.acuracia) * 100
    tab["compressao_x"] = ref.tamanho_mb / tab.tamanho_mb
    tab["compressao_gzip_x"] = ref.tamanho_gzip_mb / tab.tamanho_gzip_mb
    tab["speedup_lat_x"] = ref.lat_mediana_ms / tab.lat_mediana_ms
    tab["speedup_thr_x"] = tab.throughput_img_s / ref.throughput_img_s
    tab["reducao_macs_x"] = ref.macs / tab.macs
    tab.to_csv("resultados/resultados_finais.csv", index=False)
    print(tab[["nome", "acuracia", "delta_acc_pp", "mcnemar_p", "tamanho_mb", "compressao_x",
               "lat_mediana_ms", "speedup_lat_x", "throughput_img_s", "speedup_thr_x"]].to_string())


if __name__ == "__main__":
    main()
