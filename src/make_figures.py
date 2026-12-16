"""Etapa 4 – Gera todas as figuras e tabelas usadas no relatório e nos slides.

Uso: python src/make_figures.py   (lê resultados/*.csv e grava figuras/*.png)
"""
from __future__ import annotations

import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

sys.path.insert(0, os.path.dirname(__file__))
from data import CLASSES, carregar_arrays  # noqa: E402

os.makedirs("figuras", exist_ok=True)
TXT, TXT2, GRADE = "#191919", "#666666", "#e6e6e6"
COR = {"Baseline": "#4d4d4d", "Controle": "#9a9a9a", "Poda não estruturada": "#257de0",
       "Poda estruturada": "#f47230", "Quantização": "#00a888", "Combinado": "#6a4ce2"}
MARC = {"Baseline": "o", "Controle": "o", "Poda não estruturada": "s", "Poda estruturada": "D",
        "Quantização": "^", "Combinado": "*"}
ROTULO = {"baseline_fp32": "Baseline FP32", "controle_ft_fp32": "Controle (+FT)",
          "poda_ne50_fp32": "Poda NE 50%", "poda_ne70_fp32": "Poda NE 70%",
          "poda_ne90_fp32": "Poda NE 90%", "poda_e30_fp32": "Poda E 30%",
          "poda_e50_fp32": "Poda E 50%", "poda_e70_fp32": "Poda E 70%",
          "quant_dinamica_int8": "Quant. dinâmica", "ptq_int8": "PTQ INT8",
          "qat_int8": "QAT INT8", "poda_e50_ptq_int8": "Poda E 50% + PTQ"}
plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#bbbbbb", "axes.labelcolor": TXT,
                     "xtick.color": TXT2, "ytick.color": TXT2, "axes.titlesize": 11,
                     "axes.titleweight": "bold", "axes.spines.top": False,
                     "axes.spines.right": False, "font.family": "DejaVu Sans"})


def salvar(fig, nome):
    fig.savefig(f"figuras/{nome}.png", dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("figuras/" + nome + ".png")


def grade(ax, eixo="y"):
    ax.grid(axis=eixo, color=GRADE, lw=0.8)
    ax.set_axisbelow(True)


# 1) amostras do conjunto de dados --------------------------------------------------------------
def fig_amostras():
    xtr, ytr, _, _ = carregar_arrays()
    fig, axs = plt.subplots(2, 10, figsize=(11, 2.6))
    for c in range(10):
        idx = np.where(ytr == c)[0][:2]
        for r in range(2):
            axs[r, c].imshow(xtr[idx[r]], cmap="gray_r")
            axs[r, c].axis("off")
        axs[0, c].set_title(CLASSES[c], fontsize=9, fontweight="normal")
    salvar(fig, "fig01_amostras")


# 2) diagrama do pipeline ------------------------------------------------------------------------
def fig_pipeline():
    fig, ax = plt.subplots(figsize=(12, 3.5))
    ax.set_xlim(0, 12)
    ax.set_ylim(0.05, 3.75)
    ax.axis("off")

    def caixa(x, y, w, h, titulo, corpo, cor):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12",
                                    fc=cor + "22", ec=cor, lw=1.6))
        ax.text(x + w / 2, y + h - 0.28, titulo, ha="center", va="top", fontsize=10.5,
                fontweight="bold", color=TXT)
        ax.text(x + w / 2, y + h - 0.68, corpo, ha="center", va="top", fontsize=8.6, color=TXT,
                linespacing=1.45)

    def seta(x0, x1, y=2.15):
        ax.annotate("", xy=(x1, y), xytext=(x0, y),
                    arrowprops=dict(arrowstyle="-|>", color="#555555", lw=1.6))

    caixa(0.1, 0.55, 2.0, 3.15, "1. Dados", "Fashion-MNIST\n70.000 imagens\n28×28, 10 classes\n\ntreino 55k\nvalidação 5k\nteste 10k", "#4d4d4d")
    seta(2.15, 2.5)
    caixa(2.55, 0.55, 2.0, 3.15, "2. Baseline", "ResNet compacta\n6 blocos residuais\n175 mil parâmetros\n20,5 M MACs\n\nFP32, 15 épocas\nSGD + cosseno", "#257de0")
    seta(4.6, 4.95)
    caixa(5.0, 0.55, 2.7, 3.15, "3. Otimização", "Poda não estruturada\n(magnitude global, 50–90%)\nPoda estruturada\n(canais L2, 30–70%)\nQuant. dinâmica | PTQ | QAT\n(INT8, fbgemm/x86)\nCombinado: poda + PTQ", "#f47230")
    seta(7.75, 8.1)
    caixa(8.15, 0.55, 1.75, 3.15, "4. Exportação", "TorchScript\ncongelado\n(jit.freeze)\n\nmesmo formato\npara todos", "#00a888")
    seta(9.95, 10.3)
    caixa(10.35, 0.55, 1.6, 3.15, "5. Benchmark", "processo isolado\n1 e 2 threads\n\nacurácia, F1\nMcNemar, IC95%\ntamanho\nlatência\nthroughput\nmemória", "#6a4ce2")
    ax.text(6.0, 0.22, "Ajuste fino (FT) com o mesmo protocolo para todos os modelos podados  •  "
            "decisões tomadas na validação, teste usado só na avaliação final",
            ha="center", fontsize=8.6, color=TXT2, style="italic")
    salvar(fig, "fig02_pipeline")


# 3) curvas de treino do baseline -----------------------------------------------------------------
def fig_treino():
    h = pd.read_csv("resultados/historico_baseline.csv")
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.2))
    axs[0].plot(h.epoca, h.loss_treino, color=COR["Poda não estruturada"], lw=2, marker="o", ms=4)
    axs[0].set(xlabel="Época", ylabel="Perda (entropia cruzada)", title="Perda de treino")
    axs[1].plot(h.epoca, h.acc_treino * 100, color=COR["Poda não estruturada"], lw=2, marker="o",
                ms=4, label="Treino (com aumento)")
    axs[1].plot(h.epoca, h.acc_val * 100, color=COR["Poda estruturada"], lw=2, marker="s", ms=4,
                label="Validação")
    axs[1].set(xlabel="Época", ylabel="Acurácia (%)", title="Acurácia")
    axs[1].legend(frameon=False)
    for a in axs:
        grade(a)
    salvar(fig, "fig03_treino_baseline")


# 4) sensibilidade: esparsidade e bits --------------------------------------------------------------
def fig_sensibilidade(res):
    s = pd.read_csv("resultados/varredura_esparsidade_sem_ft.csv")
    b = pd.read_csv("resultados/varredura_bits_pesos.csv")
    fig, axs = plt.subplots(1, 2, figsize=(10.5, 3.4))
    ax = axs[0]
    ax.plot(s.esparsidade * 100, s.acc_teste * 100, color=COR["Controle"], lw=2, marker="o", ms=5,
            label="Sem ajuste fino")
    ne = res[res.tecnica == "Poda não estruturada"]
    ax.plot(ne.esparsidade * 100, ne.acuracia * 100, color=COR["Poda não estruturada"], lw=0,
            marker="s", ms=8, label="Com ajuste fino (3 épocas)")
    for _, r in ne.iterrows():
        ax.annotate(f"{r.acuracia*100:.1f}%", (r.esparsidade * 100, r.acuracia * 100),
                    textcoords="offset points", xytext=(-14, -18), fontsize=8.5, color=TXT)
    ax.set(xlabel="Esparsidade (% dos pesos zerados)", ylabel="Acurácia no teste (%)",
           title="Poda não estruturada: sensibilidade", ylim=(0, 105))
    ax.legend(frameon=False, loc="lower left")
    grade(ax)
    ax = axs[1]
    bb = b.sort_values("bits", ascending=False)
    rot = ["FP32" if x == 32 else f"{x} bits" for x in bb.bits]
    barras = ax.bar(rot, bb.acc_teste * 100, color=COR["Quantização"], width=0.6)
    barras[0].set_color(COR["Baseline"])
    for r, v in zip(barras, bb.acc_teste * 100):
        ax.text(r.get_x() + r.get_width() / 2, v + 1, f"{v:.1f}", ha="center", fontsize=8.5, color=TXT)
    ax.set(ylabel="Acurácia no teste (%)", ylim=(0, 105),
           title="Precisão dos pesos (quantização simulada)")
    grade(ax)
    salvar(fig, "fig04_sensibilidade")


# 5) trade-off acurácia x latência ---------------------------------------------------------------------
GRUPO_DENSO = {"baseline_fp32", "controle_ft_fp32", "poda_ne50_fp32", "poda_ne70_fp32",
               "quant_dinamica_int8"}


def fig_tradeoff(res):
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.6))
    for ax, xcol, xlab, tit in [
            (axs[0], "lat_mediana_ms", "Latência mediana, lote 1, 1 thread (ms)  ← melhor",
             "Acurácia × latência"),
            (axs[1], "tamanho_mb", "Tamanho do arquivo de implantação (MB)  ← melhor",
             "Acurácia × tamanho")]:
        for _, r in res.iterrows():
            ax.scatter(r[xcol], r.acuracia * 100, s=110 if r.tecnica != "Combinado" else 260,
                       color=COR[r.tecnica], marker=MARC[r.tecnica], edgecolor="white", lw=1.5,
                       zorder=3, label=r.tecnica)
            if r.nome in GRUPO_DENSO or r.nome == "qat_int8":
                continue
            rot = "PTQ / QAT INT8" if r.nome == "ptq_int8" else ROTULO[r.nome]
            dx, dy = (8, -14) if r.nome == "poda_e50_ptq_int8" else (8, 5)
            ax.annotate(rot, (r[xcol], r.acuracia * 100), textcoords="offset points",
                        xytext=(dx, dy), fontsize=8.5, color=TXT)
        g = res[res.nome.isin(GRUPO_DENSO)]
        ax.annotate("Baseline, Controle,\nPoda NE 50/70%,\nQuant. dinâmica",
                    (g[xcol].min(), g.acuracia.min() * 100), textcoords="offset points",
                    xytext=(-118, -52), fontsize=8.5, color=TXT,
                    arrowprops=dict(arrowstyle="-", color=TXT2, lw=0.8))
        ax.set(xlabel=xlab, ylabel="Acurácia no teste (%)", title=tit)
        ax.set_ylim(91.0, 94.4)
        grade(ax, "both")
    axs[0].set_xlim(0.2, 1.3)
    axs[1].set_xlim(0.0, 0.78)
    h, l = axs[0].get_legend_handles_labels()
    uniq = dict(zip(l, h))
    fig.legend(uniq.values(), uniq.keys(), loc="lower center", ncol=6, frameon=False,
               bbox_to_anchor=(0.5, -0.07))
    salvar(fig, "fig05_tradeoff")


# 6) ganhos relativos (barras) -----------------------------------------------------------------------
def fig_ganhos(res):
    r = res[res.nome != "controle_ft_fp32"].copy()
    rot = [ROTULO[n] for n in r.nome]
    met = [("compressao_x", "Compressão do arquivo (×)"),
           ("speedup_lat_x", "Speedup de latência, lote 1 (×)"),
           ("speedup_thr_x", "Speedup de throughput, lote 256 (×)")]
    fig, axs = plt.subplots(1, 3, figsize=(13, 4.2), sharey=True)
    y = np.arange(len(r))
    for ax, (col, tit) in zip(axs, met):
        cores = [COR[t] for t in r.tecnica]
        ax.barh(y, r[col], color=cores, height=0.65)
        ax.axvline(1, color=TXT2, lw=1, ls="--")
        for yi, v in zip(y, r[col]):
            ax.text(v + max(r[col]) * 0.02, yi, f"{v:.2f}×", va="center", fontsize=8.5, color=TXT)
        ax.set(title=tit)
        ax.set_xlim(0, max(r[col]) * 1.22)
        grade(ax, "x")
    axs[0].set_yticks(y, rot)
    axs[0].invert_yaxis()
    salvar(fig, "fig06_ganhos")


# 7) poda estruturada: MACs x acurácia ------------------------------------------------------------------
def fig_estruturada(res):
    e = res[res.tecnica.isin(["Poda estruturada", "Baseline"])].sort_values("macs", ascending=False)
    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    ax.plot(e.macs / 1e6, e.acuracia * 100, color=COR["Poda estruturada"], lw=2, marker="D", ms=7,
            label="Após ajuste fino (5 épocas)")
    pe = res[res.tecnica == "Poda estruturada"]
    ax.plot(pe.macs / 1e6, pe.acc_teste_sem_ft * 100, color=COR["Controle"], lw=1.5, ls="--",
            marker="o", ms=6, label="Logo após a poda (sem FT)")
    for _, r in e.iterrows():
        ax.annotate(f"{ROTULO[r.nome]}\n{r.acuracia*100:.1f}%", (r.macs / 1e6, r.acuracia * 100),
                    textcoords="offset points", xytext=(0, -30), fontsize=8.5, color=TXT, ha="center")
    ax.set(xlabel="Custo de inferência (milhões de MACs por imagem)", ylabel="Acurácia no teste (%)",
           title="Poda estruturada: custo × acurácia", ylim=(0, 105))
    ax.invert_xaxis()
    ax.legend(frameon=False, loc="lower left")
    grade(ax, "both")
    salvar(fig, "fig07_poda_estruturada")


# 8) acurácia por classe: baseline x melhor combinado ---------------------------------------------
def fig_por_classe():
    y = carregar_arrays()[3]
    fig, ax = plt.subplots(figsize=(10, 3.3))
    x = np.arange(10)
    for i, (n, cor) in enumerate([("baseline_fp32", COR["Baseline"]),
                                  ("ptq_int8", COR["Quantização"]),
                                  ("poda_e50_ptq_int8", COR["Combinado"])]):
        p = np.load(f"resultados/preds/{n}.npy")
        acc = [(p[y == c] == c).mean() * 100 for c in range(10)]
        ax.bar(x + (i - 1) * 0.27, acc, width=0.25, color=cor, label=ROTULO[n])
    ax.set_xticks(x, CLASSES)
    ax.set(ylabel="Acurácia (%)", ylim=(70, 100))
    ax.set_title("Acurácia por classe no teste", pad=26)
    ax.legend(frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    grade(ax)
    salvar(fig, "fig08_por_classe")


def main():
    res = pd.read_csv("resultados/resultados_finais.csv")
    fig_amostras()
    fig_pipeline()
    fig_treino()
    fig_sensibilidade(res)
    fig_tradeoff(res)
    fig_ganhos(res)
    fig_estruturada(res)
    fig_por_classe()


if __name__ == "__main__":
    main()
