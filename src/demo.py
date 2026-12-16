"""Demonstração: modelo original x modelo otimizado lado a lado.

Classifica imagens aleatórias do conjunto de teste com os dois modelos, mostra as
predições, o tamanho dos arquivos e a latência medida na hora (lote 1, 1 thread).

Uso: python src/demo.py [--otimizado poda_e50_ptq_int8] [--n 8] [--seed 2026]
Gera também figuras/demo.png com as imagens e as predições.
"""
import argparse
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))
from data import CLASSES, obter_tensores  # noqa: E402

torch.backends.quantized.engine = "x86"


def latencia_ms(model, x, n=300):
    with torch.no_grad():
        for _ in range(30):
            model(x)
        t = []
        for _ in range(n):
            t0 = time.perf_counter()
            model(x)
            t.append((time.perf_counter() - t0) * 1e3)
    return float(np.median(t))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--original", default="baseline_fp32")
    ap.add_argument("--otimizado", default="poda_e50_ptq_int8")
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--seed", type=int, default=2026)
    a = ap.parse_args()
    torch.set_num_threads(1)

    Xte, yte = obter_tensores()["test"]
    m_o = torch.jit.load(f"modelos/{a.original}.ts").eval()
    m_q = torch.jit.load(f"modelos/{a.otimizado}.ts").eval()
    idx = np.random.default_rng(a.seed).choice(len(Xte), a.n, replace=False)
    x = Xte[idx]
    with torch.no_grad():
        p_o = torch.softmax(m_o(x), 1)
        p_q = torch.softmax(m_q(x), 1)

    print("\n" + "=" * 78)
    print(f"  ORIGINAL: {a.original:24s}   OTIMIZADO: {a.otimizado}")
    print("=" * 78)
    print(f"{'#':>3} {'Classe real':12s} | {'Original':12s} {'conf.':>6s} | {'Otimizado':12s} {'conf.':>6s}")
    print("-" * 78)
    for i in range(a.n):
        co, cq = int(p_o[i].argmax()), int(p_q[i].argmax())
        real = int(yte[idx[i]])
        print(f"{i+1:>3} {CLASSES[real]:12s} | {CLASSES[co]:12s} {p_o[i, co]*100:5.1f}% "
              f"{'✓' if co == real else '✗'} | {CLASSES[cq]:12s} {p_q[i, cq]*100:5.1f}% "
              f"{'✓' if cq == real else '✗'}")
    t_o, t_q = latencia_ms(m_o, x[:1]), latencia_ms(m_q, x[:1])
    with torch.no_grad():
        acc_o = sum((m_o(Xte[i:i+500]).argmax(1) == yte[i:i+500]).sum().item() for i in range(0, len(Xte), 500)) / len(Xte)
        acc_q = sum((m_q(Xte[i:i+500]).argmax(1) == yte[i:i+500]).sum().item() for i in range(0, len(Xte), 500)) / len(Xte)
        lote = Xte[:256]
        thr = []
        for m in (m_o, m_q):
            for _ in range(2):
                m(lote)
            t0 = time.perf_counter()
            for _ in range(10):
                m(lote)
            thr.append(2560 / (time.perf_counter() - t0))
    s_o = os.path.getsize(f"modelos/{a.original}.ts") / 2**10
    s_q = os.path.getsize(f"modelos/{a.otimizado}.ts") / 2**10
    print("-" * 78)
    print(f"Tamanho do arquivo : {s_o:8.1f} KB  ->  {s_q:8.1f} KB   ({s_o/s_q:.1f}x menor)")
    print(f"Latência (lote 1)  : {t_o:8.3f} ms  ->  {t_q:8.3f} ms   ({t_o/t_q:.1f}x mais rápido)")
    print(f"Throughput (lote 256): {thr[0]:6.0f} img/s ->  {thr[1]:6.0f} img/s ({thr[1]/thr[0]:.1f}x)")
    print(f"Acurácia no teste completo (10.000 imagens): {acc_o*100:.2f}%  ->  {acc_q*100:.2f}%")
    print("=" * 78 + "\n")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from data import MEAN, STD
    fig, axs = plt.subplots(1, a.n, figsize=(1.6 * a.n, 2.4))
    for i in range(a.n):
        img = (x[i, 0] * STD + MEAN).numpy()
        axs[i].imshow(img, cmap="gray_r")
        axs[i].axis("off")
        co, cq, real = int(p_o[i].argmax()), int(p_q[i].argmax()), int(yte[idx[i]])
        axs[i].set_title(f"real: {CLASSES[real]}\norig: {CLASSES[co]}\notim: {CLASSES[cq]}",
                         fontsize=8, color="#191919" if cq == real else "#c0392b")
    os.makedirs("figuras", exist_ok=True)
    fig.savefig("figuras/demo.png", dpi=180, bbox_inches="tight", facecolor="white")
    print("Figura salva em figuras/demo.png")


if __name__ == "__main__":
    main()
