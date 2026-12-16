"""Etapa 1 – Treina o modelo original (baseline FP32).

Uso:  python src/train_baseline.py --epocas 15
Saída: modelos/baseline_fp32.pt e resultados/historico_baseline.csv
"""
import argparse
import os
import sys

import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(__file__))
from data import obter_tensores  # noqa: E402
from model import ResNetCompacta, contar_parametros  # noqa: E402
from train_utils import acuracia, treinar  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epocas", type=int, default=15)
    ap.add_argument("--lr", type=float, default=0.1)
    ap.add_argument("--largura", type=int, default=16)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--threads", type=int, default=2)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    os.makedirs("modelos", exist_ok=True)
    os.makedirs("resultados", exist_ok=True)

    dados = obter_tensores()
    model = ResNetCompacta(a.largura)
    print(f"Parâmetros: {contar_parametros(model):,}")
    model, hist = treinar(model, dados, a.epocas, a.lr, seed=a.seed, nome="baseline")
    torch.save(model.state_dict(), "modelos/baseline_fp32.pt")
    pd.DataFrame(hist).to_csv("resultados/historico_baseline.csv", index=False)
    print(f"Acurácia validação: {acuracia(model, *dados['val']):.4f}")


if __name__ == "__main__":
    main()
