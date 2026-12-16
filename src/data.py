"""Carregamento do Fashion-MNIST a partir dos arquivos IDX oficiais (Zalando Research).

Os arquivos .gz são baixados do repositório oficial no GitHub
(https://github.com/zalandoresearch/fashion-mnist) e lidos sem dependências
extras (apenas numpy). Divisão usada em todos os experimentos:
    - treino: 55.000 imagens (do conjunto oficial de treino)
    - validação: 5.000 imagens (separadas do treino oficial, semente fixa)
    - teste: 10.000 imagens (conjunto oficial de teste, nunca usado para ajuste)
"""
from __future__ import annotations

import gzip
import os
import urllib.request

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

URL_BASE = "https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/"
ARQUIVOS = {
    "train_x": "train-images-idx3-ubyte.gz",
    "train_y": "train-labels-idx1-ubyte.gz",
    "test_x": "t10k-images-idx3-ubyte.gz",
    "test_y": "t10k-labels-idx1-ubyte.gz",
}
CLASSES = ["Camiseta", "Calça", "Pulôver", "Vestido", "Casaco",
           "Sandália", "Camisa", "Tênis", "Bolsa", "Bota"]
# média e desvio do conjunto de treino (pixels em [0,1])
MEAN, STD = 0.2860, 0.3530


def _baixar(pasta: str) -> None:
    os.makedirs(pasta, exist_ok=True)
    for nome in ARQUIVOS.values():
        destino = os.path.join(pasta, nome)
        if not os.path.exists(destino):
            print(f"Baixando {nome} ...")
            urllib.request.urlretrieve(URL_BASE + nome, destino)


def _ler_imagens(caminho: str) -> np.ndarray:
    with gzip.open(caminho, "rb") as f:
        dados = np.frombuffer(f.read(), dtype=np.uint8, offset=16)
    return dados.reshape(-1, 28, 28)


def _ler_rotulos(caminho: str) -> np.ndarray:
    with gzip.open(caminho, "rb") as f:
        return np.frombuffer(f.read(), dtype=np.uint8, offset=8).astype(np.int64)


def carregar_arrays(pasta: str = "data/fashion"):
    """Retorna (x_treino, y_treino, x_teste, y_teste) como arrays uint8/int64."""
    _baixar(pasta)
    xtr = _ler_imagens(os.path.join(pasta, ARQUIVOS["train_x"]))
    ytr = _ler_rotulos(os.path.join(pasta, ARQUIVOS["train_y"]))
    xte = _ler_imagens(os.path.join(pasta, ARQUIVOS["test_x"]))
    yte = _ler_rotulos(os.path.join(pasta, ARQUIVOS["test_y"]))
    return xtr, ytr, xte, yte


def _tensor(x: np.ndarray) -> torch.Tensor:
    t = torch.from_numpy(x.astype(np.float32) / 255.0).unsqueeze(1)
    return (t - MEAN) / STD


def obter_tensores(pasta: str = "data/fashion", n_val: int = 5000, seed: int = 42):
    """Tensores normalizados: dict com train/val/test -> (X, y)."""
    xtr, ytr, xte, yte = carregar_arrays(pasta)
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(xtr))
    iv, it = idx[:n_val], idx[n_val:]
    return {
        "train": (_tensor(xtr[it]), torch.from_numpy(ytr[it])),
        "val": (_tensor(xtr[iv]), torch.from_numpy(ytr[iv])),
        "test": (_tensor(xte), torch.from_numpy(yte)),
    }


class AugmentLoader:
    """DataLoader de treino com aumento de dados leve feito em lote (rápido em CPU):
    recorte aleatório com padding de 2 px e espelhamento horizontal (p=0,5)."""

    def __init__(self, X: torch.Tensor, y: torch.Tensor, batch_size: int = 128,
                 seed: int = 0, augment: bool = True):
        self.X, self.y, self.bs, self.augment = X, y, batch_size, augment
        self.g = torch.Generator().manual_seed(seed)
        self.fill = (0.0 - MEAN) / STD  # valor de "pixel preto" normalizado

    def __len__(self):
        return (len(self.X) + self.bs - 1) // self.bs

    def __iter__(self):
        perm = torch.randperm(len(self.X), generator=self.g)
        for i in range(0, len(perm), self.bs):
            b = perm[i:i + self.bs]
            xb, yb = self.X[b], self.y[b]
            if self.augment:
                n = xb.shape[0]
                pad = torch.nn.functional.pad(xb, (2, 2, 2, 2), value=self.fill)
                dx = torch.randint(0, 5, (n,), generator=self.g)
                dy = torch.randint(0, 5, (n,), generator=self.g)
                # recorte 28x28 por amostra via gather de índices
                ar = torch.arange(28)
                rows = (dy[:, None] + ar[None, :])  # n x 28
                cols = (dx[:, None] + ar[None, :])
                xb = pad[:, 0][torch.arange(n)[:, None, None],
                               rows[:, :, None], cols[:, None, :]].unsqueeze(1)
                flip = torch.rand(n, generator=self.g) < 0.5
                xb[flip] = xb[flip].flip(-1)
            yield xb.contiguous(), yb


def loader_avaliacao(X: torch.Tensor, y: torch.Tensor, batch_size: int = 512) -> DataLoader:
    return DataLoader(TensorDataset(X, y), batch_size=batch_size, shuffle=False)
