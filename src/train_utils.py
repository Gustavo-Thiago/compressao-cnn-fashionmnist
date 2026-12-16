"""Rotinas comuns de treino e avaliação (usadas no baseline e nos ajustes finos)."""
from __future__ import annotations

import copy
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from data import AugmentLoader, loader_avaliacao


def fixar_semente(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)


@torch.no_grad()
def prever(model: nn.Module, X: torch.Tensor, batch_size: int = 512) -> np.ndarray:
    """Retorna as classes previstas para todo o tensor X."""
    model.eval()
    saidas = []
    for xb, _ in loader_avaliacao(X, torch.zeros(len(X)), batch_size):
        saidas.append(model(xb).argmax(1))
    return torch.cat(saidas).numpy()


def acuracia(model: nn.Module, X: torch.Tensor, y: torch.Tensor) -> float:
    return float((prever(model, X) == y.numpy()).mean())


def treinar(model: nn.Module, dados: dict, epocas: int, lr: float, seed: int = 0,
            weight_decay: float = 5e-4, batch_size: int = 128, log=print,
            hook_pos_passo=None, nome: str = "") -> tuple[nn.Module, list[dict]]:
    """SGD com momento de Nesterov + agenda cosseno (com 1 época de aquecimento
    quando epocas >= 5). Mantém os pesos da época com maior acurácia de validação.

    hook_pos_passo: função opcional chamada após cada passo do otimizador
    (usada na poda não estruturada para manter os pesos podados em zero).
    """
    fixar_semente(seed)
    loader = AugmentLoader(*dados["train"], batch_size=batch_size, seed=seed)
    opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, nesterov=True,
                          weight_decay=weight_decay)
    passos = epocas * len(loader)
    aquec = len(loader) if epocas >= 5 else 0

    def fator(p):
        if p < aquec:
            return (p + 1) / aquec
        prog = (p - aquec) / max(1, passos - aquec)
        return 0.5 * (1 + np.cos(np.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, fator)
    historico, melhor_acc, melhor_estado = [], -1.0, None
    for ep in range(1, epocas + 1):
        model.train()
        t0, soma_loss, acertos, n = time.time(), 0.0, 0, 0
        for xb, yb in loader:
            logits = model(xb)
            loss = F.cross_entropy(logits, yb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            if hook_pos_passo is not None:
                hook_pos_passo()
            soma_loss += loss.item() * len(yb)
            acertos += (logits.argmax(1) == yb).sum().item()
            n += len(yb)
        acc_val = acuracia(model, *dados["val"])
        reg = {"epoca": ep, "loss_treino": soma_loss / n, "acc_treino": acertos / n,
               "acc_val": acc_val, "tempo_s": time.time() - t0}
        historico.append(reg)
        log(f"[{nome}] época {ep}/{epocas} loss={reg['loss_treino']:.4f} "
            f"acc_treino={reg['acc_treino']:.4f} acc_val={acc_val:.4f} ({reg['tempo_s']:.0f}s)")
        if acc_val > melhor_acc:
            melhor_acc, melhor_estado = acc_val, copy.deepcopy(model.state_dict())
    model.load_state_dict(melhor_estado)
    return model, historico
