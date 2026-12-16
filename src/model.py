"""ResNet compacta para imagens 28x28 em tons de cinza (Fashion-MNIST).

Arquitetura (inspirada na ResNet de He et al., 2016, vista na Unidade II):
    stem: Conv3x3(1->w) + BN + ReLU                           28x28
    estágio 1: 2 blocos residuais, w canais                    28x28
    estágio 2: 2 blocos residuais, 2w canais, stride 2         14x14
    estágio 3: 2 blocos residuais, 4w canais, stride 2          7x7
    Global Average Pooling -> Linear(4w -> 10)

Todas as ativações são módulos nn.ReLU (não funcionais) e a soma residual é uma
operação simples, o que permite fusão Conv+BN+ReLU e quantização em modo FX,
além de poda estruturada com o grafo de dependências do Torch-Pruning.
"""
import torch
import torch.nn as nn


class BlocoBasico(nn.Module):
    def __init__(self, c_in: int, c_out: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(c_in, c_out, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(c_out)
        self.relu1 = nn.ReLU()
        self.conv2 = nn.Conv2d(c_out, c_out, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(c_out)
        self.relu2 = nn.ReLU()
        if stride != 1 or c_in != c_out:  # atalho com projeção 1x1
            self.atalho = nn.Sequential(
                nn.Conv2d(c_in, c_out, 1, stride, bias=False), nn.BatchNorm2d(c_out))
        else:                              # atalho identidade
            self.atalho = nn.Identity()

    def forward(self, x):
        out = self.relu1(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = out + self.atalho(x)         # conexão residual: F(x) + x
        return self.relu2(out)


class ResNetCompacta(nn.Module):
    def __init__(self, largura: int = 16, n_classes: int = 10, blocos=(2, 2, 2)):
        super().__init__()
        w = largura
        self.stem = nn.Sequential(nn.Conv2d(1, w, 3, 1, 1, bias=False),
                                  nn.BatchNorm2d(w), nn.ReLU())
        canais = [w, 2 * w, 4 * w]
        camadas, c_in = [], w
        for i, (c, n) in enumerate(zip(canais, blocos)):
            for j in range(n):
                stride = 2 if (i > 0 and j == 0) else 1
                camadas.append(BlocoBasico(c_in, c, stride))
                c_in = c
        self.estagios = nn.Sequential(*camadas)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.flatten = nn.Flatten()
        self.fc = nn.Linear(c_in, n_classes)
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")

    def forward(self, x):
        x = self.stem(x)
        x = self.estagios(x)
        return self.fc(self.flatten(self.pool(x)))


def contar_parametros(model: nn.Module, apenas_nao_nulos: bool = False) -> int:
    total = 0
    for p in model.parameters():
        total += int((p != 0).sum()) if apenas_nao_nulos else p.numel()
    return total
