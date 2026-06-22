"""
heads.py
========

Cabeças do modelo para treino multi-tarefa:
  - ArcFaceHead: classificador com margem angular (Deng et al. 2019).
    Pesos da última camada agem como protótipos no espaço de embedding L2-normalizado.
  - ProjectionMLP: projeção 2-camadas para SupCon (Khosla 2020).

Por que ArcFace e não softmax linear:
  ArcFace força margem angular m entre o ângulo do embedding e o protótipo
  da classe correta. Resultado: embeddings mais "compactos por classe e
  separados entre classes", ideal para retrieval por cosseno.

Por que projection MLP separado:
  SupCon precisa de embeddings em um espaço diferente do classificador
  (Chen et al. mostraram que isso ajuda muito vs aplicar SupCon direto na
  feature do backbone). MLP 256->256->128, BN+ReLU.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class ArcFaceHead(nn.Module):
    """
    ArcFace classifier head.

    forward (treino):  recebe embedding (B, D) + label (B,)  -> logits (B, K)
    forward (inferência sem label): retorna logits sem margem (cos * s)

    Convenção:
      logit_correto    = s * cos(theta + m)
      logit_incorretos = s * cos(theta)
    """

    def __init__(self, embed_dim: int, num_classes: int,
                 s: float = 30.0, m: float = 0.5):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_classes = num_classes
        self.s = s
        self.m = m
        self.weight = nn.Parameter(torch.empty(num_classes, embed_dim))
        nn.init.xavier_uniform_(self.weight)

        # constantes pré-computadas
        self.cos_m = math.cos(m)
        self.sin_m = math.sin(m)
        self.threshold = math.cos(math.pi - m)
        self.mm = math.sin(math.pi - m) * m

    def forward(self, embed: torch.Tensor,
                labels: torch.Tensor | None = None) -> torch.Tensor:
        # normaliza embedding e protótipos
        e = F.normalize(embed, dim=-1)
        w = F.normalize(self.weight, dim=-1)
        cos_theta = e @ w.T  # (B, K)
        cos_theta = cos_theta.clamp(-1.0 + 1e-7, 1.0 - 1e-7)

        if labels is None:
            return cos_theta * self.s

        # cos(theta + m) = cos*cos_m - sin*sin_m
        sin_theta = torch.sqrt(1.0 - cos_theta ** 2)
        cos_theta_m = cos_theta * self.cos_m - sin_theta * self.sin_m
        # estabiliza casos onde theta+m > pi (raro mas possível)
        cos_theta_m = torch.where(
            cos_theta > self.threshold,
            cos_theta_m,
            cos_theta - self.mm,
        )

        one_hot = F.one_hot(labels, num_classes=self.num_classes).to(cos_theta.dtype)
        logits = one_hot * cos_theta_m + (1.0 - one_hot) * cos_theta
        return logits * self.s


class ProjectionMLP(nn.Module):
    """MLP de projeção para SupCon. Saída L2-normalizada."""

    def __init__(self, in_dim: int, hidden_dim: int = 256, out_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.net(x), dim=-1)


if __name__ == "__main__":
    arc = ArcFaceHead(embed_dim=256, num_classes=1339)
    proj = ProjectionMLP(256)
    e = torch.randn(8, 256)
    y = torch.randint(0, 1339, (8,))
    print("ArcFace logits:", arc(e, y).shape)
    print("ArcFace inference:", arc(e).shape)
    print("ProjectionMLP:", proj(e).shape, "norm:", proj(e).norm(dim=-1).mean().item())
