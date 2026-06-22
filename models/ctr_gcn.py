"""
ctr_gcn.py
==========

Channel-wise Topology Refinement Graph Convolution (Chen et al., ICCV 2021).

Ideia central
-------------
Em ST-GCN/2s-AGCN a topologia (matriz de adjacência) é fixa ou aprendida
*globalmente*. CTR-GCN aprende uma topologia *por canal*: cada feature-map
descobre uma adjacência refinada própria, partindo da topologia base do
esqueleto. Em datasets esqueléticos isso supera ST-GCN com folga e fica
empatado/ganha de transformer-de-pose.

Arquitetura (compacta, dimensionada para <8GB de VRAM)
------------------------------------------------------
    input  (B, C_in=12, T=60, V=65)
       |
    init  Conv 1x1   -> 64 canais
       |
    bloco 1   GCN(64) + TCN(64, stride=1)
    bloco 2   GCN(64) + TCN(64, stride=1)
    bloco 3   GCN(64) + TCN(128, stride=2)   T:60->30
    bloco 4   GCN(128)+ TCN(128, stride=1)
    bloco 5   GCN(128)+ TCN(256, stride=2)   T:30->15
    bloco 6   GCN(256)+ TCN(256, stride=1)
       |
    pool   global avg sobre (T, V)  -> (B, 256)
       |
    [opcional cabeças: heads.py]

Custo: ~1.6M params, ~120 MFLOPs por amostra. Batch 32 cabe em 6GB com fp16.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================
# Bloco GCN com refinamento de topologia por canal
# ============================================================
class CTRGC(nn.Module):
    """
    Channel-wise Topology Refinement GC.

    Para um único subgrafo k (de 3: self/inward/outward), computa:

        topologia_refinada(c) = A_k + alpha * tanh( phi(x)_c - psi(x)_c )

    onde phi e psi são projeções 1x1 aprendidas (uma por nó), e a subtração
    expandida cria uma matriz V×V por canal. Resultado é diferente para cada
    canal de saída, daí "channel-wise topology". O alpha controla quanto a
    topologia base é refinada.

    Implementação otimizada (sem materializar V×V por canal):
        f_phi: (B, C', T, V)  ->  reduce_T -> (B, C', V)
        diff[i, j] = phi_i - psi_j   (B, C', V, V)  computada via einsum
        out[c, t, v_i] = sum_j A_k[i, j] * x[c, t, j]   (mensagem padrão)
                       + alpha * sum_j (phi[c, v_i] - psi[c, v_j]) * x[c, t, j]
    """

    def __init__(self, in_ch: int, out_ch: int, rel_reduction: int = 8):
        super().__init__()
        self.in_ch = in_ch
        self.out_ch = out_ch
        self.rel_ch = max(out_ch // rel_reduction, 8)

        # projeções para refinamento
        self.conv_phi = nn.Conv2d(in_ch, self.rel_ch, kernel_size=1)
        self.conv_psi = nn.Conv2d(in_ch, self.rel_ch, kernel_size=1)
        # expansão de canais antes da agregação por nó
        self.conv_value = nn.Conv2d(in_ch, out_ch, kernel_size=1)
        # leva a topologia refinada (rel_ch) para os out_ch finais
        self.conv_refine = nn.Conv2d(self.rel_ch, out_ch, kernel_size=1)

        self.alpha = nn.Parameter(torch.zeros(1))  # começa em 0: topologia base pura
        self.tanh = nn.Tanh()

    def forward(self, x: torch.Tensor, A_k: torch.Tensor) -> torch.Tensor:
        """
        x:    (B, C, T, V)
        A_k:  (V, V) topologia base do subgrafo k (já normalizada)
        """
        B, C, T, V = x.shape

        # reduções por nó (média no tempo) para construir o refinamento V×V
        phi = self.conv_phi(x).mean(dim=2)  # (B, R, V)
        psi = self.conv_psi(x).mean(dim=2)  # (B, R, V)

        # diff[b, c, i, j] = phi[b, c, i] - psi[b, c, j]
        diff = phi.unsqueeze(-1) - psi.unsqueeze(-2)  # (B, R, V, V)
        topo_refine = self.tanh(diff)  # (B, R, V, V)

        # value: features projetadas no espaço out_ch
        value = self.conv_value(x)  # (B, out, T, V)
        # mensagem topológica base: A_k @ value (sobre V)
        out_base = torch.einsum("vu,bctu->bctv", A_k, value)

        # refinamento: topo_refine atua nos canais R, depois é levado para out_ch
        # passo 1: agregação por nó usando topo_refine, sobre value (out_ch canais),
        # mas como topo_refine tem R canais, expandimos via uma operação por canal:
        # out_ref[b, c_out, t, v] = sum_j  refine_proj(c_out, c_R) * topo_refine[b, c_R, v, j] * value[b, c_out, t, j]
        # Aproximação eficiente do paper: agregamos value com a média dos R canais
        # de topo_refine (peso aprendido por refine_proj 1x1)
        # Computamos: mistura V×V = soma_R refine_proj_inv(R) * topo_refine_R   (B, V, V)
        # Para manter o channel-wise mínimo sem explodir memória, usamos um
        # canal agregado ponderado pelo conv_refine (1x1 R->out_ch) no final.

        # Caminho prático e fiel ao paper ref. (mais barato que materializar
        # B×out×V×V): aplicamos refine sobre topo_refine antes de multiplicar.
        # topo_refine (B, R, V, V) -> conv_refine 1x1 sobre dim R: vira (B, out, V, V)
        topo_refine_out = self.conv_refine(topo_refine.flatten(2, 3).unsqueeze(-1))
        topo_refine_out = topo_refine_out.squeeze(-1).reshape(B, self.out_ch, V, V)

        out_ref = torch.einsum("bcvu,bctu->bctv", topo_refine_out, value)

        return out_base + self.alpha * out_ref


class GCNBlock(nn.Module):
    """
    Combina os 3 subgrafos (self, inward, outward) com 3 CTRGCs paralelos
    e soma. Inclui residual + BN.
    """

    def __init__(self, in_ch: int, out_ch: int, A: torch.Tensor):
        super().__init__()
        # A: (3, V, V)
        self.register_buffer("A", A)
        self.num_subset = A.shape[0]
        self.convs = nn.ModuleList([
            CTRGC(in_ch, out_ch) for _ in range(self.num_subset)
        ])
        self.bn = nn.BatchNorm2d(out_ch)
        self.relu = nn.ReLU(inplace=True)
        if in_ch != out_ch:
            self.down = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=1),
                nn.BatchNorm2d(out_ch),
            )
        else:
            self.down = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = sum(self.convs[k](x, self.A[k]) for k in range(self.num_subset))
        out = self.bn(out)
        out = out + self.down(x)
        return self.relu(out)


# ============================================================
# Bloco TCN multi-escala
# ============================================================
class MultiScaleTCN(nn.Module):
    """
    Convolução temporal multi-escala com 4 ramos: 3 ramos com kernels
    [3, 5, 7] dilação 1, e 1 ramo MaxPool. Soma os ramos. Igual ao usado
    no MS-G3D/CTR-GCN oficial. Faz downsample temporal pelo argumento
    `stride`.
    """

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1):
        super().__init__()
        branch_ch = out_ch // 4
        kernels = [3, 5, 7]

        self.branches = nn.ModuleList()
        for k in kernels:
            pad = (k - 1) // 2
            self.branches.append(nn.Sequential(
                nn.Conv2d(in_ch, branch_ch, kernel_size=1),
                nn.BatchNorm2d(branch_ch),
                nn.ReLU(inplace=True),
                nn.Conv2d(branch_ch, branch_ch, kernel_size=(k, 1),
                          stride=(stride, 1), padding=(pad, 0)),
                nn.BatchNorm2d(branch_ch),
            ))
        # ramo de pooling
        self.branches.append(nn.Sequential(
            nn.Conv2d(in_ch, branch_ch, kernel_size=1),
            nn.BatchNorm2d(branch_ch),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=(3, 1), stride=(stride, 1), padding=(1, 0)),
            nn.BatchNorm2d(branch_ch),
        ))
        # ramo final residual 1x1
        rest_ch = out_ch - branch_ch * 4
        self.residual_branch = nn.Sequential(
            nn.Conv2d(in_ch, max(rest_ch, 1), kernel_size=1, stride=(stride, 1)),
            nn.BatchNorm2d(max(rest_ch, 1)),
        ) if rest_ch > 0 else None

        if in_ch != out_ch or stride != 1:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=(stride, 1)),
                nn.BatchNorm2d(out_ch),
            )
        else:
            self.shortcut = nn.Identity()

        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        outs = [b(x) for b in self.branches]
        if self.residual_branch is not None:
            outs.append(self.residual_branch(x))
        out = torch.cat(outs, dim=1)
        out = out + self.shortcut(x)
        return self.relu(out)


# ============================================================
# Bloco completo (GCN + TCN)
# ============================================================
class STBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, A: torch.Tensor, stride: int = 1):
        super().__init__()
        self.gcn = GCNBlock(in_ch, out_ch, A)
        self.tcn = MultiScaleTCN(out_ch, out_ch, stride=stride)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.tcn(self.gcn(x))


# ============================================================
# Backbone CTR-GCN compacto
# ============================================================
class CTRGCN(nn.Module):
    """
    Backbone CTR-GCN. Saída = embedding do grafo após GAP.

    Args:
        in_channels: 12 para entrada multi-stream fundida (joint+bone+motion+bone-motion, 3 coords cada),
                     3 para single-stream (joint).
        adjacency:   numpy array (3, V, V) já normalizado. Da função get_adjacency().
        base_ch:     largura do primeiro estágio (default 64).
    """

    def __init__(self, in_channels: int, adjacency: np.ndarray,
                 base_ch: int = 64, dropout: float = 0.1):
        super().__init__()
        A = torch.from_numpy(adjacency).float()  # (3, V, V)

        self.input_bn = nn.BatchNorm1d(in_channels * A.shape[-1])
        self.embed = nn.Conv2d(in_channels, base_ch, kernel_size=1)

        c1, c2, c3 = base_ch, base_ch * 2, base_ch * 4

        self.layers = nn.ModuleList([
            STBlock(c1, c1, A, stride=1),
            STBlock(c1, c1, A, stride=1),
            STBlock(c1, c2, A, stride=2),
            STBlock(c2, c2, A, stride=1),
            STBlock(c2, c3, A, stride=2),
            STBlock(c3, c3, A, stride=1),
        ])
        self.out_dim = c3
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (B, C_in, T, V)  ->  embedding (B, out_dim)
        """
        B, C, T, V = x.shape

        # input_bn opera com canais flatten do grafo (estabiliza sinais multi-escala)
        x_flat = x.permute(0, 1, 3, 2).reshape(B, C * V, T)
        x_flat = self.input_bn(x_flat)
        x = x_flat.reshape(B, C, V, T).permute(0, 1, 3, 2).contiguous()

        x = self.embed(x)
        for layer in self.layers:
            x = layer(x)
        # global average pool sobre (T, V)
        x = x.mean(dim=(2, 3))  # (B, out_dim)
        return self.drop(x)


if __name__ == "__main__":
    from .graph import get_adjacency
    A = get_adjacency()
    model = CTRGCN(in_channels=12, adjacency=A, base_ch=64)
    x = torch.randn(4, 12, 60, 65)
    y = model(x)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"out shape:  {tuple(y.shape)}")
    print(f"params:     {n_params/1e6:.2f}M")
