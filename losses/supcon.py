"""
supcon.py
=========

Supervised Contrastive Loss (Khosla et al. NeurIPS 2020).

Para um batch com N amostras e V views por amostra (aqui V=2):
    z_i = projeção L2-normalizada de cada view
    Anchor i compara com todas as outras (2N - 1) views.
    Positivos = views que compartilham o label de i (incluindo a outra view
                da mesma amostra).
    Negativos = todas as outras.

    L_i = -1/|P(i)| * sum_{p in P(i)} log( exp(z_i · z_p / tau)
                                          / sum_{a != i} exp(z_i · z_a / tau) )

Tudo o que precisa ficar fora dos protótipos (ArcFace) é capturado aqui:
gradiente para CADA par positivo, não só para o protótipo de classe.
Resultado: classes de poucos shots (v-librasil) recebem sinal mesmo quando
o ArcFace ainda está com o protótipo da classe mal posicionado.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class SupConLoss(nn.Module):
    def __init__(self, temperature: float = 0.1):
        super().__init__()
        self.tau = temperature

    def forward(self, features: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """
        features: (N, V, D) já L2-normalizado por view, ou (N*V, D) achatado
        labels:   (N,)  ou (N*V,)

        Aceita o caso já achatado.
        """
        if features.dim() == 3:
            N, V, D = features.shape
            features = features.reshape(N * V, D)
            labels = labels.repeat_interleave(V)

        device = features.device
        bs = features.shape[0]

        # similaridade cosseno (features já normalizadas)
        sim = features @ features.T / self.tau  # (B, B)
        # estabiliza
        sim_max, _ = sim.max(dim=1, keepdim=True)
        sim = sim - sim_max.detach()

        # máscara de positivos
        labels = labels.contiguous().view(-1, 1)
        pos_mask = torch.eq(labels, labels.T).float().to(device)
        # remove auto-comparação
        self_mask = torch.eye(bs, device=device)
        pos_mask = pos_mask - self_mask
        # qualquer linha sem positivos vira nan; protege:
        n_pos = pos_mask.sum(dim=1)

        # log-sum-exp sobre TODOS exceto si mesmo
        denom_mask = 1.0 - self_mask
        exp_sim = torch.exp(sim) * denom_mask
        log_prob = sim - torch.log(exp_sim.sum(dim=1, keepdim=True) + 1e-12)

        # média sobre positivos
        mean_log_prob_pos = (pos_mask * log_prob).sum(dim=1) / (n_pos + 1e-12)

        # ignora linhas sem positivos
        valid = (n_pos > 0).float()
        loss = -(valid * mean_log_prob_pos).sum() / (valid.sum() + 1e-12)
        return loss


if __name__ == "__main__":
    z = torch.randn(8, 2, 128)
    z = z / z.norm(dim=-1, keepdim=True)
    y = torch.tensor([0, 1, 2, 0, 3, 1, 0, 2])
    loss = SupConLoss(0.1)(z, y)
    print(f"SupCon: {loss.item():.4f}")
