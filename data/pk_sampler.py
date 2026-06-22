"""
pk_sampler.py
=============

PK batch sampler para retrieval few-shot.

Cada batch tem exatamente P classes × K amostras por classe. Crítico para
SupCon sob desbalanceamento severo: amostragem aleatória em 1339 classes
× ~2 shots/classe produz batches sem positivos da mesma classe, o que
degrada a SupCon a SimCLR (positivos só pelo par de augmentations).

Garantias por batch (P=8, K=2):
  - 8 classes distintas
  - 2 amostras de cada classe (ou 2 cópias com augmentations diferentes
    se a classe tiver só 1 amostra disponível)
  - 8 pares positivos supervisionados + 16 pares de views = 24 sinais
    contrastivos por batch (vs. ~0 positivos supervisionados no random)

Classes com < K amostras são reamostradas com reposição. A variação vem
do augmentation online, então duas pulls do mesmo índice produzem
tensores diferentes.

Uso:
    sampler = PKBatchSampler(df_train, label_map, P=8, K=2)
    loader = DataLoader(dataset, batch_sampler=sampler,
                        num_workers=4, pin_memory=True)
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from torch.utils.data import Sampler


class PKBatchSampler(Sampler[list[int]]):
    """
    Sampler que produz batches com P classes × K amostras cada.

    Args:
        df: DataFrame de treino (deve ter coluna 'class')
        label_map: dict {class_name -> int_label}, mesmo usado pelo dataset
        P: classes por batch
        K: amostras por classe por batch
        num_batches: passos por época. Default: len(df) // (P*K),
            preservando aproximadamente o mesmo custo computacional do
            random sampling original.
        seed: para reprodutibilidade
    """

    def __init__(
        self,
        df: pd.DataFrame,
        label_map: dict,
        P: int = 8,
        K: int = 2,
        num_batches: int | None = None,
        seed: int = 42,
    ):
        super().__init__(df)
        if P < 2 or K < 2:
            raise ValueError(f"PK sampler exige P>=2, K>=2 (recebeu P={P}, K={K})")

        self.P = P
        self.K = K
        self.seed = seed
        self.rng = np.random.default_rng(seed)

        # mapeia label inteiro -> lista de índices no dataset
        self.class_to_idxs: dict[int, list[int]] = {}
        for i, c in enumerate(df["class"].tolist()):
            if c not in label_map:
                continue
            y = label_map[c]
            self.class_to_idxs.setdefault(y, []).append(i)

        self.classes = list(self.class_to_idxs.keys())
        if len(self.classes) < P:
            raise ValueError(
                f"PK sampler: P={P} mas só {len(self.classes)} classes "
                f"disponíveis no df de treino"
            )

        if num_batches is None:
            num_batches = max(1, len(df) // (P * K))
        self.num_batches = num_batches

        # estatística útil pra diagnóstico
        n_with_k = sum(1 for v in self.class_to_idxs.values() if len(v) >= K)
        self._stats = {
            "n_classes": len(self.classes),
            "classes_com_>=K_amostras": n_with_k,
            "classes_com_<K_amostras (reposicao)": len(self.classes) - n_with_k,
            "amostras_total": sum(len(v) for v in self.class_to_idxs.values()),
            "passos_por_epoca": self.num_batches,
            "batch_efetivo": self.P * self.K,
        }

    def stats(self) -> dict:
        """Retorna estatística da configuração — útil pra logar no início."""
        return dict(self._stats)

    def __iter__(self):
        for _ in range(self.num_batches):
            chosen_classes = self.rng.choice(self.classes, size=self.P, replace=False)
            batch: list[int] = []
            for c in chosen_classes:
                idxs = self.class_to_idxs[int(c)]
                replace = len(idxs) < self.K
                picks = self.rng.choice(idxs, size=self.K, replace=replace)
                batch.extend(int(p) for p in picks)
            yield batch

    def __len__(self) -> int:
        return self.num_batches


if __name__ == "__main__":
    # smoke test
    df = pd.DataFrame({"class": [f"c{i // 2}" for i in range(20)]})
    label_map = {f"c{i}": i for i in range(10)}
    s = PKBatchSampler(df, label_map, P=4, K=2, seed=0)
    print("stats:", s.stats())
    for b in s:
        print("batch:", b)
        break
