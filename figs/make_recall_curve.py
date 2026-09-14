#!/usr/bin/env python3
"""figs/make_recall_curve.py → figs/recall_curve.pdf"""
from __future__ import annotations
import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from figs.style import NAVY, GOLD, GRAY, SAVE_KW

OUT = Path(__file__).parent / "recall_curve.pdf"
CACHE_CSV = Path(__file__).parent / "cache" / "recall_at_k.csv"

K_LIST = [1, 2, 3, 5, 10, 20]
N_GALLERY = 1327   # classes V-Librasil


def _synthetic():  # SYNTHETIC DATA — replace
    rows = []
    base_r = [0.067, 0.098, 0.120, 0.1656, 0.236, 0.315]
    dann_r = [0.0699, 0.103, 0.128, 0.1962, 0.272, 0.358]
    for k, b, d in zip(K_LIST, base_r, dann_r):
        rows += [{"model": "baseline", "k": k, "recall": b},
                 {"model": "dann", "k": k, "recall": d}]
    return pd.DataFrame(rows)


def main():
    if CACHE_CSV.exists():
        df = pd.read_csv(CACHE_CSV)
        synthetic = False
    else:
        print(f"WARNING: {CACHE_CSV} não encontrado — usando dados sintéticos")
        df = _synthetic()
        synthetic = True

    fig, ax = plt.subplots(figsize=(5, 3))

    for model, color, label in [("baseline", NAVY, "Baseline"),
                                  ("dann", GOLD, "DANN")]:
        sub = df[df["model"] == model].sort_values("k")
        if len(sub) == 0:
            continue
        ax.plot(sub["k"], sub["recall"] * 100, color=color, lw=1.8,
                marker="o", markersize=5, label=label)

    # chance aleatória
    k_fine = np.array(K_LIST, dtype=float)
    chance = k_fine / N_GALLERY * 100
    ax.plot(K_LIST, chance, color=GRAY, ls="--", lw=1.0, label="Random chance")

    ax.set_xlabel("k")
    ax.set_ylabel("Recall@k (%)")
    ax.set_ylim(0)
    ax.set_xticks(K_LIST)
    ax.legend(loc="lower right", frameon=False)
    ax.set_title("Recall@k — V-Librasil (fold 1)")

    if synthetic:
        ax.text(0.02, 0.97, "SYNTHETIC DATA", transform=ax.transAxes,
                fontsize=6, color="red", alpha=0.6, va="top")

    fig.savefig(OUT, **SAVE_KW)
    plt.close(fig)
    print(f"Salvo: {OUT}")


if __name__ == "__main__":
    main()
