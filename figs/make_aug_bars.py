#!/usr/bin/env python3
"""figs/make_aug_bars.py → figs/aug_bars.pdf

Ablação de tipo de augmentação (fold 1, seed 42).
Condições:
    results/ablation_aug_none/test.txt       → No aug
    results/ablation_aug_spatial/test.txt    → Spatial only
    results/ablation_aug_temporal/test.txt   → Temporal only
    results/ctrgcn_joint_random/test.txt     → Spatial+Temporal
"""
from __future__ import annotations
import re, sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

OUT = Path(__file__).parent / "aug_bars.pdf"

# ── Paleta consistente com main_results_barplot ────────────────────────────────
C_MINDS  = "#2a5f8f"   # deep blue  (MINDS bars)
C_VLIB   = "#4aaa72"   # green      (V-Librasil bars)
C_DARK   = "#222222"
C_GREY   = "#888888"

CONDITIONS = [
    ("No aug",           "results/ablation_aug_none/test.txt"),
    ("Spatial\nonly",    "results/ablation_aug_spatial/test.txt"),
    ("Temporal\nonly",   "results/ablation_aug_temporal/test.txt"),
    ("Spatial+\nTemporal", "results/ctrgcn_joint_random/test.txt"),
]


def _parse_test(path: Path):
    if not path.exists():
        return np.nan, np.nan
    txt = path.read_text()
    m1 = re.search(r"TEST minds top-1:\s+([\d.]+)", txt)
    v5 = re.search(r"TEST v-librasil top-5:\s+([\d.]+)", txt)
    minds = float(m1.group(1)) if m1 else np.nan
    vtop5 = float(v5.group(1)) if v5 else np.nan
    return minds, vtop5


def main():
    minds_vals, vtop5_vals, labels = [], [], []
    for label, rel_path in CONDITIONS:
        m, v = _parse_test(ROOT / rel_path)
        minds_vals.append(m * 100 if not np.isnan(m) else np.nan)
        vtop5_vals.append(v * 100 if not np.isnan(v) else np.nan)
        labels.append(label)

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    fig, ax1 = plt.subplots(figsize=(5.0, 3.2))
    ax2 = ax1.twinx()
    ax2.spines["top"].set_visible(False)

    x  = np.arange(len(labels))
    bw = 0.32

    b1 = ax1.bar(x - bw/2, minds_vals, bw, color=C_MINDS,
                 label="MINDS Top-1", alpha=0.92, zorder=3,
                 edgecolor="white", linewidth=0.5)
    b2 = ax2.bar(x + bw/2, vtop5_vals, bw, color=C_VLIB,
                 label="V-Librasil R@5", alpha=0.92, zorder=3,
                 edgecolor="white", linewidth=0.5)

    # reference lines (No aug baseline)
    if not np.isnan(minds_vals[0]):
        ax1.axhline(minds_vals[0], color=C_MINDS, ls="--", lw=0.9,
                    alpha=0.45, zorder=2)
    if not np.isnan(vtop5_vals[0]):
        ax2.axhline(vtop5_vals[0], color=C_VLIB,  ls="--", lw=0.9,
                    alpha=0.45, zorder=2)

    # value labels above bars
    for bar, val, ax in ([(b, v, ax1) for b, v in zip(b1, minds_vals)] +
                          [(b, v, ax2) for b, v in zip(b2, vtop5_vals)]):
        if not np.isnan(val):
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 0.5,
                    f"{val:.1f}", ha="center", va="bottom",
                    fontsize=6.8, color=C_DARK)
        else:
            ax.text(bar.get_x() + bar.get_width() / 2, 1.5,
                    "?", ha="center", va="bottom", fontsize=8, color="red")

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.0, ha="center")
    ax1.set_ylabel("MINDS Top-1 (%)", color=C_MINDS, fontsize=8.5)
    ax1.tick_params(axis="y", colors=C_MINDS)
    ax1.set_ylim(0, 105)
    ax1.yaxis.grid(True, linestyle="--", lw=0.4, color="#dddddd", zorder=0)
    ax1.set_axisbelow(True)

    ax2.set_ylabel("V-Librasil R@5 (%)", color=C_VLIB, fontsize=8.5)
    ax2.tick_params(axis="y", colors=C_VLIB)
    ax2.set_ylim(0, 26)
    ax2.spines["right"].set_visible(True)
    ax2.spines["right"].set_color("#cccccc")

    # legend above the plot — clear of bars and x-axis labels
    patch1 = mpatches.Patch(color=C_MINDS, label="MINDS Top-1 (%)")
    patch2 = mpatches.Patch(color=C_VLIB,  label="V-Librasil R@5 (%)")
    fig.legend(handles=[patch1, patch2], loc="upper center", ncol=2,
               fontsize=8.0, frameon=False,
               bbox_to_anchor=(0.5, 1.03),
               handlelength=1.2, handleheight=0.9, columnspacing=1.2)

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(OUT, bbox_inches="tight", dpi=300)
    plt.close(fig)
    print(f"Salvo: {OUT}")


if __name__ == "__main__":
    main()
