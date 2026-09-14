#!/usr/bin/env python3
"""figs/make_dann_zoom.py → figs/dann_zoom.pdf"""
from __future__ import annotations
import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from figs.style import NAVY, GOLD, GRAY, GOLD_LIGHT, SAVE_KW

OUT = Path(__file__).parent / "dann_zoom.pdf"


def box(ax, cx, cy, w, h, text, facecolor="white", edgecolor=None, fontsize=8):
    ec = edgecolor or NAVY
    p = FancyBboxPatch((cx - w/2, cy - h/2), w, h,
                       boxstyle="round,pad=0.05", linewidth=1.3,
                       edgecolor=ec, facecolor=facecolor, zorder=3)
    ax.add_patch(p)
    ax.text(cx, cy, text, ha="center", va="center",
            fontsize=fontsize, color=ec, fontweight="bold", zorder=4)


def arr(ax, x0, y0, x1, y1, color=NAVY, label="", label_side="top"):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle="-|>", color=color, lw=1.4,
                                mutation_scale=13), zorder=2)
    if label:
        mx, my = (x0 + x1) / 2, (y0 + y1) / 2
        dy = 0.12 if label_side == "top" else -0.12
        ax.text(mx, my + dy, label, ha="center", va="center",
                fontsize=7, color=color, fontstyle="italic")


def main():
    fig, ax = plt.subplots(figsize=(4.5, 2.6))
    ax.set_xlim(0, 6)
    ax.set_ylim(0, 3)
    ax.axis("off")

    # Embedding z
    box(ax, 1.1, 1.5, 1.0, 0.5, "z", facecolor="#EEF2FF", fontsize=11)

    # Ramo superior: sign classifier (gold)
    box(ax, 4.2, 2.35, 2.2, 0.5, "Sign classifier head",
        facecolor=GOLD_LIGHT, edgecolor=GOLD, fontsize=8)
    arr(ax, 1.6, 1.65, 4.2 - 1.1, 2.35, color=GOLD, label="∇ forward", label_side="top")

    # Ramo inferior: GRL → MLP → softmax (navy)
    box(ax, 2.6, 0.75, 1.0, 0.45, "GRL\n(×−α)", facecolor="#E8EEF8", edgecolor=NAVY, fontsize=7.5)
    box(ax, 3.9, 0.75, 0.9, 0.45, "MLP", facecolor="white", edgecolor=NAVY, fontsize=8)
    box(ax, 5.2, 0.75, 1.2, 0.45, "softmax\n(6 signers)", facecolor="white",
        edgecolor=NAVY, fontsize=7.5)

    arr(ax, 1.6, 1.35, 2.1, 0.75, color=NAVY)
    arr(ax, 3.1, 0.75, 3.45, 0.75, color=NAVY)
    arr(ax, 4.35, 0.75, 4.6, 0.75, color=NAVY)

    # anotação gradiente reverso
    arr(ax, 2.6, 1.05, 2.6, 1.35, color="#CC2200",
        label="∇ reverse", label_side="top")

    # anotação alpha
    ax.text(3.0, 0.2,
            r"$\alpha(t)=\lambda_{\mathrm{DANN}}\cdot\frac{2}{1+e^{-10p}}-1$"
            "\n" r"max $\rightarrow$ log(6) $\approx$ 1.79",
            ha="center", va="center", fontsize=7, color=GRAY, style="italic")

    fig.savefig(OUT, **SAVE_KW)
    plt.close(fig)
    print(f"Salvo: {OUT}")


if __name__ == "__main__":
    main()
