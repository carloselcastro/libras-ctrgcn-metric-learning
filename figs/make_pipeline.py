#!/usr/bin/env python3
"""figs/make_pipeline.py → figs/pipeline.pdf"""
from __future__ import annotations
import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from figs.style import NAVY, GOLD, GRAY, GOLD_LIGHT, SAVE_KW

OUT = Path(__file__).parent / "pipeline.pdf"

TOP_Y  = 2.15   # y-center of main chain
BOT_Y  = 0.72   # y-center of branch heads
FORK_Y = 1.44   # y of horizontal bus
BH     = 0.62   # box height


def box(ax, cx, cy, w, h, text, subtext="", facecolor="white",
        edgecolor=None, fontsize=8.5, subsize=7.0):
    ec = edgecolor or NAVY
    ax.add_patch(FancyBboxPatch(
        (cx - w / 2, cy - h / 2), w, h,
        boxstyle="round,pad=0.05", linewidth=1.3,
        edgecolor=ec, facecolor=facecolor, zorder=3,
    ))
    dy = 0.11 if subtext else 0.0
    ax.text(cx, cy + dy, text, ha="center", va="center",
            fontsize=fontsize, color=NAVY, fontweight="bold",
            linespacing=1.25, zorder=4)
    if subtext:
        ax.text(cx, cy - 0.17, subtext, ha="center", va="center",
                fontsize=subsize, color=GRAY, zorder=4)


def arrow(ax, x0, y0, x1, y1, color=NAVY, lw=1.3):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle="-|>", color=color,
                                lw=lw, mutation_scale=13),
                zorder=2)


def main():
    fig, ax = plt.subplots(figsize=(10.0, 3.5))
    ax.set_xlim(-0.3, 13.0)
    ax.set_ylim(-0.45, 2.85)
    ax.axis("off")

    # ── Main chain (top row) ──────────────────────────────────
    chain = [
        #  cx     cy    w     h    label                  subtext
        (0.80,  TOP_Y, 1.25, BH,  "Webcam\nframe",       ""),
        (2.65,  TOP_Y, 1.45, BH,  "MediaPipe\nTasks",    "65 kpts"),
        (4.60,  TOP_Y, 1.60, BH,  "Norm. +\n4-stream",   "Jnt/Bone/Motion"),
        (6.60,  TOP_Y, 1.60, BH,  "CTR-GCN\nbackbone",   "~1.03M params"),
        (8.55,  TOP_Y, 1.50, BH,  "Embedding\n"
                                   r"$z\in\mathbb{R}^d$", ""),
    ]
    emb_cx  = chain[-1][0]
    emb_bot = TOP_Y - BH / 2

    for args in chain:
        box(ax, *args)

    for i in range(len(chain) - 1):
        x0 = chain[i][0]  + chain[i][2]  / 2
        x1 = chain[i+1][0] - chain[i+1][2] / 2
        arrow(ax, x0, TOP_Y, x1, TOP_Y)

    # 4-stream annotation
    ax.text(5.5, 1.50,
            "Joint | Bone | Joint-motion | Bone-motion  →  12 ch",
            ha="center", fontsize=6.5, color=GRAY, style="italic")

    # ── Fork: vertical stub + horizontal bus ──────────────────
    # Vertical stub: embedding bottom → fork bus
    ax.plot([emb_cx, emb_cx], [emb_bot, FORK_Y],
            color=NAVY, lw=1.4, solid_capstyle="round", zorder=2)

    # Horizontal dotted bus
    BUS_LEFT, BUS_RIGHT = 2.5, 11.3
    ax.plot([BUS_LEFT, BUS_RIGHT], [FORK_Y, FORK_Y],
            color=GRAY, lw=1.0, ls=":", zorder=2)

    # ── Branch heads (bottom row) ─────────────────────────────
    heads = [
        #  cx     bw    title                      subtext                         fc          ec          loss
        (2.50,  2.05, "ArcFace head",          "Classifier (MINDS, 20)",
         GOLD_LIGHT, GOLD,     r"$\mathcal{L}_\mathrm{ArcFace}$"),

        (6.90,  2.30, "k-NN cosine",           "Retrieval (V-Librasil, 1327)",
         "white",     NAVY,     ""),

        (11.25, 2.30, r"GRL $(-\alpha)$ + MLP", "Signer disc. (6)",
         "#FFE5E5",   "#CC2200", r"$\mathcal{L}_\mathrm{DANN}$"),
    ]

    for bcx, bw, bt, bst, bfc, bec, bloss in heads:
        box(ax, bcx, BOT_Y, bw, BH, bt, bst,
            facecolor=bfc, edgecolor=bec, fontsize=8.5)
        # Arrow: bus → box top
        arrow(ax, bcx, FORK_Y, bcx, BOT_Y + BH / 2, color=bec, lw=1.4)
        # Loss label below box
        if bloss:
            ax.text(bcx, BOT_Y - BH / 2 - 0.14, bloss,
                    ha="center", va="top", fontsize=8.5,
                    color=bec, style="italic", zorder=5)

    fig.savefig(OUT, **SAVE_KW)
    plt.close(fig)
    print(f"Salvo: {OUT}")


if __name__ == "__main__":
    main()
