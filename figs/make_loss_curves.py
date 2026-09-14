#!/usr/bin/env python3
"""figs/make_loss_curves.py → figs/loss_curves.pdf"""
from __future__ import annotations
import math
import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from figs.style import NAVY, GOLD, GRAY, SAVE_KW

OUT = Path(__file__).parent / "loss_curves.pdf"
HIST_BASE = Path("results/ctrgcn_joint_random/history.csv")
HIST_DANN = Path("results/ctrgcn_dann_fold1/history.csv")


def _synthetic_base(n=40):
    """Fallback: dados sintéticos plausíveis."""  # SYNTHETIC DATA — replace
    ep = np.arange(1, n + 1)
    arc = 13.0 * np.exp(-0.12 * ep) + 0.8 + 0.3 * np.random.default_rng(0).standard_normal(n)
    arc = np.clip(arc, 0.3, 14)
    minds = np.clip(0.86 * (1 - np.exp(-0.15 * ep)) + 0.02 * np.random.default_rng(1).standard_normal(n), 0, 1)
    return pd.DataFrame({"epoch": ep, "tr_arc": arc, "minds_top1": minds})


def _synthetic_dann(n=40):  # SYNTHETIC DATA — replace
    ep = np.arange(1, n + 1)
    arc = 13.5 * np.exp(-0.11 * ep) + 0.9 + 0.3 * np.random.default_rng(2).standard_normal(n)
    dann = 0.84 + 0.63 * (1 - np.exp(-0.09 * ep)) + 0.05 * np.random.default_rng(3).standard_normal(n)
    minds = np.clip(0.915 * (1 - np.exp(-0.13 * ep)) + 0.02 * np.random.default_rng(4).standard_normal(n), 0, 1)
    return pd.DataFrame({"epoch": ep, "tr_arc": arc, "tr_dann": dann, "minds_top1": minds})


def main():
    if HIST_BASE.exists():
        df_base = pd.read_csv(HIST_BASE)
        synthetic = False
    else:
        print(f"WARNING: {HIST_BASE} não encontrado — usando dados sintéticos")
        df_base = _synthetic_base()
        synthetic = True

    if HIST_DANN.exists():
        df_dann = pd.read_csv(HIST_DANN)
    else:
        print(f"WARNING: {HIST_DANN} não encontrado — usando dados sintéticos")
        df_dann = _synthetic_dann()
        synthetic = True

    fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.6))
    fig.subplots_adjust(wspace=0.35)

    # ── subplot esquerdo: Loss ─────────────────────────────────
    ax = axes[0]
    ax.plot(df_dann["epoch"], df_dann["tr_arc"], color=NAVY, lw=1.5,
            label=r"$L_{\mathrm{ArcFace}}$")
    if "tr_dann" in df_dann.columns:
        ax.plot(df_dann["epoch"], df_dann["tr_dann"], color=GOLD, lw=1.5,
                label=r"$L_{\mathrm{DANN}}$")
    # linha tracejada max entropy
    max_ent = math.log(6)
    ax.axhline(max_ent, color=GRAY, ls="--", lw=1.0,
               label=f"max entropy (6 signers) = {max_ent:.2f}")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title("Training losses")
    ax.legend(loc="upper right", frameon=False)
    if synthetic:
        ax.text(0.02, 0.02, "SYNTHETIC", transform=ax.transAxes,
                fontsize=6, color="red", alpha=0.6)

    # ── subplot direito: MINDS Top-1 ───────────────────────────
    ax = axes[1]
    ax.plot(df_base["epoch"], df_base["minds_top1"] * 100, color=NAVY, lw=1.5,
            label="Baseline")
    ax.plot(df_dann["epoch"], df_dann["minds_top1"] * 100, color=GOLD, lw=1.5,
            label="DANN")

    # anotações valor final
    for df, color, label in [(df_base, NAVY, ""), (df_dann, GOLD, "")]:
        last = df["minds_top1"].iloc[-1] * 100
        ax.annotate(f"{last:.1f}%",
                    xy=(df["epoch"].iloc[-1], last),
                    xytext=(3, 3), textcoords="offset points",
                    fontsize=7, color=color)

    ax.set_xlabel("Epoch")
    ax.set_ylabel("Top-1 (%)")
    ax.set_title("MINDS validation Top-1")
    ax.set_ylim(0, 100)
    ax.legend(loc="lower right", frameon=False)
    if synthetic:
        ax.text(0.02, 0.02, "SYNTHETIC", transform=ax.transAxes,
                fontsize=6, color="red", alpha=0.6)

    fig.savefig(OUT, **SAVE_KW)
    plt.close(fig)
    print(f"Salvo: {OUT}")


if __name__ == "__main__":
    main()
