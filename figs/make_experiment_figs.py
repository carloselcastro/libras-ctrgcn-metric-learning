#!/usr/bin/env python3
"""
figs/make_experiment_figs.py
==============================
Generates all experiment figures from results CSVs.

Inputs:
  results/summary_main.csv       — from eval/aggregate_results.py
  results/recall_at_k.csv        — from eval/recall_at_k_extended.py
  results/signer_probe_results.csv — from eval/signer_probe_extended.py
  results/deltas.csv             — from eval/aggregate_results.py

Outputs (all PDF):
  figs/fig_minds_top1.pdf        — MINDS Top-1 barplot with CI
  figs/fig_vlibrasil_r1_r5.pdf   — V-Librasil R@1 and R@5 barplot with CI
  figs/fig_recall_at_k.pdf       — Recall@k curves per config
  figs/fig_delta_dann.pdf        — DANN-Baseline delta per metric
  figs/fig_signer_probe.pdf      — Probe accuracy before/after DANN

Usage:
  python -m figs.make_experiment_figs
  python -m figs.make_experiment_figs --results-dir results
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FIGS_DIR = ROOT / "figs"

# ── Style ────────────────────────────────────────────────────────────────────

plt.rcParams.update({
    "font.family": "serif",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 150,
})

CONFIG_LABELS = {
    "joint_random_aug":  "Baseline\n(joint+aug)",
    "dann_standard_aug": "DANN\n(joint+aug)",
    "no_aug":            "Baseline\n(no-aug)",
    "dann_no_aug":       "DANN\n(no-aug)",
    "ce_only":           "CE-only",
    "arcface_only":      "ArcFace-only",
}

CONFIG_COLORS = {
    "joint_random_aug":  "#4C72B0",
    "dann_standard_aug": "#DD8452",
    "no_aug":            "#55A868",
    "dann_no_aug":       "#C44E52",
    "ce_only":           "#8172B2",
    "arcface_only":      "#937860",
}

CONFIG_ORDER = ["joint_random_aug", "dann_standard_aug", "no_aug",
                "dann_no_aug", "ce_only", "arcface_only"]


def _bar_with_ci(ax, configs, means, ci_lo, ci_hi, colors, labels):
    xs = np.arange(len(configs))
    bars = ax.bar(xs, means * 100, color=[colors.get(c, "#888888") for c in configs],
                  alpha=0.85, width=0.6, zorder=3)
    yerr_lo = (means - ci_lo) * 100
    yerr_hi = (ci_hi - means) * 100
    ax.errorbar(xs, means * 100, yerr=[yerr_lo, yerr_hi], fmt="none",
                color="black", capsize=4, linewidth=1.2, zorder=4)
    ax.set_xticks(xs)
    ax.set_xticklabels([labels.get(c, c) for c in configs], fontsize=8)
    ax.yaxis.set_major_formatter(ticker.PercentFormatter())
    ax.grid(axis="y", alpha=0.3, zorder=0)
    return bars


# ── Figure 1: MINDS Top-1 ─────────────────────────────────────────────────────

def fig_minds_top1(df_summary: pd.DataFrame, out: Path) -> None:
    sub = df_summary[(df_summary["dataset"] == "minds-libras") &
                     (df_summary["metric"] == "top1")].copy()
    if sub.empty:
        print("[SKIP] fig_minds_top1: no data")
        return

    sub = sub.set_index("config").reindex([c for c in CONFIG_ORDER if c in sub["config"].values])
    sub = sub.dropna(subset=["mean"])

    fig, ax = plt.subplots(figsize=(7, 4))
    _bar_with_ci(ax, sub.index.tolist(),
                 sub["mean"].values, sub["ci_lo_95"].values, sub["ci_hi_95"].values,
                 CONFIG_COLORS, CONFIG_LABELS)
    ax.set_ylabel("MINDS-Libras Top-1 (%)")
    ax.set_title("MINDS-Libras Closed-Set Recognition")
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


# ── Figure 2: V-Librasil R@1 and R@5 ────────────────────────────────────────

def fig_vlibrasil_r1_r5(df_summary: pd.DataFrame, out: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=False)
    for ax, metric, ylabel in zip(axes, ["top1", "top5"], ["R@1 (%)", "R@5 (%)"]):
        sub = df_summary[(df_summary["dataset"] == "v-librasil") &
                         (df_summary["metric"] == metric)].copy()
        if sub.empty:
            ax.set_title(f"V-Librasil {ylabel} — no data")
            continue
        sub = sub.set_index("config").reindex([c for c in CONFIG_ORDER if c in sub["config"].values])
        sub = sub.dropna(subset=["mean"])
        _bar_with_ci(ax, sub.index.tolist(),
                     sub["mean"].values, sub["ci_lo_95"].values, sub["ci_hi_95"].values,
                     CONFIG_COLORS, CONFIG_LABELS)
        ax.set_ylabel(ylabel)
        ax.set_title(f"V-Librasil {ylabel}")
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


# ── Figure 3: Recall@k curves ────────────────────────────────────────────────

def fig_recall_at_k(df_rk: pd.DataFrame, out: Path) -> None:
    configs = df_rk["config"].unique()
    styles = ["-o", "-s", "-^", "-D", "-v", "-P", "-X"]
    fig, ax = plt.subplots(figsize=(7, 5))
    for i, config in enumerate(configs):
        sub = df_rk[df_rk["config"] == config]
        mean = sub.groupby("k")["recall"].mean()
        std = sub.groupby("k")["recall"].std().fillna(0)
        ks = mean.index.tolist()
        ax.errorbar(ks, mean.values * 100, yerr=std.values * 100,
                    fmt=styles[i % len(styles)], label=config, capsize=3)
    ax.set_xlabel("k")
    ax.set_ylabel("Recall@k (%)")
    ax.set_title("V-Librasil Recall@k Curves")
    ax.set_xscale("log")
    ax.set_xticks(sorted(df_rk["k"].unique()))
    ax.get_xaxis().set_major_formatter(ticker.ScalarFormatter())
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


# ── Figure 4: DANN-Baseline deltas ──────────────────────────────────────────

def fig_delta_dann(df_deltas: pd.DataFrame, out: Path) -> None:
    # Show deltas for main comparison (standard aug)
    sub = df_deltas[df_deltas["comparison"] == "DANN vs Baseline (standard aug)"].copy()
    if sub.empty:
        print("[SKIP] fig_delta_dann: no delta data")
        return

    metric_labels = {"top1": "R@1 / Top-1", "top5": "R@5 / Top-5", "top10": "R@10"}
    datasets = ["minds-libras", "v-librasil"]

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, dataset in zip(axes, datasets):
        rows = sub[sub["dataset"] == dataset].copy()
        rows = rows.set_index("metric").reindex(["top1", "top5", "top10"]).dropna()
        xs = np.arange(len(rows))
        colors = ["green" if v >= 0 else "red" for v in rows["mean_delta"]]
        d_vals = rows["mean_delta"].values * 100
        ax.bar(xs, d_vals, color=colors, alpha=0.75, width=0.5)
        yerr_lo = (rows["mean_delta"] - rows["ci_lo_95"]).clip(lower=0).values * 100
        yerr_hi = (rows["ci_hi_95"] - rows["mean_delta"]).clip(lower=0).values * 100
        ax.errorbar(xs, d_vals, yerr=[yerr_lo, yerr_hi],
                    fmt="none", color="black", capsize=4)
        ax.axhline(0, color="black", linewidth=0.8, linestyle="--")
        ax.set_xticks(xs)
        ax.set_xticklabels([metric_labels.get(m, m) for m in rows.index], fontsize=9)
        ax.set_ylabel("DANN − Baseline (pp)")
        ax.set_title(f"DANN Gain — {dataset}")
        ax.yaxis.set_major_formatter(ticker.PercentFormatter())
        ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


# ── Figure 5: Signer probe before/after DANN ────────────────────────────────

def fig_signer_probe(df_probe: pd.DataFrame, out: Path) -> None:
    sub = df_probe[(df_probe["probe"] == "LogisticRegression") &
                   (df_probe["metric"] == "accuracy")].copy()
    if sub.empty:
        print("[SKIP] fig_signer_probe: no probe data")
        return

    datasets = ["v-librasil", "minds-libras"]
    models = sub["model"].unique().tolist()
    x = np.arange(len(datasets))
    width = 0.35
    colors = ["#4C72B0", "#DD8452"]

    fig, ax = plt.subplots(figsize=(6, 4))
    for i, (model, color) in enumerate(zip(models, colors)):
        means, stds = [], []
        for ds in datasets:
            row = sub[(sub["model"] == model) & (sub["dataset"] == ds)]
            if row.empty:
                means.append(0); stds.append(0)
            else:
                means.append(float(row["mean"].values[0]))
                stds.append(float(row["std"].values[0]))
        offset = (i - 0.5) * width
        ax.bar(x + offset, np.array(means) * 100, width * 0.9, label=model,
               color=color, alpha=0.85, zorder=3)
        ax.errorbar(x + offset, np.array(means) * 100, yerr=np.array(stds) * 100,
                    fmt="none", color="black", capsize=3, zorder=4)

    # Chance baselines (approximate)
    for j, ds in enumerate(datasets):
        chance_row = sub[sub["dataset"] == ds]
        if not chance_row.empty:
            chance = float(chance_row["chance"].values[0])
            ax.hlines(chance * 100, j - width, j + width, colors="gray",
                      linestyles="--", linewidth=1)

    ax.set_xticks(x)
    ax.set_xticklabels(datasets)
    ax.set_ylabel("Signer Probe Accuracy (%)")
    ax.set_title("Signer Identity Probe (LR, 5-fold CV)")
    ax.legend(fontsize=8)
    ax.yaxis.set_major_formatter(ticker.PercentFormatter())
    ax.grid(axis="y", alpha=0.3, zorder=0)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", default=str(ROOT / "results"))
    args = ap.parse_args()
    results_dir = Path(args.results_dir)

    def load_csv(name: str) -> pd.DataFrame | None:
        p = results_dir / name
        if not p.exists():
            print(f"[WARN] {p} not found — some figures will be skipped")
            return None
        return pd.read_csv(p)

    df_summary = load_csv("summary_main.csv")
    df_rk      = load_csv("recall_at_k.csv")
    df_probe   = load_csv("signer_probe_results.csv")
    df_deltas  = load_csv("deltas.csv")

    FIGS_DIR.mkdir(parents=True, exist_ok=True)

    if df_summary is not None:
        fig_minds_top1(df_summary, FIGS_DIR / "fig_minds_top1.pdf")
        fig_vlibrasil_r1_r5(df_summary, FIGS_DIR / "fig_vlibrasil_r1_r5.pdf")

    if df_rk is not None:
        fig_recall_at_k(df_rk, FIGS_DIR / "fig_recall_at_k.pdf")

    if df_deltas is not None:
        fig_delta_dann(df_deltas, FIGS_DIR / "fig_delta_dann.pdf")

    if df_probe is not None:
        fig_signer_probe(df_probe, FIGS_DIR / "fig_signer_probe.pdf")

    print("\nAll figures complete.")


if __name__ == "__main__":
    main()
