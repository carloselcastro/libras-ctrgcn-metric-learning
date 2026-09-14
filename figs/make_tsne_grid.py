#!/usr/bin/env python3
"""figs/make_tsne_grid.py → figs/tsne_grid.pdf  (grid 2×2)"""
from __future__ import annotations
import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.manifold import TSNE

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from figs.style import NAVY, GOLD, GRAY, SAVE_KW

OUT = Path(__file__).parent / "tsne_grid.pdf"
CACHE = Path(__file__).parent / "cache"

# Máximo de pontos para t-SNE (performance)
MAX_PTS = 3000


def _load_or_warn(fname):
    p = CACHE / fname
    if not p.exists():
        print(f"  WARNING: {fname} não encontrado — execute extract_embeddings.py")
        return None
    return np.load(p, allow_pickle=True)


def _tsne(emb, seed=42):
    rng = np.random.default_rng(seed)
    n = len(emb)
    idx = rng.choice(n, min(MAX_PTS, n), replace=False)
    pts = TSNE(n_components=2, perplexity=30, random_state=seed,
               n_jobs=-1).fit_transform(emb[idx])
    return pts, idx


def _scatter(ax, xy, color_idx, cmap, n_colors, title, alpha=0.7, s=10):
    sc = ax.scatter(xy[:, 0], xy[:, 1], c=color_idx,
                    cmap=cmap, vmin=0, vmax=n_colors - 1,
                    s=s, alpha=alpha, linewidths=0)
    ax.set_title(title, pad=4)
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    return sc


def main():
    emb_base = _load_or_warn("embeds_baseline.npy")
    emb_dann = _load_or_warn("embeds_dann.npy")
    labels = _load_or_warn("labels.npy")
    signer_ids = _load_or_warn("signer_ids.npy")

    if any(x is None for x in [emb_base, emb_dann, labels, signer_ids]):
        print("Gerando tsne_grid.pdf com dados sintéticos (placeholder).")  # SYNTHETIC
        fig, axes = plt.subplots(2, 2, figsize=(6.5, 6))
        for ax, t in zip(axes.flat, ["(a) Baseline — by signer", "(b) Baseline — by class",
                                      "(c) DANN — by signer", "(d) DANN — by class"]):
            ax.text(0.5, 0.5, f"{t}\n[dados não disponíveis]",
                    ha="center", va="center", transform=ax.transAxes, color=GRAY)
            ax.set_xticks([]); ax.set_yticks([])
        fig.savefig(OUT, **SAVE_KW)
        plt.close(fig)
        print(f"Salvo (placeholder): {OUT}")
        return

    # ── codifica signer_ids e classes ─────────────────────────
    unique_signers = sorted(set(signer_ids))
    signer_map = {s: i for i, s in enumerate(unique_signers)}
    signer_color = np.array([signer_map[s] for s in signer_ids])

    unique_classes = sorted(set(labels))
    n_classes = len(unique_classes)

    # ── t-SNE (mesmos índices para comparação justa) ───────────
    print("Computando t-SNE baseline...")
    xy_base, idx_base = _tsne(emb_base)
    print("Computando t-SNE DANN...")
    xy_dann, idx_dann = _tsne(emb_dann)

    signer_base = signer_color[idx_base]
    label_base = labels[idx_base]
    signer_dann = signer_color[idx_dann]
    label_dann = labels[idx_dann]

    fig, axes = plt.subplots(2, 2, figsize=(6.5, 6.35))
    fig.subplots_adjust(hspace=0.3, wspace=0.15, bottom=0.08)

    n_sig = len(unique_signers)
    cmap_sig = plt.colormaps.get_cmap("tab10").resampled(n_sig)
    cmap_cls = plt.colormaps.get_cmap("tab20").resampled(min(n_classes, 20))

    _scatter(axes[0, 0], xy_base, signer_base, cmap_sig, n_sig,
             "(a) Baseline — by signer")
    _scatter(axes[0, 1], xy_base, label_base % 20, cmap_cls, 20,
             "(b) Baseline — by class")
    _scatter(axes[1, 0], xy_dann, signer_dann, cmap_sig, n_sig,
             "(c) DANN — by signer")
    _scatter(axes[1, 1], xy_dann, label_dann % 20, cmap_cls, 20,
             "(d) DANN — by class")

    # legendas compartilhadas fora da área dos gráficos (evita sobreposição
    # com os pontos do t-SNE)
    sig_items = [(i, s.split("__")[-1]) for s, i in signer_map.items()][:10]
    cls_items = [(i % 20, f"cls {i}") for i in range(min(n_classes, 20))][:10]

    sig_handles = [plt.Line2D([0], [0], marker="o", color="w",
                              markerfacecolor=cmap_sig(i), markersize=5, label=lbl)
                   for i, lbl in sig_items]
    cls_handles = [plt.Line2D([0], [0], marker="o", color="w",
                              markerfacecolor=cmap_cls(i), markersize=5, label=lbl)
                   for i, lbl in cls_items]

    fig.legend(handles=sig_handles, title="signer", fontsize=5.5, title_fontsize=6,
               loc="lower left", bbox_to_anchor=(0.03, 0.0), ncol=3, frameon=False,
               columnspacing=0.8, handletextpad=0.4)
    fig.legend(handles=cls_handles, title="class", fontsize=5.5, title_fontsize=6,
               loc="lower right", bbox_to_anchor=(0.99, 0.0), ncol=5, frameon=False,
               columnspacing=0.8, handletextpad=0.4)

    fig.savefig(OUT, **SAVE_KW)
    plt.close(fig)
    print(f"Salvo: {OUT}")


if __name__ == "__main__":
    main()
