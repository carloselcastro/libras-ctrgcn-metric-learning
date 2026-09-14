#!/usr/bin/env python3
"""figs/make_teaser.py → figs/teaser.pdf  (3 panels)

Painel A: skeleton overlay sobre fundo escuro.
Painel B: t-SNE baseline colorido por signer.
Painel C: t-SNE DANN colorido por classe.
"""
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

ROOT = Path(__file__).resolve().parents[1]
CACHE = Path(__file__).parent / "cache"
OUT = Path(__file__).parent / "teaser.pdf"

N_POSE = 23

# Conexões de pose (índices MediaPipe)
POSE_BONES = [
    (0,1),(1,2),(2,3),(3,7),(0,4),(4,5),(5,6),(6,8),
    (9,10),(11,12),(11,13),(13,15),(12,14),(14,16),
    (11,23),(12,24),(23,24),(23,25),(24,26),(25,27),(26,28),
]
# Conexões de mão (índice local dentro de cada sub-grafo de 21 nós)
HAND_BONES = [
    (0,1),(1,2),(2,3),(3,4),
    (0,5),(5,6),(6,7),(7,8),
    (0,9),(9,10),(10,11),(11,12),
    (0,13),(13,14),(14,15),(15,16),
    (0,17),(17,18),(18,19),(19,20),
]


def _pick_sample_npy() -> Path | None:
    """Escolhe um .npy representativo do test set (fold1)."""
    split_csv = ROOT / "splits/loo/fold1/test.csv"
    if not split_csv.exists():
        return None
    import pandas as pd
    df = pd.read_csv(split_csv)
    ok = df[df["dataset"] == "minds-libras"]["path_resolvido"]
    if ok.empty:
        return None
    p = Path(ROOT / ok.iloc[0])
    return p if p.exists() else None


def _draw_skeleton(ax, xy65):
    """xy65: (65, 2) — coordenadas normalizadas [0,1]."""
    ax.set_facecolor("#1a1a2e")
    ax.set_xlim(0, 1); ax.set_ylim(1, 0)   # y invertido (imagem)
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)

    pose_xy = xy65[:N_POSE]
    hand_l = xy65[N_POSE:N_POSE + 21]
    hand_r = xy65[N_POSE + 21:]

    # bones pose
    for a, b in POSE_BONES:
        if a < N_POSE and b < N_POSE:
            ax.plot([pose_xy[a, 0], pose_xy[b, 0]],
                    [pose_xy[a, 1], pose_xy[b, 1]],
                    color=GRAY, lw=0.8, alpha=0.7, zorder=1)
    # bones mão
    for hand, color in [(hand_l, "#5588ff"), (hand_r, "#5588ff")]:
        for a, b in HAND_BONES:
            ax.plot([hand[a, 0], hand[b, 0]],
                    [hand[a, 1], hand[b, 1]],
                    color=color, lw=0.7, alpha=0.6, zorder=1)

    # joints
    ax.scatter(pose_xy[:, 0], pose_xy[:, 1], s=14, color=NAVY,
               zorder=3, edgecolors="none")
    for hand in [hand_l, hand_r]:
        ax.scatter(hand[:, 0], hand[:, 1], s=8, color=GOLD,
                   zorder=3, edgecolors="none")

    ax.set_title("A — Skeleton overlay", pad=4, fontsize=9)


def _draw_tsne(ax, xy2d, color_idx, cmap, n_colors, title):
    ax.scatter(xy2d[:, 0], xy2d[:, 1], c=color_idx,
               cmap=cmap, vmin=0, vmax=n_colors - 1,
               s=8, alpha=0.7, linewidths=0)
    ax.set_title(title, pad=4, fontsize=9)
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)


def main():
    fig, axes = plt.subplots(1, 3, figsize=(7.5, 2.6))
    fig.subplots_adjust(wspace=0.12)

    # ── Painel A: skeleton ─────────────────────────────────────
    npy_path = _pick_sample_npy()
    if npy_path:
        raw = np.load(str(npy_path))
        if raw.ndim == 2 and raw.shape[1] == 195:
            frame_idx = raw.shape[0] // 2
            coords = np.nan_to_num(raw[frame_idx], nan=0.5).reshape(65, 3)
            xy65 = coords[:, :2]
        else:
            xy65 = None
    else:
        xy65 = None

    if xy65 is None:   # fallback sintético  # SYNTHETIC DATA — replace
        rng = np.random.default_rng(99)
        xy65 = np.clip(rng.normal(0.5, 0.15, (65, 2)), 0.05, 0.95)

    _draw_skeleton(axes[0], xy65)

    # ── Painéis B e C: t-SNE ──────────────────────────────────
    needed = ["embeds_baseline.npy", "embeds_dann.npy",
              "labels.npy", "signer_ids.npy"]
    available = all((CACHE / f).exists() for f in needed)

    if available:
        emb_base = np.load(CACHE / "embeds_baseline.npy")
        emb_dann = np.load(CACHE / "embeds_dann.npy")
        labels = np.load(CACHE / "labels.npy")
        signer_ids = np.load(CACHE / "signer_ids.npy", allow_pickle=True)

        # subsample
        MAX = 2000
        rng = np.random.default_rng(42)
        idx = rng.choice(len(labels), min(MAX, len(labels)), replace=False)

        def _fit(emb):
            return TSNE(n_components=2, perplexity=30, random_state=42,
                        n_jobs=-1).fit_transform(emb[idx])

        print("t-SNE baseline..."); xy_base = _fit(emb_base)
        print("t-SNE DANN...");     xy_dann = _fit(emb_dann)

        signer_sub = signer_ids[idx]
        label_sub = labels[idx]

        uniq_sig = sorted(set(signer_sub))
        sig_int = np.array([uniq_sig.index(s) for s in signer_sub])

        _draw_tsne(axes[1], xy_base, sig_int,
                   plt.colormaps.get_cmap("tab10").resampled(len(uniq_sig)), len(uniq_sig),
                   "B — Baseline (by signer)")
        _draw_tsne(axes[2], xy_dann, label_sub % 20,
                   plt.colormaps.get_cmap("tab20").resampled(20), 20,
                   "C — DANN (by class)")
    else:
        print("WARNING: embeddings não disponíveis — painéis B/C são placeholders")
        for ax, title in [(axes[1], "B — Baseline (by signer)"),
                          (axes[2], "C — DANN (by class)")]:
            ax.text(0.5, 0.5, f"{title}\n[run extract_embeddings.py]",
                    ha="center", va="center", transform=ax.transAxes,
                    fontsize=7, color=GRAY)
            ax.set_xticks([]); ax.set_yticks([])

    plt.tight_layout(pad=0.5)
    fig.savefig(OUT, **SAVE_KW)
    plt.close(fig)
    print(f"Salvo: {OUT}")


if __name__ == "__main__":
    main()
