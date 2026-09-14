#!/usr/bin/env python3
"""
figs/extract_embeddings.py
===========================
Extrai embeddings do penultimate layer (backbone output) para os
modelos baseline e DANN (fold1) e salva em figs/cache/.

Saídas:
    figs/cache/embeds_baseline.npy   (N, D)
    figs/cache/embeds_dann.npy       (N, D)
    figs/cache/labels.npy            (N,)  — índice de classe
    figs/cache/class_names.npy       (N,)  — nome da classe (str)
    figs/cache/signer_ids.npy        (N,)  — signer_key (str)
    figs/cache/datasets.npy          (N,)  — "minds-libras" ou "v-librasil"

Os arrays têm o mesmo N (amostras do test+gallery do fold1).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.skeleton_dataset import SkeletonDataset, make_label_map
from models.graph import get_adjacency
from models.ctr_gcn import CTRGCN
from models.heads import ArcFaceHead

FOLD_DIR = ROOT / "splits/loo/fold1"
CKPT_BASE = ROOT / "results/ctrgcn_joint_random/best.pt"
CKPT_DANN = ROOT / "results/ctrgcn_dann_fold1/best.pt"
CACHE_DIR = ROOT / "figs/cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)


def _load_backbone(ckpt_path: Path, device: torch.device):
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    args = ckpt["args"]
    A = get_adjacency()
    backbone = CTRGCN(in_channels=12, adjacency=A,
                      base_ch=args.get("base_ch", 64)).to(device)
    backbone.load_state_dict(ckpt["backbone"])
    backbone.eval()
    return backbone, ckpt["label_map"]


@torch.no_grad()
def _extract(backbone, loader, device) -> np.ndarray:
    all_emb = []
    for batch in loader:
        x = batch[0].to(device)   # (B, 12, T, V)
        e = backbone(x)            # (B, D)
        all_emb.append(e.cpu().numpy())
    return np.concatenate(all_emb, axis=0)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # ── carrega splits ─────────────────────────────────────────
    if not FOLD_DIR.exists():
        print(f"ERROR: fold dir não encontrado: {FOLD_DIR}")
        sys.exit(1)

    df_test = pd.read_csv(FOLD_DIR / "test.csv")
    df_gallery = pd.read_csv(FOLD_DIR / "gallery.csv")
    df_all = pd.concat([df_test, df_gallery], ignore_index=True)

    print(f"Total amostras: {len(df_all)} (test={len(df_test)}, gallery={len(df_gallery)})")

    # ── label map a partir do treino ───────────────────────────
    df_train = pd.read_csv(FOLD_DIR / "train.csv")
    label_map = make_label_map(df_train)
    df_all = df_all[df_all["class"].isin(label_map)].reset_index(drop=True)

    ds = SkeletonDataset(df_all, label_map, ROOT / "landmarks", T_fix=60)
    loader = DataLoader(ds, batch_size=64, shuffle=False, num_workers=4)

    # ── salva metadados ────────────────────────────────────────
    labels = np.array([label_map[c] for c in df_all["class"]])
    class_names = df_all["class"].to_numpy()
    signer_ids = df_all["signer_key"].to_numpy()
    datasets = df_all["dataset"].to_numpy()

    np.save(CACHE_DIR / "labels.npy", labels)
    np.save(CACHE_DIR / "class_names.npy", class_names)
    np.save(CACHE_DIR / "signer_ids.npy", signer_ids)
    np.save(CACHE_DIR / "datasets.npy", datasets)

    # ── extrai embeddings baseline ─────────────────────────────
    if not CKPT_BASE.exists():
        print(f"WARNING: checkpoint baseline não encontrado: {CKPT_BASE}")
    else:
        print("Extraindo embeddings baseline...")
        backbone, _ = _load_backbone(CKPT_BASE, device)
        emb_base = _extract(backbone, loader, device)
        np.save(CACHE_DIR / "embeds_baseline.npy", emb_base)
        print(f"  Salvo: {CACHE_DIR / 'embeds_baseline.npy'}  shape={emb_base.shape}")

    # ── extrai embeddings DANN ─────────────────────────────────
    if not CKPT_DANN.exists():
        print(f"WARNING: checkpoint DANN não encontrado: {CKPT_DANN}")
    else:
        print("Extraindo embeddings DANN...")
        backbone, _ = _load_backbone(CKPT_DANN, device)
        emb_dann = _extract(backbone, loader, device)
        np.save(CACHE_DIR / "embeds_dann.npy", emb_dann)
        print(f"  Salvo: {CACHE_DIR / 'embeds_dann.npy'}  shape={emb_dann.shape}")

    print("extract_embeddings.py concluído.")


if __name__ == "__main__":
    main()
