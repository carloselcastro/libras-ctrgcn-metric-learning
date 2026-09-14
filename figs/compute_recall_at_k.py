#!/usr/bin/env python3
"""
figs/compute_recall_at_k.py
============================
Computa Recall@k em V-Librasil para baseline e DANN.

Query  = amostras do articulador de teste (fold1 = Articulador1)
Gallery= amostras de treino de v-librasil (Articulador2 + Articulador3)

Saída: figs/cache/recall_at_k.csv
    model,k,recall
    baseline,1,0.067
    ...
    dann,20,0.xx
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "figs/cache"
FOLD_DIR = ROOT / "splits/loo/fold1"

K_LIST = [1, 2, 3, 5, 10, 20]


def recall_at_k(query_emb: np.ndarray, query_labels: np.ndarray,
                gallery_emb: np.ndarray, gallery_labels: np.ndarray,
                k: int) -> float:
    # normaliza para cosseno
    qn = query_emb / (np.linalg.norm(query_emb, axis=1, keepdims=True) + 1e-8)
    gn = gallery_emb / (np.linalg.norm(gallery_emb, axis=1, keepdims=True) + 1e-8)
    sim = qn @ gn.T           # (Q, G)
    topk_idx = np.argpartition(-sim, min(k, sim.shape[1] - 1), axis=1)[:, :k]
    hits = 0
    for i, row_idx in enumerate(topk_idx):
        if query_labels[i] in gallery_labels[row_idx]:
            hits += 1
    return hits / len(query_labels)


def main():
    # ── carrega metadados ──────────────────────────────────────
    missing = [f for f in ["labels.npy", "signer_ids.npy", "datasets.npy"]
               if not (CACHE / f).exists()]
    if missing:
        print(f"ERROR: arquivos de cache faltando: {missing}")
        print("  Execute primeiro: python figs/extract_embeddings.py")
        sys.exit(1)

    labels = np.load(CACHE / "labels.npy")
    signer_ids = np.load(CACHE / "signer_ids.npy", allow_pickle=True)
    datasets = np.load(CACHE / "datasets.npy", allow_pickle=True)

    # Máscara: v-librasil test = signer Articulador1
    # gallery = v-librasil não-Articulador1
    is_v = datasets == "v-librasil"
    is_test_signer = np.array(["Articulador1" in s for s in signer_ids])
    mask_query = is_v & is_test_signer
    mask_gallery = is_v & ~is_test_signer

    print(f"Query: {mask_query.sum()} amostras | Gallery: {mask_gallery.sum()} amostras")

    rows = []
    for model_name, emb_file in [("baseline", "embeds_baseline.npy"),
                                   ("dann", "embeds_dann.npy")]:
        emb_path = CACHE / emb_file
        if not emb_path.exists():
            print(f"WARNING: {emb_path} não encontrado — pulando {model_name}")
            continue

        emb = np.load(emb_path)
        q_emb = emb[mask_query]
        g_emb = emb[mask_gallery]
        q_lbl = labels[mask_query]
        g_lbl = labels[mask_gallery]

        print(f"\n{model_name}:")
        for k in K_LIST:
            r = recall_at_k(q_emb, q_lbl, g_emb, g_lbl, k)
            print(f"  R@{k:2d} = {r * 100:.2f}%")
            rows.append({"model": model_name, "k": k, "recall": r})

    if rows:
        df = pd.DataFrame(rows)
        out = CACHE / "recall_at_k.csv"
        df.to_csv(out, index=False)
        print(f"\nSalvo: {out}")
    else:
        print("Nenhum resultado computado.")


if __name__ == "__main__":
    main()
