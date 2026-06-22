#!/usr/bin/env python3
"""
train/train_dann_ablation.py
============================
Wrapper sobre train_dann.py com controle do modo de augmentation.
Usa o mesmo monkeypatch que train_ablation.py usa sobre train_supcon.py.

Modos:
    full      — todas as augmentações (idêntico a train_dann.py direto)
    spatial   — só espacial (jitter, scale, rotate, translate)
    temporal  — só temporal (time_warp, frame_drop, temporal_crop)
    none      — sem augmentação nenhuma

Uso:
    python train/train_dann_ablation.py \
        --aug-mode none \
        --fold-dir splits/loo/fold1 \
        --tag exp_dann_no_aug_fold1_s42 \
        --epochs 40 --batch-size 16 --lr 1e-3 \
        --lambda-arc 0.3 --lambda-supcon 1.0 --lambda-dann 0.1 \
        --arc-margin 0.2 --best-by combined --seed 42
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# ── Parse --aug-mode antes de qualquer outro import ─────────
pre = argparse.ArgumentParser(add_help=False)
pre.add_argument("--aug-mode", default="full",
                 choices=["full", "spatial", "temporal", "none"])
pre_args, remaining = pre.parse_known_args()

# ── Monkeypatch SkeletonAugment antes de train_dann importá-la ──
import data.augment as _am

_Orig = _am.SkeletonAugment
_MODE = pre_args.aug_mode


class _AugPatched(_Orig):
    def __init__(self, **kwargs):
        if _MODE == "spatial":
            kwargs.update(p_time_warp=0.0, p_frame_drop=0.0, p_temporal_crop=0.0)
        elif _MODE == "temporal":
            kwargs.update(p_jitter=0.0, p_scale=0.0, p_rotate=0.0, p_translate=0.0)
        elif _MODE == "none":
            kwargs.update(
                p_jitter=0.0, p_scale=0.0, p_rotate=0.0, p_translate=0.0,
                p_time_warp=0.0, p_frame_drop=0.0, p_temporal_crop=0.0,
                p_joint_dropout=0.0,
            )
        # "full" → não altera nada
        super().__init__(**kwargs)


_am.SkeletonAugment = _AugPatched

print(f"[train_dann_ablation] aug-mode = {_MODE}")

# ── Delega para train_dann com os args restantes ─────────────
sys.argv = [sys.argv[0]] + remaining
from train.train_dann import main  # noqa: E402
main()
