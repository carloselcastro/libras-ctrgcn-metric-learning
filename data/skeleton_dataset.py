"""
skeleton_dataset.py
===================

Dataset para CTR-GCN com:
  - Carregamento de .npy (T, 1629) ou (T, 195) — converte para (T, 65, 3)
  - Normalização canônica: centra no midpoint dos ombros (pose 11/12),
    escala pela largura do ombro
  - Resampling temporal para T_fix
  - Construção das 4 streams (joint, bone, motion, bone-motion) -> 12 canais
  - Augmentation online opcional, com possibilidade de gerar 2 views da
    mesma amostra (necessário para SupCon)

Saída por __getitem__ (modo treino, two_views=True):
    (x1, x2, y, dataset_id)   onde x1,x2: (12, T_fix, 65)

Modo eval: (x, y, dataset_id, video_name)
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from models.graph import (
    N_NODES, N_POSE, HL_OFFSET, HR_OFFSET,
    POSE_LEFT_WRIST, POSE_RIGHT_WRIST, HAND_WRIST_LOCAL,
    bone_pairs,
)
from .augment import SkeletonAugment


# ============================================================
# Layout das features brutas (D=1629 ou D=195)
# ============================================================
D_POSE = 23 * 3
D_FACE = 478 * 3
D_HAND = 21 * 3
D_TOTAL = D_POSE + D_FACE + 2 * D_HAND
D_SEM_ROSTO = D_POSE + 2 * D_HAND  # 195


def _to_sem_rosto(t: np.ndarray) -> np.ndarray:
    if t.shape[1] == D_SEM_ROSTO:
        return t
    if t.shape[1] != D_TOTAL:
        raise ValueError(f"D inesperado: {t.shape[1]}")
    pose = t[:, :D_POSE]
    hl = t[:, D_POSE + D_FACE:D_POSE + D_FACE + D_HAND]
    hr = t[:, D_POSE + D_FACE + D_HAND:]
    return np.concatenate([pose, hl, hr], axis=1)


def _resample_temporal(x: np.ndarray, T_fix: int) -> np.ndarray:
    """x: (T, V, 3) -> (T_fix, V, 3) por interpolação linear."""
    T, V, C = x.shape
    if T == T_fix:
        return x.astype(np.float32)
    idx_old = np.linspace(0, T - 1, T)
    idx_new = np.linspace(0, T - 1, T_fix)
    out = np.empty((T_fix, V, C), dtype=np.float32)
    for v in range(V):
        for c in range(C):
            out[:, v, c] = np.interp(idx_new, idx_old, x[:, v, c])
    return out


# ============================================================
# Normalização canônica
# ============================================================
def canonical_normalize(x: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """
    x: (T, V=65, 3) com 23 pose, 21 hand_l, 21 hand_r (nessa ordem).
    Para cada frame:
      - centra na média de pose 11 (left_shoulder) e 12 (right_shoulder)
      - escala pela distância entre os ombros (em xy)
      - costura punho da pose ↔ punho da mão (alinha o sistema das mãos
        que no MediaPipe vem em coordenadas próprias)
    """
    x = x.copy()
    T = x.shape[0]
    LS, RS = 11, 12

    # midpoint do ombro (T, 3) e largura (T,)
    mid = 0.5 * (x[:, LS, :] + x[:, RS, :])  # (T, 3)
    width = np.linalg.norm(x[:, RS, :2] - x[:, LS, :2], axis=1)  # (T,)
    width = np.where(width < eps, 1.0, width)  # protege divisão

    # alinha mãos pelo ponto de contato (punho)
    # punho esquerdo da pose: pose 15. punho da mão_l: HL_OFFSET + 0.
    # Computa offset que zera o punho da mão e então adiciona a posição do
    # punho da pose.
    pose_lw = x[:, POSE_LEFT_WRIST:POSE_LEFT_WRIST + 1, :]   # (T, 1, 3)
    pose_rw = x[:, POSE_RIGHT_WRIST:POSE_RIGHT_WRIST + 1, :]  # (T, 1, 3)
    hand_l_origin = x[:, HL_OFFSET + HAND_WRIST_LOCAL:HL_OFFSET + HAND_WRIST_LOCAL + 1, :]
    hand_r_origin = x[:, HR_OFFSET + HAND_WRIST_LOCAL:HR_OFFSET + HAND_WRIST_LOCAL + 1, :]

    # para cada mão, desloca todos os 21 nós: mão_v <- (mão_v - mão_origem) + punho_pose
    x[:, HL_OFFSET:HL_OFFSET + 21, :] = (
        x[:, HL_OFFSET:HL_OFFSET + 21, :] - hand_l_origin + pose_lw
    )
    x[:, HR_OFFSET:HR_OFFSET + 21, :] = (
        x[:, HR_OFFSET:HR_OFFSET + 21, :] - hand_r_origin + pose_rw
    )

    # centra e escala
    x = x - mid[:, None, :]
    x = x / width[:, None, None]

    return x.astype(np.float32)


# ============================================================
# Construção dos 4 streams -> 12 canais
# ============================================================
_PARENTS = bone_pairs()  # (V,)


def build_multistream(x: np.ndarray) -> np.ndarray:
    """
    x: (T, V, 3)  ->  (12, T, V)

    Ordem dos canais:
      0:3   joint        (x, y, z)
      3:6   bone         (x - x_pai)
      6:9   motion       (x_t - x_{t-1})
      9:12  bone_motion  (bone_t - bone_{t-1})
    """
    T, V, C = x.shape
    parents = _PARENTS

    # bone
    bone = x - x[:, parents, :]
    # motion (zero no primeiro frame)
    motion = np.zeros_like(x)
    motion[1:] = x[1:] - x[:-1]
    # bone_motion
    bone_motion = np.zeros_like(bone)
    bone_motion[1:] = bone[1:] - bone[:-1]

    out = np.concatenate([x, bone, motion, bone_motion], axis=-1)  # (T, V, 12)
    return out.transpose(2, 0, 1).astype(np.float32)  # (12, T, V)


# ============================================================
# Dataset principal
# ============================================================
class SkeletonDataset(Dataset):
    def __init__(
        self,
        df: pd.DataFrame,
        label_to_idx: dict,
        landmarks_dir: str | Path,
        T_fix: int = 60,
        augment: SkeletonAugment | None = None,
        two_views: bool = False,
    ):
        self.df = df.reset_index(drop=True)
        self.label_to_idx = label_to_idx
        self.landmarks_dir = Path(landmarks_dir)
        self.T_fix = T_fix
        self.augment = augment
        self.two_views = two_views

    def __len__(self):
        return len(self.df)

    def _resolve_path(self, row) -> Path:
        pr = row.get("path_resolvido")
        if isinstance(pr, str) and pr and Path(pr).exists():
            return Path(pr)
        return self.landmarks_dir / str(row["npy_path"])

    def _load_skeleton(self, row) -> np.ndarray:
        """Lê (T, V=65, 3) já normalizado canonicamente."""
        path = self._resolve_path(row)
        x = np.load(path)
        x = _to_sem_rosto(x)
        x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
        # (T, 195) -> (T, 65, 3)
        T = x.shape[0]
        x = x.reshape(T, N_NODES, 3)
        x = canonical_normalize(x)
        return x

    def _process(self, x: np.ndarray) -> torch.Tensor:
        """Aplica aug (se houver), reamostra, monta multistream. (12, T_fix, V)."""
        if self.augment is not None:
            x = self.augment(x)
        x = _resample_temporal(x, self.T_fix)
        x = build_multistream(x)  # (12, T, V)
        return torch.from_numpy(x)

    def __getitem__(self, i):
        row = self.df.iloc[i]
        x = self._load_skeleton(row)
        y = self.label_to_idx[row["class"]]
        ds_id = 0 if row["dataset"] == "minds-libras" else 1

        if self.two_views and self.augment is not None:
            x1 = self._process(x)
            x2 = self._process(x)
            return x1, x2, y, ds_id, row.get("video_name", "")
        else:
            x1 = self._process(x)
            return x1, y, ds_id, row.get("video_name", "")


def make_label_map(df_train: pd.DataFrame) -> dict:
    classes = sorted(df_train["class"].unique())
    return {c: i for i, c in enumerate(classes)}


# ============================================================
# Sanity standalone
# ============================================================
if __name__ == "__main__":
    df = pd.read_csv("splits/loo/fold1/train.csv")
    l2i = make_label_map(df)
    aug = SkeletonAugment(seed=0)
    ds = SkeletonDataset(df.head(20), l2i, "./landmarks", T_fix=60,
                         augment=aug, two_views=True)
    x1, x2, y, did, vn = ds[0]
    print(f"x1: {tuple(x1.shape)}  x2: {tuple(x2.shape)}  y={y}  ds={did}  video={vn}")
    print(f"x1 mean={x1.mean():.4f}  std={x1.std():.4f}")
