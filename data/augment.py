"""
augment.py
==========

Augmentation online no espaço de landmarks normalizados (T, V, 3).

Diferenças vs `augment_landmarks.py` (off-line):
  - Online: gera amostra diferente a cada iteração de época. Diversidade
    efetiva do conjunto de treino é muito maior.
  - Joint dropout: zera coordenadas de joints aleatórios. Simula falhas
    do MediaPipe (oclusão, frames com baixa confiança) — típicas no
    v-librasil. Sem isso, o modelo vira sensível a NaN→0 estrutural.
  - Mixup intra-classe / Cutmix temporal: aplicados no nível de batch,
    não na amostra individual (ver SkeletonCollator).

Cada amostra: input (T, V, 3), saída mesma forma. Operações encadeadas
com probabilidade independente.
"""

from __future__ import annotations

import numpy as np


class SkeletonAugment:
    def __init__(
        self,
        # espaciais
        p_jitter: float = 0.9, jitter_std: float = 0.01,
        p_scale: float = 0.5, scale_range: tuple = (0.85, 1.15),
        p_rotate: float = 0.5, rot_deg: float = 12.0,
        p_translate: float = 0.4, trans_std: float = 0.03,
        # temporais
        p_time_warp: float = 0.5, warp_range: tuple = (0.85, 1.15),
        p_frame_drop: float = 0.4, drop_frac: float = 0.10,
        p_temporal_crop: float = 0.5, crop_min: float = 0.7,
        # estruturais
        p_joint_dropout: float = 0.5, joint_drop_frac: float = 0.10,
        p_mirror: float = 0.0,
        seed: int | None = None,
    ):
        # guarda tudo
        self.p_jitter, self.jitter_std = p_jitter, jitter_std
        self.p_scale, self.scale_range = p_scale, scale_range
        self.p_rotate, self.rot_deg = p_rotate, rot_deg
        self.p_translate, self.trans_std = p_translate, trans_std
        self.p_time_warp, self.warp_range = p_time_warp, warp_range
        self.p_frame_drop, self.drop_frac = p_frame_drop, drop_frac
        self.p_temporal_crop, self.crop_min = p_temporal_crop, crop_min
        self.p_joint_dropout, self.joint_drop_frac = p_joint_dropout, joint_drop_frac
        self.p_mirror = p_mirror
        self.rng = np.random.default_rng(seed)

    def _maybe(self, p: float) -> bool:
        return p > 0 and self.rng.random() < p

    def __call__(self, x: np.ndarray) -> np.ndarray:
        """x: (T, V, 3). Retorna mesma forma."""
        x = np.asarray(x, dtype=np.float32).copy()

        # --- temporais (alteram T mas re-amostragem é externa) ---
        if self._maybe(self.p_time_warp):
            x = self._time_warp(x)
        if self._maybe(self.p_frame_drop):
            x = self._frame_drop(x)
        if self._maybe(self.p_temporal_crop):
            x = self._temporal_crop(x)

        # --- espaciais ---
        if self._maybe(self.p_mirror):
            x = self._mirror(x)
        if self._maybe(self.p_rotate):
            x = self._rotate(x)
        if self._maybe(self.p_scale):
            s = float(self.rng.uniform(*self.scale_range))
            x = x * s
        if self._maybe(self.p_translate):
            t = self.rng.normal(0.0, self.trans_std, size=(1, 1, 3)).astype(np.float32)
            x = x + t
        if self._maybe(self.p_jitter):
            x = x + self.rng.normal(0, self.jitter_std, x.shape).astype(np.float32)

        # --- estrutural: joint dropout (depois para que outras augms vejam o joint) ---
        if self._maybe(self.p_joint_dropout):
            x = self._joint_dropout(x)

        return x

    # -------- ops temporais --------
    def _time_warp(self, x):
        T, V, C = x.shape
        factor = float(self.rng.uniform(*self.warp_range))
        T_new = max(2, int(round(T * factor)))
        idx_old = np.linspace(0, T - 1, T)
        idx_new = np.linspace(0, T - 1, T_new)
        out = np.empty((T_new, V, C), dtype=np.float32)
        for v in range(V):
            for c in range(C):
                out[:, v, c] = np.interp(idx_new, idx_old, x[:, v, c])
        return out

    def _frame_drop(self, x):
        T = x.shape[0]
        n_drop = int(T * self.drop_frac)
        if n_drop == 0 or T - n_drop < 2:
            return x
        keep = np.sort(self.rng.choice(T, T - n_drop, replace=False))
        return x[keep]

    def _temporal_crop(self, x):
        T = x.shape[0]
        frac = float(self.rng.uniform(self.crop_min, 1.0))
        new_T = max(2, int(T * frac))
        start = int(self.rng.integers(0, T - new_T + 1))
        return x[start:start + new_T]

    # -------- ops espaciais --------
    def _rotate(self, x):
        """Rotação 3D pequena: composição de 3 rotações Euler (roll baixo, yaw e pitch maiores)."""
        T, V, C = x.shape
        # ângulos pequenos, em radianos
        rx = float(self.rng.uniform(-self.rot_deg, self.rot_deg)) * np.pi / 180
        ry = float(self.rng.uniform(-self.rot_deg, self.rot_deg)) * np.pi / 180
        rz = float(self.rng.uniform(-self.rot_deg / 2, self.rot_deg / 2)) * np.pi / 180

        Rx = np.array([[1, 0, 0], [0, np.cos(rx), -np.sin(rx)], [0, np.sin(rx), np.cos(rx)]], dtype=np.float32)
        Ry = np.array([[np.cos(ry), 0, np.sin(ry)], [0, 1, 0], [-np.sin(ry), 0, np.cos(ry)]], dtype=np.float32)
        Rz = np.array([[np.cos(rz), -np.sin(rz), 0], [np.sin(rz), np.cos(rz), 0], [0, 0, 1]], dtype=np.float32)
        R = Rz @ Ry @ Rx
        flat = x.reshape(-1, 3)
        return (flat @ R.T).reshape(T, V, C).astype(np.float32)

    def _mirror(self, x):
        """Espelha em x. NÃO troca lado das mãos (assumindo classes não invariantes)."""
        x = x.copy()
        x[..., 0] = -x[..., 0]
        return x

    def _joint_dropout(self, x):
        T, V, C = x.shape
        n_drop = int(V * self.joint_drop_frac)
        if n_drop == 0:
            return x
        idx = self.rng.choice(V, n_drop, replace=False)
        x = x.copy()
        x[:, idx, :] = 0.0
        return x


# ============================================================
# Mixup intra-classe (aplicado no batch)
# ============================================================
def mixup_within_class(x: np.ndarray, y: np.ndarray, alpha: float = 0.4,
                       rng: np.random.Generator | None = None) -> np.ndarray:
    """
    Mistura amostras da MESMA classe dentro do batch. Conserva o label.

    x: (B, ..., features)
    y: (B,)
    Retorna x_mixed (mesma shape).
    """
    rng = rng or np.random.default_rng()
    B = x.shape[0]
    out = x.copy()
    by_class: dict[int, list[int]] = {}
    for i, c in enumerate(y.tolist()):
        by_class.setdefault(c, []).append(i)
    for cls, idxs in by_class.items():
        if len(idxs) < 2:
            continue
        for i in idxs:
            partner = int(rng.choice([j for j in idxs if j != i]))
            lam = float(rng.beta(alpha, alpha))
            out[i] = lam * x[i] + (1.0 - lam) * x[partner]
    return out
