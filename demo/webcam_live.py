#!/usr/bin/env python3
"""
demo/webcam_live.py — legenda ao vivo com janela deslizante
============================================================

Sem botão: o modelo prediz continuamente sobre os últimos 60 frames.
A legenda aparece na parte inferior do vídeo com o sinal + confiança.

Uso:
    python demo/webcam_live.py
    python demo/webcam_live.py --ckpt results/ctrgcn_minds_only/best.pt
    python demo/webcam_live.py --threshold 0.35

Controles:
    Q / ESC — sai
"""

from __future__ import annotations

import argparse
import collections
import queue
import sys
import threading
import urllib.request
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

from data.skeleton_dataset import (
    canonical_normalize,
    build_multistream,
    _resample_temporal,
)
from models.graph import get_adjacency, N_NODES, N_POSE
from models.ctr_gcn import CTRGCN
from models.heads import ArcFaceHead

# ============================================================
# Constantes
# ============================================================
MODELS_DIR = ROOT / "models"
HAND_MODEL = str(MODELS_DIR / "hand_landmarker.task")
POSE_MODEL = str(MODELS_DIR / "pose_landmarker_lite.task")
N_HAND = 21
T_FIX = 60

MODEL_URLS = {
    "hand_landmarker.task": (
        "https://storage.googleapis.com/mediapipe-models/"
        "hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"
    ),
    "pose_landmarker_lite.task": (
        "https://storage.googleapis.com/mediapipe-models/"
        "pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task"
    ),
}


def garantir_modelos():
    MODELS_DIR.mkdir(exist_ok=True)
    for filename, url in MODEL_URLS.items():
        dest = MODELS_DIR / filename
        if not dest.exists():
            print(f"  Baixando {filename} (~25 MB)...")
            urllib.request.urlretrieve(url, str(dest))
        print(f"  [OK] {filename}")


# ============================================================
# MediaPipe em IMAGE mode (sem dependência de timestamp — mais robusto em thread)
# ============================================================
def build_landmarkers():
    hand_opts = mp_vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=HAND_MODEL),
        running_mode=mp_vision.RunningMode.IMAGE,
        num_hands=2,
        min_hand_detection_confidence=0.4,
        min_hand_presence_confidence=0.4,
    )
    pose_opts = mp_vision.PoseLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=POSE_MODEL),
        running_mode=mp_vision.RunningMode.IMAGE,
        min_pose_detection_confidence=0.4,
        min_pose_presence_confidence=0.4,
    )
    return (mp_vision.HandLandmarker.create_from_options(hand_opts),
            mp_vision.PoseLandmarker.create_from_options(pose_opts))


def frame_to_row(frame_bgr, hand_lm, pose_lm):
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

    pose_res = pose_lm.detect(mp_img)
    hand_res = hand_lm.detect(mp_img)

    row = np.full(195, np.nan, dtype=np.float32)
    if pose_res.pose_landmarks:
        for i, lm in enumerate(pose_res.pose_landmarks[0][:N_POSE]):
            row[i * 3: i * 3 + 3] = [lm.x, lm.y, lm.z]
    if hand_res.hand_landmarks:
        for idx, hand in enumerate(hand_res.hand_landmarks):
            side = hand_res.handedness[idx][0].category_name
            offset = N_POSE * 3 if side == "Left" else N_POSE * 3 + N_HAND * 3
            for i, lm in enumerate(hand):
                row[offset + i * 3: offset + i * 3 + 3] = [lm.x, lm.y, lm.z]
    return row


# ============================================================
# Thread de extração de landmarks (não bloqueia o display)
# ============================================================
class LandmarkWorker:
    """Recebe frames, extrai landmarks, detecta atividade e alimenta o InferenceWorker."""

    # Threshold de velocidade de mão (coordenadas normalizadas por frame).
    # ~0.003 = movimento perceptível; abaixo disso considera parado.
    MOTION_THRESH = 0.003

    def __init__(self, hand_lm, pose_lm, infer_every, inference_worker):
        self.hand_lm = hand_lm
        self.pose_lm = pose_lm
        self.infer_every = infer_every
        self.inference_worker = inference_worker
        self._buffer: collections.deque = collections.deque(maxlen=T_FIX)
        self._q: queue.Queue = queue.Queue(maxsize=2)
        self._n = 0
        self._buf_len = 0
        self._active = False
        self._recent: collections.deque = collections.deque(maxlen=20)
        self._prev_hand: np.ndarray | None = None
        self._lock = threading.Lock()
        t = threading.Thread(target=self._loop, daemon=True)
        t.start()

    def submit(self, frame: np.ndarray):
        try:
            self._q.put_nowait(frame)
        except queue.Full:
            pass

    @property
    def buf_len(self) -> int:
        with self._lock:
            return self._buf_len

    @property
    def is_active(self) -> bool:
        with self._lock:
            return self._active

    def _loop(self):
        while True:
            frame = self._q.get()
            row = frame_to_row(frame, self.hand_lm, self.pose_lm)
            self._buffer.append(row)
            self._n += 1

            # Detecta presença de mão (algum landmark não-NaN nos 126 valores de mão)
            hand_vals = row[N_POSE * 3:]
            hand_present = not np.all(np.isnan(hand_vals))

            # Detecta movimento comparando com frame anterior
            moving = False
            if hand_present and self._prev_hand is not None:
                mask = ~(np.isnan(hand_vals) | np.isnan(self._prev_hand))
                if mask.sum() >= 6:
                    velocity = np.abs(hand_vals[mask] - self._prev_hand[mask]).mean()
                    moving = velocity > self.MOTION_THRESH

            if hand_present:
                self._prev_hand = hand_vals.copy()

            # "Ativo" se ≥ 25% dos últimos 20 frames tiveram mão + movimento
            self._recent.append(hand_present and moving)
            is_active = sum(self._recent) >= max(1, len(self._recent) // 4)

            with self._lock:
                self._buf_len = len(self._buffer)
                self._active = is_active

            # Só envia para inferência quando ativo
            if len(self._buffer) == T_FIX and self._n % self.infer_every == 0:
                if is_active:
                    self.inference_worker.submit(self._buffer)
                else:
                    self.inference_worker.clear()


# ============================================================
# Buffer → tensor
# ============================================================
def buffer_to_tensor(buffer, device):
    arr = np.stack(list(buffer))
    arr = np.nan_to_num(arr, nan=0.0)
    arr = arr.reshape(len(arr), N_NODES, 3)
    arr = canonical_normalize(arr)
    arr = _resample_temporal(arr, T_FIX)
    arr = build_multistream(arr)
    return torch.from_numpy(arr).unsqueeze(0).to(device)


# ============================================================
# Modelo
# ============================================================
def load_model(ckpt_path, device):
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    saved_args = ckpt["args"]
    label_map = ckpt["label_map"]
    idx_to_label = {v: k for k, v in label_map.items()}

    A = get_adjacency()
    backbone = CTRGCN(
        in_channels=12, adjacency=A,
        base_ch=saved_args.get("base_ch", 64),
    ).to(device)
    arc_head = ArcFaceHead(
        backbone.out_dim, len(label_map),
        s=saved_args.get("arc_scale", 30.0),
        m=saved_args.get("arc_margin", 0.2),
    ).to(device)
    backbone.load_state_dict(ckpt["backbone"])
    arc_head.load_state_dict(ckpt["arc_head"])
    backbone.eval(); arc_head.eval()
    return backbone, arc_head, idx_to_label


@torch.no_grad()
def infer(tensor, backbone, arc_head, idx_to_label):
    e = backbone(tensor)
    probs = F.softmax(arc_head(e), dim=-1)[0]
    top = probs.topk(1)
    label = idx_to_label[top.indices[0].item()]
    score = top.values[0].item()
    return label, score


# ============================================================
# Legenda
# ============================================================
def draw_subtitle(frame, label: str, score: float, threshold: float, is_active: bool):
    """Barra de legenda na parte inferior do frame."""
    h, w = frame.shape[:2]
    bar_h = max(80, h // 8)

    overlay = frame.copy()
    cv2.rectangle(overlay, (0, h - bar_h), (w, h), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)

    if not is_active:
        cv2.putText(frame, "aguardando sinal...",
                    (w // 2 - 130, h - bar_h // 2 + 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (70, 70, 70), 1)
        return

    if score < threshold:
        cv2.putText(frame, "detectando...", (w // 2 - 90, h - bar_h // 2 + 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (100, 180, 100), 2)
        return

    if score >= 0.70:
        conf_color = (80, 255, 120)
    elif score >= 0.45:
        conf_color = (0, 220, 255)
    else:
        conf_color = (60, 160, 255)

    pct_str = f"{score * 100:.0f}%"
    font = cv2.FONT_HERSHEY_DUPLEX
    (lw, lh), _ = cv2.getTextSize(label, font, 1.6, 2)
    (pw, _), _ = cv2.getTextSize(f"  {pct_str}", font, 0.9, 2)
    x0 = max((w - lw - pw - 10) // 2, 10)
    y0 = h - bar_h // 2 + lh // 2

    cv2.putText(frame, label, (x0, y0), font, 1.6, (255, 255, 255), 2)
    cv2.putText(frame, f"  {pct_str}", (x0 + lw, y0 - 6), font, 0.9, conf_color, 2)


# ============================================================
# Thread de inferência com suavização (votação majoritária)
# ============================================================
class InferenceWorker:
    def __init__(self, backbone, arc_head, idx_to_label, device):
        self.backbone = backbone
        self.arc_head = arc_head
        self.idx_to_label = idx_to_label
        self.device = device
        self._result = ("—", 0.0)
        self._history: collections.deque = collections.deque(maxlen=4)
        self._lock = threading.Lock()
        self._pending = None
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def submit(self, buffer):
        with self._lock:
            self._pending = list(buffer)

    def clear(self):
        with self._lock:
            self._result = ("—", 0.0)
            self._history.clear()

    @property
    def result(self):
        """Votação majoritária sobre as últimas 4 predições."""
        with self._lock:
            if not self._history:
                return self._result
            from collections import Counter
            labels = [r[0] for r in self._history]
            winner = Counter(labels).most_common(1)[0][0]
            avg_score = sum(r[1] for r in self._history if r[0] == winner) / labels.count(winner)
            return (winner, avg_score)

    def _loop(self):
        while True:
            buf = None
            with self._lock:
                if self._pending is not None:
                    buf = self._pending
                    self._pending = None
            if buf is not None:
                try:
                    tensor = buffer_to_tensor(buf, self.device)
                    label, score = infer(tensor, self.backbone, self.arc_head, self.idx_to_label)
                    with self._lock:
                        self._result = (label, score)
                        self._history.append((label, score))
                except Exception:
                    pass
            else:
                import time; time.sleep(0.005)


# ============================================================
# Main
# ============================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="results/ctrgcn_minds_only/best.pt")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--infer-every", type=int, default=8,
                    help="Rodar inferência a cada N frames (padrão 8 ≈ 4×/s)")
    ap.add_argument("--threshold", type=float, default=0.30,
                    help="Confiança mínima para exibir legenda (0–1)")
    args = ap.parse_args()

    print("=== Demo ao vivo — Libras CTR-GCN ===")
    garantir_modelos()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Dispositivo: {device}")

    print(f"Carregando: {args.ckpt}")
    backbone, arc_head, idx_to_label = load_model(args.ckpt, device)
    print(f"Classes: {', '.join(sorted(idx_to_label.values()))}\n")

    print("Iniciando MediaPipe (IMAGE mode, thread separada)...")
    hand_lm, pose_lm = build_landmarkers()

    infer_worker = InferenceWorker(backbone, arc_head, idx_to_label, device)
    lm_worker = LandmarkWorker(hand_lm, pose_lm, args.infer_every, infer_worker)

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        print(f"Erro: câmera {args.camera} não disponível.")
        sys.exit(1)

    w_cam = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h_cam = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    print(f"Câmera: {w_cam}x{h_cam} @ {fps:.0f}fps")

    # Descarta frames iniciais pretos
    for _ in range(10):
        cap.read()

    print("Rodando. [Q/ESC] para sair.\n")

    cv2.namedWindow("Demo Libras — ao vivo", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Demo Libras — ao vivo", 800, 600)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Loop principal: só exibe e envia frame para a thread de landmarks
        label, score = infer_worker.result
        is_active = lm_worker.is_active
        display = frame.copy()
        draw_subtitle(display, label, score, args.threshold, is_active)
        cv2.putText(display, f"buf:{lm_worker.buf_len}/{T_FIX}", (10, 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (100, 100, 100), 1)
        cv2.imshow("Demo Libras — ao vivo", display)
        if cv2.waitKey(1) & 0xFF in (ord('q'), 27):
            break

        lm_worker.submit(frame.copy())

    cap.release()
    hand_lm.close()
    pose_lm.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
