#!/usr/bin/env python3
"""
demo/webcam_demo.py — demonstrativo ao vivo com webcam
=======================================================

Pipeline: webcam → MediaPipe landmarks → CTR-GCN → predição como legenda.

Uso:
    python demo/webcam_demo.py
    python demo/webcam_demo.py --ckpt results/ctrgcn_minds_only/best.pt
    python demo/webcam_demo.py --camera 1

Controles:
    SPACE  — inicia / encerra gravação de um sinal
    Q/ESC  — sai
"""

from __future__ import annotations

import argparse
import sys
import urllib.request
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

# raiz do projeto no path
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

# ============================================================
# Download dos modelos MediaPipe se ausentes
# ============================================================
def garantir_modelos():
    MODELS_DIR.mkdir(exist_ok=True)
    for filename, url in MODEL_URLS.items():
        dest = MODELS_DIR / filename
        if dest.exists():
            print(f"  [OK] {filename}")
        else:
            print(f"  Baixando {filename} (~25 MB)...")
            urllib.request.urlretrieve(url, str(dest))
            print(f"  [OK] {filename}")


# ============================================================
# MediaPipe: construção dos landmarkers em IMAGE mode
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


# ============================================================
# Extração de landmarks por frame
# ============================================================
def frame_to_row(frame_bgr, hand_lm, pose_lm):
    """
    Frame BGR → (195,) array de landmarks (pose upper-body + mãos, sem rosto).
    Retorna também os resultados brutos para desenho.
    """
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

    pose_res = pose_lm.detect(mp_img)
    hand_res = hand_lm.detect(mp_img)

    row = np.full(195, np.nan, dtype=np.float32)

    # Pose: 23 landmarks upper-body
    if pose_res.pose_landmarks:
        for i, lm in enumerate(pose_res.pose_landmarks[0][:N_POSE]):
            row[i * 3: i * 3 + 3] = [lm.x, lm.y, lm.z]

    # Mãos: left → offset 69, right → offset 132
    if hand_res.hand_landmarks:
        for idx, hand in enumerate(hand_res.hand_landmarks):
            side = hand_res.handedness[idx][0].category_name  # "Left" ou "Right"
            offset = N_POSE * 3 if side == "Left" else N_POSE * 3 + N_HAND * 3
            for i, lm in enumerate(hand):
                row[offset + i * 3: offset + i * 3 + 3] = [lm.x, lm.y, lm.z]

    return row, pose_res, hand_res


# ============================================================
# Buffer de frames → tensor para o modelo
# ============================================================
def buffer_to_tensor(buffer, device):
    """Lista de (195,) arrays → (1, 12, T_fix, 65) tensor."""
    arr = np.stack(buffer)                     # (T, 195)
    arr = np.nan_to_num(arr, nan=0.0)
    arr = arr.reshape(len(arr), N_NODES, 3)    # (T, 65, 3)
    arr = canonical_normalize(arr)
    arr = _resample_temporal(arr, T_FIX)       # (T_fix, 65, 3)
    arr = build_multistream(arr)               # (12, T_fix, 65)
    return torch.from_numpy(arr).unsqueeze(0).to(device)


# ============================================================
# Carregamento do modelo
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
    backbone.eval()
    arc_head.eval()
    return backbone, arc_head, idx_to_label


# ============================================================
# Inferência
# ============================================================
@torch.no_grad()
def predict(tensor, backbone, arc_head, idx_to_label, top_k=3):
    e = backbone(tensor)
    logits = arc_head(e)
    probs = F.softmax(logits, dim=-1)
    top = probs[0].topk(min(top_k, len(idx_to_label)))
    return [(idx_to_label[i.item()], s.item())
            for i, s in zip(top.indices, top.values)]


# ============================================================
# Desenho do esqueleto
# ============================================================
_POSE_CONNECTIONS = [
    (11, 13), (13, 15), (12, 14), (14, 16),   # braços
    (11, 12),                                    # ombros
    (0, 11), (0, 12),                            # nariz → ombros
]

def draw_skeleton(frame, pose_res, hand_res):
    h, w = frame.shape[:2]

    if pose_res.pose_landmarks:
        lms = pose_res.pose_landmarks[0]
        pts = [(int(lm.x * w), int(lm.y * h)) for lm in lms[:N_POSE]]
        for a, b in _POSE_CONNECTIONS:
            if a < len(pts) and b < len(pts):
                cv2.line(frame, pts[a], pts[b], (0, 200, 80), 2)
        for pt in pts:
            cv2.circle(frame, pt, 4, (0, 255, 120), -1)

    if hand_res.hand_landmarks:
        for hand in hand_res.hand_landmarks:
            pts = [(int(lm.x * w), int(lm.y * h)) for lm in hand]
            for i in range(1, len(pts)):
                cv2.line(frame, pts[0], pts[i], (200, 120, 0), 1)
            for pt in pts:
                cv2.circle(frame, pt, 3, (0, 150, 255), -1)


# ============================================================
# Interface (overlay sobre o frame)
# ============================================================
def draw_ui(frame, state, buffer, last_pred, min_frames):
    h, w = frame.shape[:2]

    # Barra inferior semi-transparente
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, h - 130), (w, h), (10, 10, 10), -1)
    cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)

    # Barra de progresso da gravação
    progress = min(len(buffer) / T_FIX, 1.0) if state == "recording" else 0.0
    bar_full_w = w - 30
    cv2.rectangle(frame, (15, h - 135), (w - 15, h - 125), (60, 60, 60), -1)
    if progress > 0:
        color = (0, 220, 255) if progress < 1.0 else (0, 255, 80)
        cv2.rectangle(frame, (15, h - 135),
                      (15 + int(progress * bar_full_w), h - 125), color, -1)

    # Linha de status
    if state == "idle":
        msg = "[SPACE] Gravar sinal   [Q] Sair"
        cv2.putText(frame, msg, (15, h - 100),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (190, 190, 190), 1)
    elif state == "recording":
        dot_color = (0, 0, 255) if (len(buffer) // 5) % 2 == 0 else (80, 80, 255)
        cv2.circle(frame, (20, h - 98), 8, dot_color, -1)
        ok = len(buffer) >= min_frames
        fc = (0, 255, 100) if ok else (0, 200, 255)
        cv2.putText(frame, f"GRAVANDO  {len(buffer)} frames  [SPACE] para parar",
                    (36, h - 92), cv2.FONT_HERSHEY_SIMPLEX, 0.65, fc, 2)
    elif state == "processing":
        cv2.putText(frame, "Processando...", (15, h - 92),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 220, 0), 2)

    # Resultado principal
    if last_pred:
        label, score = last_pred[0]
        cv2.putText(frame, label, (15, h - 55),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 255, 160), 3)
        cv2.putText(frame, f"{score * 100:.0f}%", (15 + len(label) * 22, h - 55),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (180, 255, 200), 2)

        # Top 2 e 3
        for rank, (lbl, sc) in enumerate(last_pred[1:3], 2):
            xo = (rank - 2) * (w // 2)
            cv2.putText(frame, f"#{rank} {lbl}  {sc*100:.0f}%",
                        (15 + xo, h - 18),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (160, 160, 160), 1)


# ============================================================
# Main
# ============================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="results/ctrgcn_minds_only/best.pt")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--min-frames", type=int, default=15,
                    help="Mínimo de frames gravados para aceitar como sinal")
    args = ap.parse_args()

    print("=== Demo Libras CTR-GCN ===")
    print("Verificando modelos MediaPipe...")
    garantir_modelos()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Dispositivo: {device}")

    print(f"Carregando checkpoint: {args.ckpt}")
    backbone, arc_head, idx_to_label = load_model(args.ckpt, device)
    classes = sorted(idx_to_label.values())
    print(f"Classes ({len(classes)}): {', '.join(classes)}\n")

    print("Iniciando MediaPipe (IMAGE mode)...")
    hand_lm, pose_lm = build_landmarkers()

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        print(f"Erro: câmera {args.camera} não encontrada.")
        hand_lm.close(); pose_lm.close()
        sys.exit(1)

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    state = "idle"
    buffer: list[np.ndarray] = []
    last_pred = None

    print("Pronto!  [SPACE] para gravar  [Q/ESC] para sair\n")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        row, pose_res, hand_res = frame_to_row(frame, hand_lm, pose_lm)

        if state == "recording":
            buffer.append(row)

        draw_skeleton(frame, pose_res, hand_res)
        draw_ui(frame, state, buffer, last_pred, args.min_frames)

        cv2.imshow("Demo Libras — CTR-GCN", frame)

        key = cv2.waitKey(1) & 0xFF

        if key in (ord('q'), 27):  # Q ou ESC
            break

        elif key == ord(' '):
            if state == "idle":
                buffer = []
                state = "recording"
                print("▶ Gravando...")

            elif state == "recording":
                if len(buffer) < args.min_frames:
                    print(f"  Descartado: apenas {len(buffer)} frames (mínimo {args.min_frames}).")
                    state = "idle"
                else:
                    state = "processing"
                    draw_ui(frame, state, buffer, last_pred, args.min_frames)
                    cv2.imshow("Demo Libras — CTR-GCN", frame)
                    cv2.waitKey(1)

                    tensor = buffer_to_tensor(buffer, device)
                    last_pred = predict(tensor, backbone, arc_head, idx_to_label)

                    print(f"■ Predição ({len(buffer)} frames):")
                    for rank, (lbl, sc) in enumerate(last_pred, 1):
                        print(f"  #{rank}  {lbl:<25} {sc*100:.1f}%")
                    print()

                    buffer = []
                    state = "idle"

    cap.release()
    hand_lm.close()
    pose_lm.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
