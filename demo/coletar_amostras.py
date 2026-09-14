#!/usr/bin/env python3
"""
demo/coletar_amostras.py
========================
Guia o usuário a gravar N amostras de cada sinal via webcam.
Extrai landmarks com MediaPipe (mesmo pipeline do treino) e salva como .npy.

Uso:
    # Percorre todas as classes do checkpoint em ordem alfabética
    python demo/coletar_amostras.py --ckpt results/ctrgcn_joint_random/best.pt

    # Só as classes que você quer testar
    python demo/coletar_amostras.py --ckpt results/ctrgcn_joint_random/best.pt \
        --classes Abacaxi Abelha Amor

    # 3 amostras por sinal, 4 segundos cada, saída em outro diretório
    python demo/coletar_amostras.py --ckpt ... --shots 3 --frames 120 \
        --out landmarks/eu

Controles durante gravação:
    SPACE / ENTER — iniciar contagem regressiva / confirmar amostra
    R             — regravar última amostra
    N             — pular para próxima classe
    Q / ESC       — sair e salvar progresso
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
import urllib.request
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

MODELS_DIR = ROOT / "models"
HAND_MODEL = str(MODELS_DIR / "hand_landmarker.task")
POSE_MODEL = str(MODELS_DIR / "pose_landmarker_lite.task")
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

N_POSE = 23
N_HAND = 21
D_TOTAL = (N_POSE + 2 * N_HAND) * 3  # 195


# ──────────────────────────────────────────────────────────────
# MediaPipe
# ──────────────────────────────────────────────────────────────
def _garantir_modelos():
    MODELS_DIR.mkdir(exist_ok=True)
    for name, url in MODEL_URLS.items():
        dest = MODELS_DIR / name
        if not dest.exists():
            print(f"  Baixando {name}...")
            urllib.request.urlretrieve(url, str(dest))


def _build_landmarkers():
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision as mp_vision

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
    from mediapipe.tasks.python import vision as mp_vision
    return (mp_vision.HandLandmarker.create_from_options(hand_opts),
            mp_vision.PoseLandmarker.create_from_options(pose_opts))


def _extrair_row(frame_bgr, hand_lm, pose_lm) -> np.ndarray:
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

    pose_res = pose_lm.detect(mp_img)
    hand_res = hand_lm.detect(mp_img)

    row = np.full(D_TOTAL, np.nan, dtype=np.float32)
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


def _desenhar_landmarks(frame, hand_res, pose_res):
    h, w = frame.shape[:2]
    if pose_res.pose_landmarks:
        for lm in pose_res.pose_landmarks[0][:N_POSE]:
            cx, cy = int(lm.x * w), int(lm.y * h)
            cv2.circle(frame, (cx, cy), 3, (0, 200, 0), -1)
    if hand_res.hand_landmarks:
        for hand in hand_res.hand_landmarks:
            for lm in hand:
                cx, cy = int(lm.x * w), int(lm.y * h)
                cv2.circle(frame, (cx, cy), 4, (0, 120, 255), -1)


# ──────────────────────────────────────────────────────────────
# UI helpers
# ──────────────────────────────────────────────────────────────
FONT = cv2.FONT_HERSHEY_DUPLEX
FONT_SM = cv2.FONT_HERSHEY_SIMPLEX


def _texto_centralizado(frame, texto, y, escala=1.2, cor=(255, 255, 255), espessura=2):
    (tw, _), _ = cv2.getTextSize(texto, FONT, escala, espessura)
    x = max((frame.shape[1] - tw) // 2, 10)
    cv2.putText(frame, texto, (x, y), FONT, escala, (0, 0, 0), espessura + 2)
    cv2.putText(frame, texto, (x, y), FONT, escala, cor, espessura)


def _barra_progresso(frame, pct):
    h, w = frame.shape[:2]
    bar_y = h - 12
    cv2.rectangle(frame, (0, bar_y), (w, h), (30, 30, 30), -1)
    cv2.rectangle(frame, (0, bar_y), (int(w * pct), h), (0, 200, 100), -1)


def _overlay_status(frame, classe, shot, total_shots, msg, cor=(255, 255, 255)):
    h, w = frame.shape[:2]
    cv2.rectangle(frame, (0, 0), (w, 50), (0, 0, 0), -1)
    cv2.putText(frame, f"Sinal: {classe}  [{shot}/{total_shots}]",
                (10, 30), FONT_SM, 0.7, (180, 230, 255), 1)
    cv2.putText(frame, msg, (w - 350, 30), FONT_SM, 0.6, cor, 1)


# ──────────────────────────────────────────────────────────────
# Coleta de uma amostra
# ──────────────────────────────────────────────────────────────
def _gravar_amostra(cap, hand_lm, pose_lm, classe, shot, total_shots,
                    n_frames, win) -> np.ndarray | None:
    """
    Retorna array (T, 195) ou None se o usuário cancelou.
    Fases: espera SPACE → contagem 3,2,1 → grava → confirma.
    """
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision as mp_vision

    # ── fase 1: aguarda SPACE ────────────────────────────────
    while True:
        ok, frame = cap.read()
        if not ok:
            continue
        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        pr = pose_lm.detect(mp_img)
        hr = hand_lm.detect(mp_img)
        _desenhar_landmarks(frame, hr, pr)
        _overlay_status(frame, classe, shot, total_shots,
                        "[SPACE] iniciar  [N] pular  [Q] sair")
        _texto_centralizado(frame, f"Prepare-se para: {classe}",
                            frame.shape[0] // 2, escala=1.0, cor=(255, 220, 80))
        cv2.imshow(win, frame)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord(' '), 13):   # SPACE ou ENTER
            break
        if key == ord('n'):
            return "skip"
        if key in (ord('q'), 27):
            return "quit"

    # ── fase 2: contagem regressiva ──────────────────────────
    for cnt in (3, 2, 1):
        t0 = time.time()
        while time.time() - t0 < 1.0:
            ok, frame = cap.read()
            if not ok:
                continue
            frame = cv2.flip(frame, 1)
            _overlay_status(frame, classe, shot, total_shots, "Preparando...",
                            cor=(0, 200, 255))
            _texto_centralizado(frame, str(cnt), frame.shape[0] // 2,
                                escala=3.0, cor=(0, 200, 255))
            cv2.imshow(win, frame)
            cv2.waitKey(1)

    # ── fase 3: gravação ─────────────────────────────────────
    rows = []
    for i in range(n_frames):
        ok, frame = cap.read()
        if not ok:
            rows.append(np.full(D_TOTAL, np.nan, dtype=np.float32))
            continue
        frame = cv2.flip(frame, 1)
        row = _extrair_row(frame, hand_lm, pose_lm)
        rows.append(row)

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        pr = pose_lm.detect(mp_img)
        hr = hand_lm.detect(mp_img)
        _desenhar_landmarks(frame, hr, pr)
        _overlay_status(frame, classe, shot, total_shots, "● GRAVANDO",
                        cor=(0, 60, 255))
        _barra_progresso(frame, (i + 1) / n_frames)
        cv2.imshow(win, frame)
        cv2.waitKey(1)

    amostra = np.stack(rows)  # (T, 195)

    # ── fase 4: confirma ─────────────────────────────────────
    frames_detectados = np.sum(~np.isnan(amostra[:, 0]))
    taxa = frames_detectados / n_frames
    cor_taxa = (0, 220, 100) if taxa > 0.7 else (0, 100, 255)

    while True:
        ok, frame = cap.read()
        if not ok:
            continue
        frame = cv2.flip(frame, 1)
        _overlay_status(frame, classe, shot, total_shots,
                        f"[SPACE] confirmar  [R] regravar  [N] pular",
                        cor=(255, 255, 255))
        _texto_centralizado(frame, "Amostra gravada!", frame.shape[0] // 2 - 30,
                            escala=1.0, cor=(0, 220, 100))
        _texto_centralizado(frame, f"Deteccao: {taxa * 100:.0f}%",
                            frame.shape[0] // 2 + 20, escala=0.8, cor=cor_taxa)
        cv2.imshow(win, frame)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord(' '), 13):
            return amostra
        if key == ord('r'):
            return None   # sinal para regravar
        if key == ord('n'):
            return "skip"
        if key in (ord('q'), 27):
            return "quit"


# ──────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--ckpt", default="results/ctrgcn_joint_random/best.pt")
    ap.add_argument("--classes", nargs="*",
                    help="Subconjunto de classes a gravar (padrão: todas)")
    ap.add_argument("--shots", type=int, default=5,
                    help="Amostras por sinal")
    ap.add_argument("--frames", type=int, default=90,
                    help="Frames por amostra (~3s a 30fps)")
    ap.add_argument("--out", default="landmarks/usuario",
                    help="Diretório de saída para .npy e manifest.csv")
    ap.add_argument("--camera", type=int, default=0)
    args = ap.parse_args()

    ckpt_path = ROOT / args.ckpt
    if not ckpt_path.exists():
        sys.exit(f"Checkpoint não encontrado: {ckpt_path}")

    print("Carregando lista de classes do checkpoint...")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    label_map: dict = ckpt["label_map"]   # {class_name: idx}
    todas_classes = sorted(label_map.keys())

    if args.classes:
        invalidas = [c for c in args.classes if c not in label_map]
        if invalidas:
            sys.exit(f"Classes não encontradas no modelo: {invalidas}")
        classes = args.classes
    else:
        classes = todas_classes

    print(f"Classes a gravar: {len(classes)}  |  {args.shots} amostras cada  |  {args.frames} frames/amostra")

    out_dir = ROOT / args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    npy_dir = out_dir / "npy"
    npy_dir.mkdir(exist_ok=True)
    manifest_path = out_dir / "manifest.csv"

    # carrega amostras já gravadas (permite retomar sessão interrompida)
    amostras_existentes: set[tuple] = set()
    if manifest_path.exists():
        with open(manifest_path) as f:
            for row in csv.DictReader(f):
                amostras_existentes.add((row["class"], row["video_name"]))
        print(f"Retomando sessão: {len(amostras_existentes)} amostras já gravadas.")

    _garantir_modelos()
    hand_lm, pose_lm = _build_landmarkers()

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        sys.exit(f"Câmera {args.camera} indisponível.")
    for _ in range(5):
        cap.read()

    win = "Coleta de Amostras — Libras"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win, 800, 600)

    manifest_file = open(manifest_path, "a", newline="")
    writer = csv.DictWriter(manifest_file,
                            fieldnames=["video_name", "class", "dataset",
                                        "npy_path", "path_resolvido"])
    if not amostras_existentes:
        writer.writeheader()

    novas = 0
    encerrado = False

    for classe in classes:
        shots_gravados = sum(1 for (c, _) in amostras_existentes if c == classe)
        shot = shots_gravados + 1

        while shot <= args.shots:
            resultado = _gravar_amostra(
                cap, hand_lm, pose_lm, classe, shot, args.shots,
                args.frames, win,
            )
            if resultado == "quit":
                encerrado = True
                break
            if resultado == "skip":
                break
            if resultado is None:
                continue  # regravar

            # salva .npy
            nome_video = f"usuario_{classe}_{shot:02d}"
            npy_path = npy_dir / f"{nome_video}.npy"
            np.save(str(npy_path), resultado)

            writer.writerow({
                "video_name": nome_video,
                "class": classe,
                "dataset": "usuario",
                "npy_path": str(npy_path.relative_to(ROOT)),
                "path_resolvido": str(npy_path),
            })
            manifest_file.flush()
            novas += 1
            shot += 1

        if encerrado:
            break

    manifest_file.close()
    cap.release()
    hand_lm.close()
    pose_lm.close()
    cv2.destroyAllWindows()

    total = len(amostras_existentes) + novas
    print(f"\nPronto. {novas} novas amostras gravadas. Total: {total}")
    print(f"Manifest: {manifest_path}")
    print(f"\nPróximo passo:\n  python demo/finetune_usuario.py --ckpt {args.ckpt} "
          f"--user-csv {args.out}/manifest.csv")


if __name__ == "__main__":
    main()
