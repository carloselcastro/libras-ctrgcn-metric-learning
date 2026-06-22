#!/usr/bin/env bash
# setup_env.sh — cria o ambiente conda e instala tudo (Linux / macOS / Git Bash).
# Uso (no Anaconda Prompt ou terminal com conda no PATH):
#     bash setup_env.sh
set -e
ENV=libras

echo "==> Criando ambiente conda '$ENV' (Python 3.11)…"
conda create -y -n "$ENV" python=3.11

echo "==> Instalando PyTorch com CUDA 12.1 (GPUs NVIDIA, ex.: RTX 30xx/40xx)…"
# Se você NÃO tem GPU NVIDIA, troque a linha abaixo por:
#   conda run -n "$ENV" pip install torch
conda run -n "$ENV" pip install torch --index-url https://download.pytorch.org/whl/cu121

echo "==> Instalando demais dependências…"
conda run -n "$ENV" pip install -r requirements.txt

echo "==> Verificando GPU…"
conda run -n "$ENV" python -c "import torch; print('CUDA disponível:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"

echo
echo "PRONTO. Ative o ambiente com:  conda activate $ENV"
echo "Depois rode, por exemplo:      python run_experiments.py --setup arcface_supcon --fold fold1"
