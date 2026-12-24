#!/usr/bin/env bash
# One-command Cloud GPU bootstrapper for RunPod / Vast.ai / Lambda (RTX 4090 / A100 / H100)
set -euo pipefail

ZONE="${1:-twin_center_massira}"
echo "=== Casa3D Cloud GPU Bootstrap (Zone: $ZONE) ==="

if ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "ERREUR: Aucun GPU NVIDIA detecte. Lancez ce script sur une instance RTX 4090 / L40S / A100 / H100."
  exit 1
fi
nvidia-smi --query-gpu=name,memory.total --format=csv

pip install -U pip yt-dlp opencv-python-headless pillow numpy scipy requests plyfile \
  transformers diffusers accelerate huggingface_hub 3dgsconverter splatreg

if [ ! -d "/opt/gsplat" ]; then
  git clone --depth 1 https://github.com/nerfstudio-project/gsplat.git /opt/gsplat
  pip install --no-build-isolation -e /opt/gsplat
  pip install -r /opt/gsplat/examples/requirements.txt
fi

if [ ! -d "/opt/Difix3D" ]; then
  git clone --depth 1 https://github.com/nv-tlabs/Difix3D.git /opt/Difix3D
fi

pip install -e .
export GSPLAT_TRAINER=/opt/gsplat/examples/simple_trainer.py
export DIFIX_REPO=/opt/Difix3D

echo ">>> Estimation des ressources GPU pour $ZONE :"
casa3d estimate --zone "$ZONE" --gpu rtx4090

echo ">>> Lancement complet en mode LIVE (Etapes 0 -> 6) :"
echo "    casa3d run --zone $ZONE --live"
