#!/usr/bin/env bash
set -euo pipefail

python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel

# Perfil estable para GPU NVIDIA RTX 40xx/Ada con CUDA 12.8 en PyTorch 2.10 (2.7 tiene CVE-2026-24747 al cargar checkpoints con torch.load).
# Si tu driver es antiguo, cambia cu128 por cu126 según el selector oficial de PyTorch.
pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
pip install -e .

python -m qlora_laptop.check_env
