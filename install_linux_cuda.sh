#!/usr/bin/env bash
set -euo pipefail

python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel

# Perfil estable para GPU NVIDIA RTX 40xx/Ada con CUDA 12.9 en PyTorch 2.13. Las anteriores tienen avisos
# abiertos: 2.7 CVE-2026-24747 (torch.load), 2.10 CVE-2026-4538 (carga pt2) y hasta 2.12 CVE-2025-3000
# (torch.jit.script). El índice cu128 no publicaba torch posterior a 2.11.0 (octubre de 2026). Si tu driver no admite CUDA 12.9,
# elige en el selector oficial de PyTorch otro índice que publique torch 2.13.0 o posterior.
pip install torch==2.13.0 --index-url https://download.pytorch.org/whl/cu129
pip install -r requirements.txt
pip install -e .

python -m qlora_laptop.check_env
