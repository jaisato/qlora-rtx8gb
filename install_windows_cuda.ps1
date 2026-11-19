$ErrorActionPreference = "Stop"

python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip setuptools wheel

# Perfil estable para GPU NVIDIA RTX 40xx/Ada con CUDA 12.6 en PyTorch 2.13. Las anteriores tienen avisos
# abiertos: 2.7 CVE-2026-24747 (torch.load), 2.10 CVE-2026-4538 (carga pt2) y hasta 2.12 CVE-2025-3000
# (torch.jit.script). El índice cu128 no publicaba torch posterior a 2.11.0 (octubre de 2026), y el cu129 que usa
# install_linux_cuda.sh solo publica ruedas de Windows hasta torch 2.9: para Windows, torch 2.13.0 está en cu126 y
# en cu130. Si prefieres CUDA 13 y tu driver la admite, cambia cu126 por cu130; para otra versión de torch,
# mira en el selector oficial de PyTorch qué índice la publica para Windows.
pip install torch==2.13.0 --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
pip install -e .

python -m qlora_laptop.check_env
