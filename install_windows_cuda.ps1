$ErrorActionPreference = "Stop"

# $ErrorActionPreference no detiene el script cuando falla un programa externo (python, pip): en
# Windows PowerShell 5.1 solo queda su código de salida en $LASTEXITCODE. Sin comprobarlo, un
# `pip install torch` fallido seguía con requirements.txt, que arrastra el torch de PyPI, sin CUDA.
# Los mensajes van sin tildes: Windows PowerShell 5.1 lee como ANSI un .ps1 UTF-8 sin BOM.
function Assert-NativeSuccess([string]$Step) {
    if ($LASTEXITCODE -ne 0) {
        throw "No se pudo $Step (exit code $LASTEXITCODE)"
    }
}

python -m venv .venv
Assert-NativeSuccess "crear el entorno virtual .venv"
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip setuptools wheel
Assert-NativeSuccess "actualizar pip, setuptools y wheel"

# Perfil estable para GPU NVIDIA RTX 40xx/Ada con CUDA 12.6 en PyTorch 2.13. Las anteriores tienen avisos
# abiertos: 2.7 CVE-2026-24747 (torch.load), 2.10 CVE-2026-4538 (carga pt2) y hasta 2.12 CVE-2025-3000
# (torch.jit.script). El índice cu128 no publicaba torch posterior a 2.11.0 (octubre de 2026), y el cu129 que usa
# install_linux_cuda.sh solo publica ruedas de Windows hasta torch 2.9: para Windows, torch 2.13.0 está en cu126 y
# en cu130. Si prefieres CUDA 13 y tu driver la admite, cambia cu126 por cu130; para otra versión de torch,
# mira en el selector oficial de PyTorch qué índice la publica para Windows.
pip install torch==2.13.0 --index-url https://download.pytorch.org/whl/cu126
Assert-NativeSuccess "instalar torch 2.13.0 con CUDA desde download.pytorch.org"
pip install -r requirements.txt
Assert-NativeSuccess "instalar requirements.txt"
pip install -e .
Assert-NativeSuccess "instalar el paquete qlora_laptop"

python -m qlora_laptop.check_env
Assert-NativeSuccess "comprobar el entorno"
