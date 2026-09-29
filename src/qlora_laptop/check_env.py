from __future__ import annotations

import importlib.metadata as md
import platform
import sys


def pkg_version(name: str) -> str:
    try:
        return md.version(name)
    except md.PackageNotFoundError:
        return "NO INSTALADO"


def main() -> None:
    print("=== Entorno Python ===")
    print(f"Python: {sys.version.split()[0]}")
    print(f"Sistema: {platform.platform()}")
    for pkg in ["torch", "transformers", "accelerate", "peft", "bitsandbytes", "datasets"]:
        print(f"{pkg}: {pkg_version(pkg)}")

    print("\n=== CUDA / GPU ===")
    try:
        import torch

        print(f"CUDA disponible: {torch.cuda.is_available()}")
        print(f"CUDA runtime PyTorch: {torch.version.cuda}")
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            print(f"GPU 0: {props.name}")
            print(f"VRAM total: {props.total_memory / 1024**3:.2f} GB")
            print(f"BF16 soportado: {torch.cuda.is_bf16_supported()}")
            x = torch.ones((1,), device="cuda")
            print(f"Prueba tensor CUDA: OK ({x.item():.0f})")
    except Exception as exc:  # noqa: BLE001  # pragma: no cover  (diagnóstico: cualquier fallo se informa)
        print(f"Error comprobando torch/CUDA: {exc}")

    print("\n=== bitsandbytes ===")
    try:
        import bitsandbytes as bnb

        print(f"bitsandbytes import: OK ({getattr(bnb, '__version__', 'versión desconocida')})")
    except Exception as exc:  # noqa: BLE001  # pragma: no cover  (diagnóstico: cualquier fallo se informa)
        print(f"bitsandbytes import: ERROR: {exc}")


if __name__ == "__main__":
    main()
