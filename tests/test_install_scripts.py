"""Los scripts de instalación piden un torch que su índice publica para su sistema.

Los tests no pueden consultar download.pytorch.org, así que lo que publica cada índice
va en una tabla comprobada a mano en https://download.pytorch.org/whl/<índice>/torch/.
Al cambiar la versión o el índice de un script hay que volver a mirarlo y actualizarla.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

# torch 2.13.0, ruedas de x86_64 para Python 3.11 (19-nov-2026). cu129 solo publica ruedas
# de Windows hasta torch 2.9: con él, `pip install torch==2.13.0` no encuentra nada allí.
PUBLISHED = {
    "2.13.0": {
        "cu126": {"linux", "windows"},
        "cu129": {"linux"},
        "cu130": {"linux", "windows"},
    },
}

TORCH_INSTALL = re.compile(
    r"^pip install torch==(?P<version>\S+) --index-url https://download\.pytorch\.org/whl/(?P<index>\w+)\s*$",
    re.MULTILINE,
)


@pytest.mark.parametrize(
    ("script", "system"),
    [("install_linux_cuda.sh", "linux"), ("install_windows_cuda.ps1", "windows")],
)
def test_install_script_uses_an_index_that_publishes_its_torch_for_its_system(script: str, system: str) -> None:
    match = TORCH_INSTALL.search((ROOT / script).read_text(encoding="utf-8"))
    assert match, f"{script} ya no instala torch con una versión fija desde un índice de PyTorch"
    version, index = match["version"], match["index"]
    published = PUBLISHED.get(version, {}).get(index)
    assert published is not None, f"torch {version} en {index}: comprueba qué publica el índice y añádelo a PUBLISHED"
    assert system in published, f"el índice {index} no publica torch {version} para {system}"
