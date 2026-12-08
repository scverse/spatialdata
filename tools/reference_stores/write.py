"""Write one reference store with the spatialdata release installed in the current environment.

``generate.py`` runs this script inside the pinned environment of one writer release::

    <venv>/bin/python -I write.py <path/to/store.zarr>
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType


def _load_build() -> ModuleType:
    # ``python -I`` keeps the repository's ``src/`` from shadowing the installed release. Load the
    # reference module by file path: it is standalone, and the installed release doesn't have it.
    path = Path(__file__).resolve().parents[3] / "src/spatialdata/datasets/reference/object_data_model_1_0.py"
    spec = importlib.util.spec_from_file_location("reference_stores_build", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main(argv: list[str]) -> None:
    """Write the reference object to the store path given as the only argument."""
    if len(argv) != 1:
        raise SystemExit("usage: write.py <path/to/store.zarr>")
    _load_build().build_sdata().write(Path(argv[0]))


if __name__ == "__main__":
    main(sys.argv[1:])
