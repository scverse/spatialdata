"""Write one reference store with the spatialdata release installed in the current environment.

``generate.py`` runs this script inside the pinned environment of one writer release::

    <venv>/bin/python -I write.py <path/to/object_data_model_X_Y.py> <path/to/store.zarr>

The first argument is the object code: the file that builds the reference object to write.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType


def _load(path: Path) -> ModuleType:
    # ``python -I`` keeps the repository's ``src/`` from shadowing the installed release, and the
    # installed release doesn't have the object code. Load it by file path: it is standalone.
    spec = importlib.util.spec_from_file_location(f"reference_{path.stem}", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main(argv: list[str]) -> None:
    """Write the reference object built by the given object code to the given store path."""
    if len(argv) != 2:
        raise SystemExit("usage: write.py <path/to/object_data_model_X_Y.py> <path/to/store.zarr>")
    object_code, store = (Path(arg).resolve() for arg in argv)
    _load(object_code).build_sdata().write(store)


if __name__ == "__main__":
    main(sys.argv[1:])
