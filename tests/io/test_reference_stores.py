"""Read the committed reference stores of each storage format version.

The stores in ``tests/data/reference_stores`` were written by released spatialdata versions (see
the README there), so these tests check that the current reader still reads them, independently of
the current writer.
"""

from __future__ import annotations

import importlib.util
import sys
import zipfile
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from spatialdata import read_zarr
from spatialdata.testing import assert_spatial_data_objects_are_identical

REFERENCE_STORES = Path(__file__).resolve().parents[1] / "data" / "reference_stores"
ELEMENT_TYPES = ("images", "labels", "points", "shapes", "tables")


def _load(name: str) -> ModuleType:
    # ``tests/data`` is not a package, and ``write.py`` loads ``build.py`` by file path in each
    # writer's environment. Load the modules the same way here.
    path = REFERENCE_STORES / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"reference_stores_{name}", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses in generate.py look up their module
    spec.loader.exec_module(module)
    return module


_generate = _load("generate")
_build = _load("build")

# Accepted differences between a reference store, read with the current code, and the object from
# ``build.py``: store name -> (reason, keyword arguments for
# ``assert_spatial_data_objects_are_identical``). Every entry needs a reason; keep this empty
# unless a store legitimately differs.
ACCEPTED_DIFFERENCES: dict[str, tuple[str, dict[str, Any]]] = {}


@pytest.fixture(params=_generate.WRITERS, ids=lambda writer: writer.name)
def reference_store(request: pytest.FixtureRequest, tmp_path: Path) -> tuple[str, Path]:
    """Extract one reference store into a temporary directory; return its name and path."""
    writer = request.param
    if not writer.archive.is_file():
        pytest.fail(f"missing reference store {writer.archive}; generate it with {REFERENCE_STORES / 'generate.py'}")
    store = tmp_path / f"{writer.name}.zarr"
    with zipfile.ZipFile(writer.archive) as archive:
        archive.extractall(store)
    return writer.name, store


def test_read_reference_store(reference_store: tuple[str, Path]) -> None:
    name, store = reference_store
    sdata = read_zarr(store)

    assert sdata.path is not None
    assert Path(sdata.path).resolve() == store.resolve()
    _, kwargs = ACCEPTED_DIFFERENCES.get(name, ("", {}))
    assert_spatial_data_objects_are_identical(_build.build_sdata(), sdata, **kwargs)


@pytest.mark.parametrize("selection", [("images",), ("labels", "points"), ("shapes", "tables")])
def test_read_reference_store_selection(reference_store: tuple[str, Path], selection: tuple[str, ...]) -> None:
    _, store = reference_store
    sdata = read_zarr(store, selection=selection)

    for element_type in ELEMENT_TYPES:
        n_elements = len(getattr(sdata, element_type))
        if element_type in selection:
            assert n_elements > 0, f"{element_type} selected but not read"
        else:
            assert n_elements == 0, f"{element_type} read but not selected"
