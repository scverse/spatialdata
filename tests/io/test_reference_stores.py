"""Read the committed reference stores of each storage format version.

The stores in ``tests/data/reference_stores`` were written by released spatialdata versions (see
the README there), so these tests check that the current reader still reads them, independently of
the current writer.
"""

from __future__ import annotations

import importlib.util
import sys
import zipfile
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from spatialdata import SpatialData, read_zarr
from spatialdata.datasets import reference_object
from spatialdata.testing import assert_spatial_data_objects_are_identical

REPOSITORY = Path(__file__).resolve().parents[2]
GENERATOR = REPOSITORY / "tools" / "reference_stores" / "generate.py"
ELEMENT_TYPES = ("images", "labels", "points", "shapes", "tables")


def _load(path: Path) -> ModuleType:
    # ``tools`` is not a package: load the generator by file path.
    spec = importlib.util.spec_from_file_location(f"reference_stores_{path.stem}", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses in generate.py look up their module
    spec.loader.exec_module(module)
    return module


_generate = _load(GENERATOR)


@dataclass(frozen=True)
class AcceptedDifference:
    """A legitimate difference between a reference store, read with the current code, and its reference object."""

    reason: str
    # keyword arguments for ``assert_spatial_data_objects_are_identical``
    kwargs: dict[str, Any] = field(default_factory=dict)
    # applied in place to both objects before they are compared
    normalize: Callable[[SpatialData], None] | None = None


def _table_names_as_object(sdata: SpatialData) -> None:
    for table in sdata.tables.values():
        table.obs_names = table.obs_names.astype(object)
        table.var_names = table.var_names.astype(object)


# Store name -> accepted difference. Every entry needs a reason; keep this empty unless a store
# legitimately differs.
ACCEPTED_DIFFERENCES: dict[str, AcceptedDifference] = {
    "storage-format-0.4_spatialdata-0.9.0": AcceptedDifference(
        reason=(
            "Written with pandas 3, which stores the table's obs and var names as nullable strings marked "
            "with NaN as missing value. anndata before 0.13 (e.g. 0.12.7 in the min environment) reads them "
            "as StringDtype with pd.NA, while pandas 2 builds them as object: the names are equal, only the "
            "dtype differs. Remove once the minimum anndata is 0.13."
        ),
        normalize=_table_names_as_object,
    ),
}


_WRITERS = {writer.name: writer for writer in _generate.WRITERS}


@pytest.fixture(params=_generate.WRITERS, ids=lambda writer: writer.name)
def reference_store(request: pytest.FixtureRequest, tmp_path: Path) -> tuple[str, Path]:
    """Extract one reference store into a temporary directory; return its name and path."""
    writer = request.param
    if not writer.archive.is_file():
        pytest.fail(
            f"missing reference store {writer.archive}; generate it with {GENERATOR.relative_to(REPOSITORY)} --missing-only"
        )
    store = tmp_path / f"{writer.name}.zarr"
    with zipfile.ZipFile(writer.archive) as archive:
        archive.extractall(store)
    return writer.name, store


def test_read_reference_store(reference_store: tuple[str, Path]) -> None:
    name, store = reference_store
    sdata = read_zarr(store)

    assert sdata.path is not None
    assert Path(sdata.path).resolve() == store.resolve()
    expected = reference_object(_WRITERS[name].storage_format.data_model)
    accepted = ACCEPTED_DIFFERENCES.get(name, AcceptedDifference(reason=""))
    if accepted.normalize is not None:
        accepted.normalize(expected)
        accepted.normalize(sdata)
    assert_spatial_data_objects_are_identical(expected, sdata, **accepted.kwargs)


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


def test_reference_object_unknown_data_model() -> None:
    with pytest.raises(ValueError, match="no reference object for data model '0.9'"):
        reference_object("0.9")
