"""Read the committed reference stores of each storage format version, and check their files.

The stores in ``tests/data/reference_stores`` were written by released spatialdata versions (see
the README there), so these tests check that the current reader still reads them, independently of
the current writer. The other tests check that the folder matches its manifest, ``manifest.json``, and
that each reference object's exported description matches its object code.
"""

from __future__ import annotations

import ast
import importlib.util
import json
import re
import shutil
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
    try:
        assert_spatial_data_objects_are_identical(expected, sdata, **accepted.kwargs)
    except AssertionError as error:
        raise AssertionError(
            f"{name} differs from its reference object. If the object code was changed (only before a store "
            f"is published), regenerate the stores: python {GENERATOR.relative_to(REPOSITORY).as_posix()}"
        ) from error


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


_REFRESH = f"python {GENERATOR.relative_to(REPOSITORY).as_posix()} --export-md-only"


def test_manifest_is_up_to_date() -> None:
    committed = json.loads((_generate.STORES / _generate.MANIFEST).read_text(encoding="utf-8"))
    current = _generate.build_manifest()
    changed = sorted(
        path
        for path in committed["files"].keys() | current["files"].keys()
        if committed["files"].get(path) != current["files"].get(path)
    )
    assert not changed, (
        f"files differ from manifest.json: {changed}. Published zips and requirements.txt files must not change; "
        f"after editing README.md, LICENSE or a description, run `{_REFRESH}`."
    )
    assert committed == current, f"manifest.json is out of date; run `{_REFRESH}`."
    assert (_generate.STORES / _generate.MANIFEST).read_text(encoding="utf-8") == _generate.dump_manifest(committed)


def _is_local_leftover(relative: Path) -> bool:
    """Files git ignores here and nothing publishes: caches and hidden files (e.g. ``.DS_Store``)."""
    return any(part == "__pycache__" or part.startswith(".") for part in relative.parts)


def test_manifest_lists_every_file() -> None:
    listed = set(json.loads((_generate.STORES / _generate.MANIFEST).read_text(encoding="utf-8"))["files"])
    on_disk = {
        relative.as_posix()
        for path in _generate.STORES.rglob("*")
        if path.is_file()
        and (relative := path.relative_to(_generate.STORES)).as_posix() != _generate.MANIFEST
        and not _is_local_leftover(relative)
    }
    assert on_disk == listed, f"not in manifest.json: {sorted(on_disk - listed)}; missing: {sorted(listed - on_disk)}"


@pytest.mark.parametrize(
    "object_code", sorted(_generate.OBJECT_CODE_DIR.glob("object_data_model_*.py")), ids=lambda path: path.stem
)
def test_description_is_exported(object_code: Path) -> None:
    exported = _generate.description_path(object_code)
    assert exported.is_file(), f"missing {exported.name}; run `{_REFRESH}`."
    assert exported.read_text(encoding="utf-8") == _generate.export_description(object_code), (
        f"{exported.name} differs from the Markdown blocks of {object_code.name}; run `{_REFRESH}`."
    )


def test_description_table_matches_ellipses() -> None:
    """The phantom's table in the description of data model 1.0 holds the values the code uses."""
    object_code = _generate.OBJECT_CODE_DIR / "object_data_model_1_0.py"
    # ELLIPSES is a plain literal: read it without importing the object code.
    (ellipses,) = (
        ast.literal_eval(node.value)
        for node in ast.parse(object_code.read_text(encoding="utf-8")).body
        if isinstance(node, ast.Assign) and [getattr(target, "id", None) for target in node.targets] == ["ELLIPSES"]
    )
    rows = [
        [cell.strip() for cell in line.strip("|").split("|")]
        for line in _generate.description_path(object_code).read_text(encoding="utf-8").splitlines()
        if re.match(r"^\| [a-j] \|", line)
    ]
    table = [
        (cells[0], *map(float, cells[1:7]), tuple(int(cell) for cell in cells[7:10]))
        for cells in rows
        if len(cells) == 11
    ]
    assert table == list(ellipses)


@pytest.mark.parametrize("writer", _generate.WRITERS, ids=lambda writer: writer.name)
def test_lock_pins_object_code_requirements(writer: Any) -> None:
    """Each writer's committed lock pins the packages its object code imports (PEP 723 block)."""
    assert not _generate.missing_object_code_requirements(writer)


@pytest.mark.parametrize("writer", _generate.WRITERS, ids=lambda writer: writer.name)
def test_lock_applies_overrides(writer: Any) -> None:
    """Each writer's committed lock pins the package versions its ``overrides`` require."""
    assert not _generate.unapplied_overrides(writer)


def test_every_data_model_has_a_reference_object() -> None:
    from spatialdata.datasets.reference import DATA_MODELS

    object_codes = {path.stem for path in _generate.OBJECT_CODE_DIR.glob("object_data_model_*.py")}
    assert set(DATA_MODELS.values()) == object_codes
    for storage_format in _generate.STORAGE_FORMATS.values():
        assert storage_format.object_code.is_file(), storage_format


@pytest.mark.reference_regeneration
@pytest.mark.parametrize("writer", _generate.WRITERS, ids=lambda writer: writer.name)
def test_store_regenerates_identically(writer: Any) -> None:
    """Regenerate the store from its committed lock: the zip must be byte for byte the committed one.

    Shows that the committed store was written by the committed environment, on this platform too.
    The "Reference stores reproducible" workflow runs this per store on Linux, macOS and Windows.
    """
    if shutil.which("uv") is None:
        pytest.skip("needs uv")
    problems = _generate.verify(writer)
    assert not problems, "\n".join(problems)
