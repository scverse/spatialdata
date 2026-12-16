"""Generate the reference stores: one per storage format version and writer release.

Each storage format version is written by the first and the last spatialdata release that wrote it
by default (for the current format, the latest stable release when the stores were generated).
The reader on ``main`` can then be tested against bytes it did not write. Storage format versions
are defined in the specification:
https://spatialdata-spec.scverse.org/storage-format-versions.html#storage-versions

The stores are committed in ``tests/data/reference_stores/``; this script writes them there.

Usage, from the repository root (needs ``uv`` and access to PyPI, except ``--export-md-only``)::

    python tools/reference_stores/generate.py --missing-only        # only stores not committed yet
    python tools/reference_stores/generate.py --storage-format 0.4  # one storage format
    python tools/reference_stores/generate.py --relock              # also re-resolve requirements.txt
    python tools/reference_stores/generate.py --export-md-only      # only the descriptions and manifest.json
    python tools/reference_stores/generate.py --verify --store storage-format-0.4_spatialdata-0.6.0
                                                                    # regenerate, compare, write nothing

For each writer, in ``storage-format-<version>_spatialdata-<release>/``, the script

1. resolves the writer's environment into ``requirements.txt`` with ``uv pip compile --universal``,
   using only packages uploaded up to a few days after the release (``--exclude-newer``). An
   existing ``requirements.txt`` is reused unless ``--relock`` is passed: the committed locks are
   the environments that wrote the committed stores. The lock must pin every package the
   writer's object code declares in its PEP 723 block, or the script stops. A writer's
   ``overrides`` replace a package's version in its environment (``uv pip compile --override``),
   dated by that version's upload instead (``--exclude-newer-package``);
2. installs exactly that environment into a temporary virtual environment with the writer's Python
   version (``Writer.python``), and runs ``write.py`` in it to write the reference object of the
   storage format's data model (``src/spatialdata/datasets/reference/``);
3. checks the container, element, Zarr and NGFF versions recorded in the store against the
   specification (``STORAGE_FORMATS`` below), and stops if they differ;
4. zips the store reproducibly to ``storage-format-<version>_spatialdata-<release>.zarr.zip``.

Every run also exports the description of each reference object, from the ``# %% [markdown]``
blocks of its object code, to ``object_description_data_model_<MAJOR>_<MINOR>.md``, and then rewrites
the manifest, ``manifest.json``: every published file with its sha256, and what each store holds.

*Object code*: the file that builds a data model's reference object and describes it,
``src/spatialdata/datasets/reference/object_data_model_<MAJOR>_<MINOR>.py`` (one per data model
version). Each storage format's stores hold the reference object of the data model it encodes.

This script uses only the standard library, so it runs with any Python >= 3.12.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import re
import shutil
import subprocess
import sys
import tempfile
import tomllib
import zipfile
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Any

logger = logging.getLogger("reference_stores")

HERE = Path(__file__).resolve().parent
REPOSITORY = HERE.parents[1]
STORES = REPOSITORY / "tests" / "data" / "reference_stores"
OBJECT_CODE_DIR = REPOSITORY / "src" / "spatialdata" / "datasets" / "reference"  # the object code files
SPEC_URL = "https://spatialdata-spec.scverse.org/storage-format-versions.html#storage-versions"
PUBLIC_URL = "https://exampledata.scverse.org/spatialdata/reference_stores/"  # mirror of STORES
SOURCE_URL = "https://github.com/scverse/spatialdata/blob/main/"  # where descriptions link to the object code
MANIFEST = "manifest.json"  # every published file with its sha256, and what each store holds
EXCLUDE_NEWER_DAYS = 3  # resolve dependencies as of this many days after the release's upload
ZIP_DATE_TIME = (1980, 1, 1, 0, 0, 0)  # earliest date zip supports; keeps archives reproducible
ELEMENT_TYPES = ("images", "labels", "points", "shapes", "tables")


@dataclass(frozen=True)
class StorageFormat:
    """The data model a storage format encodes, and the versions its stores record (``None``: not recorded).

    This is the only copy of the specification's compatibility matrix in this repository: update
    it when the specification changes.
    """

    version: str
    data_model: str  # data model version MAJOR.MINOR it encodes; picks the reference object
    zarr_format: int
    container: str  # stores that don't record it are read as container 0.1
    raster: str | None
    ngff: str
    shapes: str
    points: str
    tables: str

    @property
    def object_code(self) -> Path:
        """The object code of this storage format's data model: the file that builds its reference object."""
        return OBJECT_CODE_DIR / f"object_data_model_{self.data_model.replace('.', '_')}.py"


STORAGE_FORMATS = {
    sf.version: sf
    for sf in (
        StorageFormat("0.1", data_model="1.0", zarr_format=2, container="0.1", raster=None, ngff="0.4", shapes="0.1",
                      points="0.1", tables="0.1"),
        StorageFormat("0.2", data_model="1.0", zarr_format=2, container="0.1", raster="0.1", ngff="0.4", shapes="0.2",
                      points="0.1", tables="0.1"),
        StorageFormat("0.3", data_model="1.0", zarr_format=2, container="0.1", raster="0.2",
                      ngff="0.4-dev-spatialdata", shapes="0.2", points="0.1", tables="0.1"),
        StorageFormat("0.4", data_model="1.0", zarr_format=3, container="0.2", raster="0.3",
                      ngff="0.5-dev-spatialdata", shapes="0.3", points="0.2", tables="0.2"),
    )
}  # fmt: skip


@dataclass(frozen=True)
class Override:
    """A package version that replaces the resolved one in a writer's environment, and why."""

    package: str
    version: str
    released: date  # upload date of this version on PyPI
    reason: str

    @property
    def requirement(self) -> str:
        """The line for ``uv pip compile --override``."""
        return f"{self.package}=={self.version}"

    @property
    def exclude_newer(self) -> str:
        """The value for ``--exclude-newer-package``: the package dated like a release."""
        return f"{self.package}={(self.released + timedelta(days=EXCLUDE_NEWER_DAYS)).isoformat()}"


# Before 17.0.0, Arrow wrote the key-value metadata in Parquet's ``ARROW:schema`` in an order that
# depended on the C++ compiler's evaluation order of arguments, so a points parquet written on macOS
# (clang) differed from one written on Linux (GCC): https://github.com/apache/arrow/issues/40361.
# The data and the decoded metadata are the same. spatialdata never bounded pyarrow, so these
# releases did run with pyarrow 17 once it was out.
PYARROW_17 = Override(
    "pyarrow", "17.0.0", date(2024, 7, 16), "platform-independent Parquet metadata (apache/arrow#40361)"
)


@dataclass(frozen=True)
class Writer:
    """A spatialdata release that wrote a storage format by default."""

    storage_format: StorageFormat
    spatialdata: str
    released: date  # upload date of the release on PyPI
    # Python 3.12 if the release's CI tested it, else the newest minor version it tested; at the last
    # patch release published on or before ``released``. Old dependencies can break on later patch
    # releases (e.g. dask <= 2024.2.1 on Python 3.12.3 and later).
    python: str
    records_container: bool = True  # spatialdata records the container version from 0.3.0
    overrides: tuple[Override, ...] = ()  # package versions replacing the resolved ones (see ``Override``)

    @property
    def name(self) -> str:
        """The store's name, also of its folder and zip: ``storage-format-<version>_spatialdata-<release>``."""
        return f"storage-format-{self.storage_format.version}_spatialdata-{self.spatialdata}"

    @property
    def folder(self) -> Path:
        """The store's folder, next to the other committed stores."""
        return STORES / self.name

    @property
    def archive(self) -> Path:
        """The zipped store."""
        return self.folder / f"{self.name}.zarr.zip"

    @property
    def exclude_newer(self) -> str:
        """The date up to which packages are resolved: a few days after the release."""
        return (self.released + timedelta(days=EXCLUDE_NEWER_DAYS)).isoformat()

    @property
    def requirements(self) -> list[str]:
        """The requirements to resolve: the release, and what a virtual environment of its Python had."""
        # Only the release: adding the object code's own imports, even unversioned, changes the
        # resolution (uv then prefers their newest versions and backtracks others, e.g. numba to a
        # release that doesn't build on the writer's Python). They come with spatialdata; the lock is
        # checked to pin them (``missing_object_code_requirements``).
        requirements = [f"spatialdata=={self.spatialdata}"]
        # Before Python 3.12, ``python -m venv`` and virtualenv installed setuptools into every
        # environment, and some dependencies rely on it without declaring it (xarray-schema imports
        # ``pkg_resources``). ``uv venv`` installs nothing, so add it to the lock, dated like the rest.
        if tuple(int(part) for part in self.python.split(".")[:2]) < (3, 12):
            requirements.append("setuptools")
        return requirements


_SF = STORAGE_FORMATS
# One storage format per data model, for its object code; all storage formats encoding it share it.
STORAGE_FORMATS_BY_DATA_MODEL = {sf.data_model: sf for sf in STORAGE_FORMATS.values()}
WRITERS = (
    # 0.1.0 is the first release with the ``tables/<name>`` layout; earlier releases wrote ``table/table``.
    # CI of 0.1.0: Python 3.9, 3.10.
    Writer(_SF["0.1"], "0.1.0", date(2024, 3, 24), python="3.10.14", records_container=False, overrides=(PYARROW_17,)),
    Writer(_SF["0.1"], "0.2.1", date(2024, 7, 4), python="3.12.4", records_container=False, overrides=(PYARROW_17,)),
    Writer(_SF["0.2"], "0.2.2", date(2024, 8, 7), python="3.12.5", records_container=False),
    Writer(_SF["0.2"], "0.3.0", date(2025, 1, 20), python="3.12.8"),
    Writer(_SF["0.3"], "0.4.0", date(2025, 4, 21), python="3.12.10"),
    Writer(_SF["0.3"], "0.5.0", date(2025, 8, 15), python="3.12.11"),
    Writer(_SF["0.4"], "0.6.0", date(2025, 11, 3), python="3.12.12"),
    Writer(_SF["0.4"], "0.9.0", date(2026, 11, 13), python="3.12.16"),  # latest stable release when generated
)


# --------------------------------------------------------------------------------------------
# Object code: requirements and descriptions
# --------------------------------------------------------------------------------------------

# The reference implementation's regular expression, from PEP 723 (inline script metadata).
_PEP_723 = re.compile(r"(?m)^# /// (?P<type>[a-zA-Z0-9-]+)$\s(?P<content>(^#(| .*)$\s)+)^# ///$")
_MARKDOWN_CELL = "# %% [markdown]"
_CELL = re.compile(r"^# %%( .*)?$")


def object_code_requirements(object_code: Path) -> list[str]:
    """Return the ``dependencies`` the object code declares in its PEP 723 ``script`` block."""
    blocks = [m for m in _PEP_723.finditer(object_code.read_text(encoding="utf-8")) if m.group("type") == "script"]
    if len(blocks) != 1:
        raise ValueError(f"{object_code}: expected one PEP 723 `script` block, found {len(blocks)}")
    content = "".join(line[2:] if line.startswith("# ") else line[1:] for line in blocks[0]["content"].splitlines(True))
    dependencies: list[str] = tomllib.loads(content).get("dependencies", [])
    return dependencies


def _normalized(name: str) -> str:
    """A distribution name as PEP 503 normalizes it."""
    return re.sub(r"[-_.]+", "-", name).lower()


def _pins(writer: Writer) -> dict[str, str]:
    """The committed lock's pins: normalized package name -> version."""
    return {
        _normalized(match.group(1)): match.group(2)
        for match in re.finditer(
            r"(?m)^([A-Za-z0-9][A-Za-z0-9._-]*)==(\S+)", (writer.folder / "requirements.txt").read_text()
        )
    }


def unapplied_overrides(writer: Writer) -> list[str]:
    """The writer's overrides that its committed lock doesn't pin (it needs ``--relock``)."""
    pins = _pins(writer)
    return [o.requirement for o in writer.overrides if pins.get(_normalized(o.package)) != o.version]


def missing_object_code_requirements(writer: Writer) -> list[str]:
    """The packages the writer's object code declares that its committed lock doesn't pin."""
    pinned = set(_pins(writer))
    declared = object_code_requirements(writer.storage_format.object_code)
    return [name for name in declared if _normalized(re.split(r"[\s\[<>=!~;]", name, maxsplit=1)[0]) not in pinned]


def description_path(object_code: Path) -> Path:
    """``object_data_model_1_0.py`` -> ``<stores>/object_description_data_model_1_0.md``."""
    return STORES / f"object_description_{object_code.stem.removeprefix('object_')}.md"


def export_description(object_code: Path) -> str:
    """Return the object code's description as Markdown: its percent-format Markdown cells.

    Markdown cells (``# %% [markdown]``) lose their comment prefix; code cells (``# %%``) and what
    comes before the first cell (the PEP 723 block, the docstring) are left out: the Markdown
    describes the object completely. A link to the object code ends the description. This follows
    jupytext's percent format closely enough for the object code, without depending on jupytext.
    """
    cells: list[tuple[str, list[str]]] = []
    for number, line in enumerate(object_code.read_text(encoding="utf-8").splitlines(), start=1):
        if _CELL.match(line):
            cells.append(("markdown" if line.strip() == _MARKDOWN_CELL else "code", []))
        elif cells and cells[-1][0] == "markdown":
            if line.strip() and not (line == "#" or line.startswith("# ")):
                raise ValueError(f"{object_code}:{number}: a Markdown cell holds only `#` comment lines: {line!r}")
            cells[-1][1].append(line[2:].rstrip())
    relative = object_code.relative_to(REPOSITORY).as_posix()
    parts = [f"<!-- Exported from {relative} by tools/reference_stores/generate.py --export-md-only. Do not edit. -->"]
    parts += [text for kind, lines in cells if kind == "markdown" and (text := "\n".join(lines).strip("\n"))]
    parts.append(f"The code that builds this object: [`{relative}`]({SOURCE_URL}{relative}).")
    return "\n\n".join(parts) + "\n"


def export_descriptions() -> None:
    """Write the description of every data model's object code next to the stores."""
    for object_code in sorted(OBJECT_CODE_DIR.glob("object_data_model_*.py")):
        path = description_path(object_code)
        path.write_text(export_description(object_code), encoding="utf-8", newline="\n")
        logger.info("exported %s", path.relative_to(REPOSITORY).as_posix())


# --------------------------------------------------------------------------------------------
# Checking a store against the specification, from the Zarr metadata files alone
# --------------------------------------------------------------------------------------------


def _attrs(group: Path) -> dict[str, Any]:
    """Return a Zarr group's attributes from ``zarr.json`` (Zarr v3) or ``.zattrs`` (Zarr v2)."""
    if (group / "zarr.json").is_file():
        attributes: dict[str, Any] = json.loads((group / "zarr.json").read_text()).get("attributes", {})
        return attributes
    if (group / ".zattrs").is_file():
        zattrs: dict[str, Any] = json.loads((group / ".zattrs").read_text())
        return zattrs
    return {}


def _zarr_format(group: Path) -> int | None:
    if (group / "zarr.json").is_file():
        return 3
    if (group / ".zgroup").is_file():
        return 2
    return None


def _elements(store: Path, element_type: str) -> list[Path]:
    type_group = store / element_type
    if not type_group.is_dir():
        return []
    return sorted(p for p in type_group.iterdir() if p.is_dir() and not p.name.startswith("."))


def check_store(store: Path, writer: Writer) -> list[str]:
    """Compare the versions recorded in ``store`` with the specification. Return the mismatches."""
    sf = writer.storage_format
    problems: list[str] = []

    def expect(what: str, found: Any, expected: Any) -> None:
        if found != expected:
            problems.append(f"{what}: found {found!r}, expected {expected!r}")

    expect("Zarr format", _zarr_format(store), sf.zarr_format)
    container = _attrs(store).get("spatialdata_attrs", {}).get("version")
    expect("container version", container, sf.container if writer.records_container else None)

    for element_type in ELEMENT_TYPES:
        elements = _elements(store, element_type)
        if not elements:
            problems.append(f"{element_type}: no elements found")
        for element in elements:
            where = f"{element_type}/{element.name}"
            attrs = _attrs(element)
            sd_version = attrs.get("spatialdata_attrs", {}).get("version")
            if element_type in {"images", "labels"}:
                expect(f"{where} raster version", sd_version, sf.raster)
                if sf.zarr_format == 3:
                    ngff = attrs.get("ome", {}).get("version")
                else:
                    ngff = (attrs.get("multiscales") or [{}])[0].get("version")
                expect(f"{where} NGFF version", ngff, sf.ngff)
            elif element_type in {"shapes", "points"}:
                expect(f"{where} encoding-type", attrs.get("encoding-type"), f"ngff:{element_type}")
                expect(f"{where} version", sd_version, sf.shapes if element_type == "shapes" else sf.points)
            else:
                expect(
                    f"{where} spatialdata-encoding-type", attrs.get("spatialdata-encoding-type"), "ngff:regions_table"
                )
                expect(f"{where} version", attrs.get("version"), sf.tables)
    return problems


def zip_store(store: Path, destination: Path) -> int:
    """Zip ``store`` reproducibly, uncompressed, with paths relative to the store root. Return the file count."""
    # Order by the parts as written: a WindowsPath compares case-insensitively.
    files = sorted((p for p in store.rglob("*") if p.is_file()), key=lambda p: p.relative_to(store).parts)
    with zipfile.ZipFile(destination, "w") as archive:
        for path in files:
            info = zipfile.ZipInfo(path.relative_to(store).as_posix(), date_time=ZIP_DATE_TIME)
            # Stored, not deflated: deflate's output can change with the zlib build, stored bytes
            # can't. The stores are small, and their chunks are compressed by Zarr already.
            info.compress_type = zipfile.ZIP_STORED
            info.external_attr = 0o644 << 16
            info.create_system = 3  # Unix; ZipInfo defaults to 0 (MS-DOS) on Windows
            archive.writestr(info, path.read_bytes())
    return len(files)


# --------------------------------------------------------------------------------------------
# The manifest
# --------------------------------------------------------------------------------------------


def sha256(path: Path) -> str:
    """Return the hex sha256 of a file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_manifest() -> dict[str, Any]:
    """Return the manifest of the files in ``STORES``, as ``manifest.json`` holds it.

    Lists the stores whose zip exists; the files are the ones published, in a fixed order.
    """
    data_models = sorted({writer.storage_format.data_model for writer in WRITERS})
    stores = [writer for writer in WRITERS if writer.archive.is_file()]
    files = [STORES / "README.md", STORES / "LICENSE"]
    files += [description_path(STORAGE_FORMATS_BY_DATA_MODEL[dm].object_code) for dm in data_models]
    for writer in stores:
        files += [writer.folder / "requirements.txt", writer.archive]
    return {
        "description": (
            "Reference stores of the SpatialData storage format versions: each holds the reference object of "
            "the data model its storage format encodes, written by a released spatialdata version. See README.md."
        ),
        "url": PUBLIC_URL,
        "license": "BSD-3-Clause",
        "specification": SPEC_URL,
        "data_models": {
            dm: {
                "description": description_path(STORAGE_FORMATS_BY_DATA_MODEL[dm].object_code).name,
                "python": f"spatialdata.datasets.reference_object({dm!r})",
            }
            for dm in data_models
        },
        "stores": {
            writer.name: {
                "storage_format": writer.storage_format.version,
                "data_model": writer.storage_format.data_model,
                "spatialdata": writer.spatialdata,
                "python": writer.python,
                "zip": writer.archive.relative_to(STORES).as_posix(),
                "requirements": (writer.folder / "requirements.txt").relative_to(STORES).as_posix(),
            }
            for writer in stores
        },
        "files": {
            path.relative_to(STORES).as_posix(): {"sha256": sha256(path), "size": path.stat().st_size} for path in files
        },
    }


def dump_manifest(manifest: dict[str, Any]) -> str:
    """Serialize the manifest as ``manifest.json`` stores it."""
    return json.dumps(manifest, indent=2) + "\n"


def write_manifest() -> None:
    """Rewrite ``manifest.json`` from the files in ``STORES``."""
    (STORES / MANIFEST).write_text(dump_manifest(build_manifest()), encoding="utf-8", newline="\n")
    logger.info("wrote %s", (STORES / MANIFEST).relative_to(REPOSITORY).as_posix())


# --------------------------------------------------------------------------------------------
# Generating
# --------------------------------------------------------------------------------------------


def _run(command: list[str], cwd: Path | None = None, stdin: str | None = None) -> None:
    logger.debug("running %s", " ".join(command))
    subprocess.run(command, cwd=cwd, input=stdin, text=True, check=True)


def lock(writer: Writer) -> None:
    """Resolve the writer's environment for every platform into ``requirements.txt``."""
    # Run inside the folder, so the command uv records in the file's header has no local paths.
    overrides_file = writer.folder / "overrides.txt"  # removed again: the lock records the result
    override_args: list[str] = []
    if writer.overrides:
        overrides_file.write_text("".join(f"{o.requirement}\n" for o in writer.overrides), encoding="utf-8")
        override_args = ["--override", overrides_file.name, *_exclude_newer_package_args(writer)]
    try:
        _run(
            [
                "uv", "pip", "compile", "-",
                "--universal",
                "--python-version", writer.python,
                "--exclude-newer", writer.exclude_newer,
                *override_args,
                "--no-config",
                "--output-file", "requirements.txt",
            ],
            cwd=writer.folder,
            stdin="".join(f"{requirement}\n" for requirement in writer.requirements),
        )  # fmt: skip
    finally:
        overrides_file.unlink(missing_ok=True)


def _exclude_newer_package_args(writer: Writer) -> list[str]:
    return [arg for o in writer.overrides for arg in ("--exclude-newer-package", o.exclude_newer)]


def write(writer: Writer, store: Path, work_dir: Path) -> None:
    """Install exactly the locked environment and write the store in it."""
    venv = work_dir / "venv"
    python = venv / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
    _run(["uv", "venv", "--no-config", "--python", writer.python, str(venv)])
    # --exclude-newer also dates the build environments of source distributions (e.g. setuptools).
    _run(
        [
            "uv", "pip", "sync",
            "--no-config",
            "--exclude-newer", writer.exclude_newer,
            *_exclude_newer_package_args(writer),
            "--python", str(python),
            str(writer.folder / "requirements.txt"),
        ]
    )  # fmt: skip
    _run([str(python), "-I", str(HERE / "write.py"), str(writer.storage_format.object_code), str(store)])


def build_store(writer: Writer, archive: Path) -> None:
    """Write, check and zip the reference store of one writer, from its committed lock, to ``archive``."""
    missing = missing_object_code_requirements(writer)
    if missing:
        raise SystemExit(
            f"[{writer.name}] requirements.txt doesn't pin {', '.join(missing)}, which the object code imports"
        )
    unapplied = unapplied_overrides(writer)
    if unapplied:
        raise SystemExit(f"[{writer.name}] requirements.txt doesn't pin the overrides {', '.join(unapplied)}: --relock")
    with tempfile.TemporaryDirectory() as tmp:
        work_dir = Path(tmp)
        store = work_dir / "store.zarr"
        logger.info("[%s] writing the store", writer.name)
        write(writer, store, work_dir)
        problems = check_store(store, writer)
        if problems:
            details = "\n  ".join(problems)
            raise SystemExit(f"[{writer.name}] the store does not match the specification ({SPEC_URL}):\n  {details}")
        store_bytes = sum(p.stat().st_size for p in store.rglob("*") if p.is_file())
        n_files = zip_store(store, archive)
    logger.info(
        "[%s] %s: %d files, %.1f KiB unzipped, %.1f KiB zipped",
        writer.name,
        archive.name,
        n_files,
        store_bytes / 1024,
        archive.stat().st_size / 1024,
    )


def generate(writer: Writer, relock: bool) -> None:
    """Lock, write, check and zip the reference store of one writer."""
    writer.folder.mkdir(exist_ok=True)
    if relock or not (writer.folder / "requirements.txt").is_file():
        logger.info("[%s] resolving the environment", writer.name)
        lock(writer)
    build_store(writer, writer.archive)


def diff_zips(committed: Path, regenerated: Path, limit: int = 20) -> list[str]:
    """Return the entries that differ between two zips (by name, size and CRC), at most ``limit``."""
    if not committed.is_file():
        return [f"{committed.name}: not committed"]
    with zipfile.ZipFile(committed) as a, zipfile.ZipFile(regenerated) as b:
        old = {info.filename: (info.file_size, info.CRC) for info in a.infolist()}
        new = {info.filename: (info.file_size, info.CRC) for info in b.infolist()}
    differences = [f"{name}: only committed" for name in sorted(old.keys() - new.keys())]
    differences += [f"{name}: only regenerated" for name in sorted(new.keys() - old.keys())]
    differences += [
        f"{name}: size {old[name][0]} -> {new[name][0]}, crc {old[name][1]:08x} -> {new[name][1]:08x}"
        for name in sorted(old.keys() & new.keys())
        if old[name] != new[name]
    ]
    if not differences and list(old) != list(new):
        differences.append("same entries, in another order")
    if not differences:
        differences.append("same entries and contents: the zip container differs")
    return differences[:limit] + ([f"... and {len(differences) - limit} more"] if len(differences) > limit else [])


def verify(writer: Writer, keep: Path | None = None) -> list[str]:
    """Regenerate the store from its committed lock and compare its sha256 with ``manifest.json``.

    Writes nothing in the repository. Returns the differences; with ``keep``, a differing regenerated
    zip is copied there for inspection.
    """
    key = writer.archive.relative_to(STORES).as_posix()
    expected = json.loads((STORES / MANIFEST).read_text(encoding="utf-8"))["files"].get(key, {}).get("sha256")
    if expected is None:
        return [f"{key}: not in {MANIFEST}"]
    if not (writer.folder / "requirements.txt").is_file():
        return [f"{writer.name}/requirements.txt: not committed"]
    with tempfile.TemporaryDirectory() as tmp:
        regenerated = Path(tmp) / writer.archive.name
        build_store(writer, regenerated)
        actual = sha256(regenerated)
        if actual == expected:
            logger.info("[%s] regenerated identically: sha256 %s", writer.name, actual)
            return []
        problems = [f"{key}: regenerated with sha256 {actual}, {MANIFEST} has {expected}"]
        problems += [f"  {difference}" for difference in diff_zips(writer.archive, regenerated)]
        if keep is not None:
            keep.mkdir(parents=True, exist_ok=True)
            shutil.move(regenerated, keep / regenerated.name)  # not replace(): the temp folder may be on another drive
    return problems


def selected_writers(storage_formats: list[str] | None, stores: list[str] | None) -> list[Writer]:
    """The writers selected by ``--storage-format`` and ``--store`` (default: all)."""
    if not storage_formats and not stores:
        return list(WRITERS)
    return [
        writer
        for writer in WRITERS
        if writer.storage_format.version in (storage_formats or []) or writer.name in (stores or [])
    ]


def main(argv: list[str] | None = None) -> None:
    """Generate the reference stores selected on the command line (default: all)."""
    parser = argparse.ArgumentParser(description="Generate the reference stores of each storage format version.")
    parser.add_argument(
        "--storage-format",
        action="append",
        choices=sorted(STORAGE_FORMATS),
        help="storage format version to generate (repeatable; default: all)",
    )
    parser.add_argument(
        "--store",
        action="append",
        choices=[writer.name for writer in WRITERS],
        metavar="NAME",
        help="store to generate, e.g. storage-format-0.4_spatialdata-0.6.0 (repeatable; default: all)",
    )
    parser.add_argument("--relock", action="store_true", help="re-resolve requirements.txt even if it already exists")
    parser.add_argument(
        "--missing-only", action="store_true", help="generate only the stores whose zip does not exist yet"
    )
    parser.add_argument(
        "--export-md-only",
        action="store_true",
        help="only export the descriptions of the reference objects and rewrite manifest.json",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="regenerate the selected stores from their committed locks in a temporary folder and compare their "
        "sha256 with manifest.json; writes nothing",
    )
    parser.add_argument(
        "--keep", type=Path, metavar="DIR", help="with --verify: copy regenerated zips that differ to this folder"
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="also log the commands that are run")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO, format="%(message)s")
    if args.export_md_only and (args.storage_format or args.store or args.relock or args.missing_only or args.verify):
        parser.error("--export-md-only takes no other option")
    if args.verify and (args.relock or args.missing_only):
        parser.error("--verify uses the committed locks and stores: no --relock or --missing-only")
    if args.keep is not None and not args.verify:
        parser.error("--keep needs --verify")
    writers = selected_writers(args.storage_format, args.store)

    if args.verify:
        problems = [problem for writer in writers for problem in verify(writer, keep=args.keep)]
        if problems:
            raise SystemExit("regenerated stores differ from the committed ones:\n" + "\n".join(problems))
        logger.info("%d stores regenerated identically", len(writers))
        return

    export_descriptions()
    if not args.export_md_only:
        for writer in writers:
            if args.missing_only and writer.archive.is_file():
                logger.info("[%s] exists, skipped", writer.name)
                continue
            generate(writer, relock=args.relock)
    write_manifest()


if __name__ == "__main__":
    main()
