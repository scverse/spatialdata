# Reference stores of each storage format version

The round-trip tests in `tests/io/test_format.py` write a store and read it back with the same
code, so they still pass if the writer and the reader change together. They cannot show that a
store written by an older release still reads the same.

The reference stores here can: each one was written by a released spatialdata version and is then
committed unchanged. `tests/io/test_reference_stores.py` reads every store with the current code
and compares the result with the object the store was written from
(`spatialdata.datasets.reference_object`).

## Stores

Each **storage format version** is written by the first and the last spatialdata release that wrote
it by default. For the current storage format, the last one is the latest stable release when the
stores were generated.

  | Storage format | Written by                  |
  | -------------- | --------------------------- |
  | 0.1            | spatialdata 0.1.0 and 0.2.1 |
  | 0.2            | spatialdata 0.2.2 and 0.3.0 |
  | 0.3            | spatialdata 0.4.0 and 0.5.0 |
  | 0.4            | spatialdata 0.6.0 and 0.9.0 |

For what each storage format contains (container, element, Zarr and NGFF versions), see the
[storage format versions](https://spatialdata-spec.scverse.org/storage-format-versions.html#storage-versions)
in the specification. `generate.py` keeps the only copy of those versions in this repository, to
check every written store against them; update it when the specification changes.

Each store has its own folder, named after the storage format and the writer:

```
storage-format-0.4_spatialdata-0.6.0/
├── requirements.txt                                  # the writer's environment, for every platform
└── storage-format-0.4_spatialdata-0.6.0.zarr.zip     # the store, zipped
```

- `requirements.txt` is resolved with `uv pip compile --universal` for the writer's Python version,
  from packages uploaded up to three days after the release. Its header records the exact command.
- The zip holds the store with paths relative to the store root, so it can be opened as a Zarr
  `ZipStore`. Timestamps and file order are fixed, so the same environment gives the same bytes.

Every store holds the same small object:

```
SpatialData object
├── Images
│     └── 'image_multiscale': DataTree[cyx] (3, 16, 16), (3, 8, 8)
├── Labels
│     └── 'labels_single_scale': DataArray[yx] (16, 16)
├── Points
│     └── 'points': DataFrame with shape: (<Delayed>, 4) (2D points)
├── Shapes
│     ├── 'circles': GeoDataFrame shape: (2, 2) (2D shapes)
│     └── 'polygons': GeoDataFrame shape: (2, 1) (2D shapes)
└── Tables
      └── 'table': AnnData (2, 3)
with coordinate systems:
    ▸ 'aligned', with elements:
        image_multiscale (Images), circles (Shapes)
    ▸ 'global', with elements:
        image_multiscale (Images), labels_single_scale (Labels), points (Points), circles (Shapes), polygons (Shapes)
```

## Regenerating

Committed stores are not meant to be regenerated. Regenerate a store only to add a storage format
or a writer, or when a store turns out to be wrong, and say why in the commit message.

Needs [uv](https://docs.astral.sh/uv/) and access to PyPI. From the repository root:

```bash
python tools/reference_stores/generate.py --missing-only        # only stores not committed yet
python tools/reference_stores/generate.py --storage-format 0.4  # one storage format
python tools/reference_stores/generate.py --relock              # also re-resolve requirements.txt
python tools/reference_stores/generate.py --export-md-only      # only the object's description
```

The script reuses an existing `requirements.txt`, installs exactly that environment with the
writer’s Python version, writes the store with `write.py`, checks the recorded versions against the
specification, and zips the store. It stops if the versions differ.

Each writer runs on the Python of its release date: Python 3.12 if the release’s CI tested it,
otherwise the newest minor version it tested, at the last patch release published on or before the
release. Old dependencies can break on later patch releases (dask 2024.2.1 and older fail to import
on Python 3.12.3 and later). The versions are set in `generate.py` (`Writer.python`).
Writers on Python 3.11 or older also get setuptools in their environment, as virtual environments
of those Python versions had it, and some old dependencies import `pkg_resources` without declaring
it.

## Files

- `tools/reference_stores/generate.py`: resolves, writes, checks and zips the stores, and exports
  the object's description; standard library only.
- `tools/reference_stores/write.py`: runs inside a writer's environment and writes one store.
- `src/spatialdata/datasets/reference/object_data_model_1_0.py`: the object every store holds.
  Frozen: a new data model version gets a new module. It must run with spatialdata 0.1.0 and
  later and with `main`, so it uses only public APIs that exist in all of them.

## Not covered

The specification allows these variants, which no store here covers:

- storage format 0.3 written by spatialdata 0.6 and later on request
- GeoArrow-encoded shapes (spatialdata 0.7 and later, on request)
- the single-table `table/table` layout of spatialdata before 0.1.0
- shapes elements mixing geometry types (e.g. Polygon and MultiPolygon), which storage format 0.1
  cannot store
- `nullable-string-array` strings from anndata 0.13 and later, unless the environment of the latest
  writer includes anndata 0.13 (see its `requirements.txt`)

Add a store for a variant if a reader change turns out to depend on it.
