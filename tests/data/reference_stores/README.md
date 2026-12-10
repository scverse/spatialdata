# Reference stores of each storage format version

Small SpatialData stores, one or two per storage format version, each written by a released
version of the Python package `spatialdata`. Every store holds the same reference object, with
fixed values, so a reader of SpatialData stores can check what it reads from each storage format
against a known answer.

They are committed in the spatialdata repository, in `tests/data/reference_stores/`, and published
unchanged at <https://exampledata.scverse.org/spatialdata/reference_stores/>, with the same layout.

## Stores

Each **storage format version** is written by the first and the last spatialdata release that wrote
it by default. For the current storage format, the last one is the latest stable release when the
stores were generated.

| Storage format | Data model | Written by                  |
| -------------- | ---------- | --------------------------- |
| 0.1            | 1.0        | spatialdata 0.1.0 and 0.2.1 |
| 0.2            | 1.0        | spatialdata 0.2.2 and 0.3.0 |
| 0.3            | 1.0        | spatialdata 0.4.0 and 0.5.0 |
| 0.4            | 1.0        | spatialdata 0.6.0 and 0.9.0 |

For what each storage format contains (container, element, Zarr and NGFF versions) and the data
model it encodes, see the
[storage format versions](https://spatialdata-spec.scverse.org/storage-format-versions.html#storage-versions)
in the specification.

```
reference_stores/
├── README.md                                  # this file
├── LICENSE                                    # BSD-3-Clause, as spatialdata
├── manifest.json                              # every file with its sha256, and each store
├── object_description_data_model_1_0.md       # the reference object of data model 1.0
└── storage-format-0.4_spatialdata-0.6.0/
    ├── requirements.txt                       # the writer's environment, for every platform
    └── storage-format-0.4_spatialdata-0.6.0.zarr.zip
```

- **The zip** holds the store, uncompressed, with paths relative to the store root: open it as a
  Zarr `ZipStore`, or unzip it into a folder named `<name>.zarr`. It doesn't contain a top-level
  `<name>.zarr/` folder.
- **`requirements.txt`** pins the writer's environment: the spatialdata release and every
  dependency, resolved with `uv pip compile --universal` for the writer's Python version, from
  packages uploaded up to three days after the release. Its header records the exact command.
  The two storage format 0.1 stores (writers 0.1.0 and 0.2.1) use pyarrow 17.0.0 instead of the
  release-date version (see "Regenerating").
- **`manifest.json`** lists, per store, its storage format, data model, spatialdata release and Python
  version, and, per file, its sha256 and size.

## The reference object

`object_description_data_model_1_0.md` describes the object every store here holds, completely:
each element's values, and the coordinate systems. In Python, it is
`spatialdata.datasets.reference_object("1.0")`.

All elements are derived from the Shepp–Logan phantom (Shepp and Logan, 1974), ten ellipses that
model a head section:

- images `image_multiscale`: the phantom, 3 channels, 256 × 256 pixels, `uint8`, with a level
  downscaled by 2;
- labels `labels_single_scale`: two of the ellipses, 256 × 256 pixels, `uint8`;
- points `points`: the centres of three ellipses;
- shapes `circles`: two circular ellipses; `polygons`: the skull, a polygon with a hole;
  `bounding_boxes`: a multipolygon of two bounding boxes;
- tables `table`: annotates the circles.

The coordinate systems are `global` (pixel units) and `original_phantom` (the paper's units).
Most elements are in both; `polygons` is only in `global`, and `bounding_boxes` only in
`original_phantom`.

The object is frozen. A new data model version gets a new reference object, with its own
description, and the stores of the storage formats that encode it.

## Downloading and verifying

Download `manifest.json` and the files you need from
<https://exampledata.scverse.org/spatialdata/reference_stores/>, and compare each file's sha256
with the one in `manifest.json`:

```bash
base=https://exampledata.scverse.org/spatialdata/reference_stores
name=storage-format-0.4_spatialdata-0.6.0
curl -fsSO "$base/manifest.json"
curl -fsSO "$base/$name/$name.zarr.zip"
sha256sum "$name.zarr.zip"   # equal to manifest.json's files["<name>/<name>.zarr.zip"].sha256
```

The server rejects some HTTP clients' default User-Agent with `403` (Cloudflare's "error code:
1010"), Python's `urllib` among them. Send one of your own:

```python
from urllib.request import Request, urlopen

url = "https://exampledata.scverse.org/spatialdata/reference_stores/manifest.json"
with urlopen(Request(url, headers={"User-Agent": "my-tool/1.0"})) as response:
    manifest = response.read()
```

Published zips and `requirements.txt` files are never replaced: a store that turns out to be wrong
is fixed under a new name. `README.md`, `manifest.json` and the object descriptions may be updated.

## License

BSD-3-Clause, as spatialdata; see `LICENSE`.

## Testing spatialdata against them

The round-trip tests in `tests/io/test_format.py` write a store and read it back with the same
code, so they still pass if the writer and the reader change together. They cannot show that a
store written by an older release still reads the same.

`tests/io/test_reference_stores.py` can: it reads every store with the current code and compares
the result with the reference object of the store's data model.

## Consistency checks

The object code (`src/spatialdata/datasets/reference/object_data_model_1_0.py`), its exported
description, the stores, their locks, `manifest.json` and the published copy are checked against
each other:

| Check | What it makes sure of | Where it runs |
|---|---|---|
| `test_read_reference_store`, `test_read_reference_store_selection` | every store reads back, whole and by element type, as the reference object of its data model | tests, every pull request |
| `test_manifest_is_up_to_date` | every file has the sha256 and size `manifest.json` lists, and the manifest's store entries are current | tests, every pull request |
| `test_manifest_lists_every_file` | no file in this folder is missing from `manifest.json` (caches and hidden files aside) | tests, every pull request |
| `test_description_is_exported` | `object_description_data_model_1_0.md` equals the object code's Markdown blocks | tests, every pull request |
| `test_description_table_matches_ellipses` | the phantom's table in the description holds the values the code uses (`ELLIPSES`) | tests, every pull request |
| `test_lock_pins_object_code_requirements` | every writer's `requirements.txt` pins the packages the object code imports | tests, every pull request |
| `test_lock_applies_overrides` | every writer's `requirements.txt` pins the versions its overrides set (`Writer.overrides`) | tests, every pull request |
| `test_every_data_model_has_a_reference_object` | every storage format's data model has object code, registered in `DATA_MODELS` | tests, every pull request |
| `test_store_regenerates_identically` | each store, regenerated from its committed lock, is byte for byte the committed zip | opt-in test; "Reference stores reproducible" workflow |
| "Reference stores reproducible" workflow | the same, per store on Linux, macOS and Windows | pull requests changing a store, a lock, the generator or the object code; monthly; on demand |
| "Reference stores mirror" workflow, on pull requests | no published zip or `requirements.txt` is changed or removed | pull requests changing this folder |
| "Reference stores mirror" workflow, scheduled | the published copy equals this folder; opens an issue if not | 1st and 15th of each month; on demand |

To run them locally, from the repository root:

```bash
pytest tests/io/test_reference_stores.py                     # the tests run on every pull request
pytest tests/io/test_reference_stores.py --run-reference-regeneration -k regenerates
                                                              # regenerate every store and compare (slow;
                                                              # needs uv and PyPI)
python tools/reference_stores/generate.py --verify --store storage-format-0.4_spatialdata-0.6.0
                                                              # the same for one store, without pytest
python tools/reference_stores/check_mirror.py --published-unchanged
                                                              # published files unchanged (needs network)
python tools/reference_stores/check_mirror.py                # the published copy equals this folder
```

When a check fails:

- After editing this README, the license or the object code's Markdown blocks: run
  `python tools/reference_stores/generate.py --export-md-only`, which re-exports the description
  and rewrites `manifest.json`, and commit the result.
- A read test fails after the object code changed, which is allowed only before any store is
  published: regenerate the stores with `python tools/reference_stores/generate.py`, keeping the
  committed `requirements.txt` files.
- A published zip or `requirements.txt` differs: don't replace it. Find out which copy is wrong,
  and fix a wrong store under a new writer.

Pre-commit's formatters skip this folder, and `.gitattributes` turns off line-ending conversion
in it, so files don't change after their sum is recorded.

## Regenerating

Committed stores are not meant to be regenerated. Regenerate a store only to add a storage format
or a writer, or when a store turns out to be wrong, and say why in the commit message. A store that
is already published can't be replaced (see above): fix it under a new writer instead.

### Adding a store

1. In a branch, add a `Writer` to `WRITERS` in `tools/reference_stores/generate.py`. For a new
   storage format, also add its `StorageFormat`, from the specification. For a new data model
   version, also add its object code, `object_data_model_<MAJOR>_<MINOR>.py` in
   `src/spatialdata/datasets/reference/` (copy the latest, keep it standalone), and register it in
   `DATA_MODELS` there. The read tests now fail: the store is
   missing.
2. Generate the missing store, from the repository root (needs [uv](https://docs.astral.sh/uv/)
   and access to PyPI):

   ```bash
   python tools/reference_stores/generate.py --missing-only
   ```

   Commit the new store folder (zip and `requirements.txt`), `manifest.json` and any changed
   description, and push. In review, check that only new files were added: the diff of
   `manifest.json` adds entries and changes none of a published zip or `requirements.txt`. On the
   pull request:

   - the tests check that the store reads back as the reference object and matches `manifest.json`;
   - the "Reference stores reproducible" workflow regenerates every store from its committed lock
     on Linux, macOS and Windows and checks that it is byte for byte the committed one, so the
     store was written by the environment in its `requirements.txt`;
   - the "Reference stores mirror" workflow checks that no published zip or `requirements.txt`
     changed.
3. After the merge into `main`, publish: trigger the `upload_reference_stores` DAG in
   [spatialdata-integration-testing](https://github.com/scverse/spatialdata-integration-testing).
   It uploads the files `manifest.json` lists, and only those not published yet.

All options, from the repository root:

```bash
python tools/reference_stores/generate.py --missing-only        # only stores not committed yet
python tools/reference_stores/generate.py --storage-format 0.4  # one storage format
python tools/reference_stores/generate.py --relock              # also re-resolve requirements.txt
python tools/reference_stores/generate.py --export-md-only      # only the descriptions and manifest.json
python tools/reference_stores/generate.py --verify --store storage-format-0.4_spatialdata-0.6.0
                                                                # regenerate in a temporary folder and
                                                                # compare with manifest.json; writes nothing
```

The tests run the same check with `pytest --run-reference-regeneration -k regenerates`.

The script reuses an existing `requirements.txt`, installs exactly that environment with the
writer's Python version, writes the store with `write.py`, checks the recorded versions against the
specification, and zips the store. It stops if the versions differ. Every run then re-exports the
descriptions and rewrites `manifest.json`.

Each writer runs on the Python of its release date: Python 3.12 if the release's CI tested it,
otherwise the newest minor version it tested, at the last patch release published on or before the
release. Old dependencies can break on later patch releases (dask 2024.2.1 and older fail to import
on Python 3.12.3 and later). The versions are set in `generate.py` (`Writer.python`).
On Python 3.11 or older, each writer's environment also gets setuptools, as virtual environments
of those Python versions had it and some old dependencies import `pkg_resources` without declaring
it. The packages the object code imports besides spatialdata (its PEP 723 block) come with
spatialdata; the script stops if a writer's lock doesn't pin one of them.

A writer can override a package's version (`Writer.overrides` in `generate.py`). The lock is then
resolved with `uv pip compile --override`, with that package dated by the overriding version's
upload (`--exclude-newer-package`); the lock's header records both. The writers 0.1.0 and 0.2.1
use pyarrow 17.0.0 instead of 15.0.2 and 16.1.0. Before 17.0.0, the order of the key-value
metadata Arrow embeds in Parquet files depended on the compiler, so the points parquet written on
macOS differed from the one written on Linux
([apache/arrow#40361](https://github.com/apache/arrow/issues/40361)); the data was the same.
spatialdata never set an upper bound on pyarrow, so these releases also ran with pyarrow 17 once it
was released.

Keep the committed `requirements.txt` files: they are the environments that wrote the stores.
Without them, the script resolves new ones, which can differ, or fail to install.

## Files

- `src/spatialdata/datasets/reference/object_data_model_1_0.py`: the reference object for data
  model 1.0, with its description. Frozen. It must run with spatialdata 0.1.0 and later and with
  `main`, so it uses only public APIs that exist in all of them.
- `tools/reference_stores/generate.py`: resolves, writes, checks and zips the stores, exports the
  descriptions and writes `manifest.json`; standard library only. It keeps the only copy of the
  specification's storage format versions in this repository, to check every written store
  against them; update it when the specification changes.
- `tools/reference_stores/write.py`: runs inside a writer's environment and writes one store.
- `tools/reference_stores/check_mirror.py`: compares the published copy with this folder. The
  "Reference stores mirror" workflow runs it on the 1st and 15th of each month and opens an issue
  when they differ. On pull requests that change this folder, it checks only that published zips
  and `requirements.txt` files are unchanged.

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
