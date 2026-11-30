from __future__ import annotations

import dask.array as da
import numpy as np
import pytest
from skimage.measure import regionprops

from spatialdata._core._labels_chunk_stats import _pairs, compute_label_chunk_stats

RNG = np.random.default_rng(0)


def _blob_labels(shape: tuple[int, ...], n_labels: int, offset: int = 0) -> np.ndarray:
    """Labels from nearest seed (Voronoi-like), with some background; label values start at ``offset + 1``."""
    seeds = np.stack([RNG.integers(0, s, n_labels) for s in shape], axis=1)
    grid = np.stack(np.meshgrid(*[np.arange(s) for s in shape], indexing="ij"), axis=-1)
    d2 = ((grid[..., None, :] - seeds) ** 2).sum(-1)
    lab = d2.argmin(-1) + 1 + offset
    lab[RNG.random(shape) < 0.2] = 0
    return lab.astype(np.uint32 if offset < 2**31 else np.uint64)


def _reference(lab: np.ndarray):
    """Per-label stats with pixel centres at i + 0.5 (skimage uses centres at i)."""
    out = {}
    values, dense = np.unique(lab, return_inverse=True)  # skimage allocates by max label value; densify first
    dense = dense.reshape(lab.shape) + (values[0] != 0)
    values = values if values[0] == 0 else np.r_[0, values]
    for rp in regionprops(dense):
        coords = rp.coords.astype(float) + 0.5
        out[int(values[rp.label])] = {
            "count": rp.area,
            "centroid": coords.mean(0),
            "cov": np.cov(coords.T, bias=True).reshape(lab.ndim, lab.ndim),
            "bbox_min": np.array(rp.bbox[: lab.ndim]),
            "bbox_max": np.array(rp.bbox[lab.ndim :]),
        }
    return out


@pytest.mark.parametrize(
    ("shape", "chunks", "offset"),
    [
        ((60, 70), (16, 25), 0),  # irregular edge chunks
        ((60, 70), (60, 70), 0),  # single chunk
        ((60, 70), (7, 9), 10**9),  # sparse label values -> sort fallback
        ((12, 20, 18), (5, 8, 7), 0),  # 3D
    ],
)
def test_chunk_stats_match_regionprops(shape, chunks, offset):
    lab = _blob_labels(shape, n_labels=25, offset=offset)
    dims = ("z", "y", "x")[-len(shape) :]
    stats = compute_label_chunk_stats(da.from_array(lab, chunks=chunks), dims)
    assert stats.n_chunks == int(np.prod([len(c) for c in da.from_array(lab, chunks=chunks).chunks]))
    df = stats.per_label(return_background=False)
    ref = _reference(lab)

    assert df.index.tolist() == sorted(ref)
    assert df["count"].tolist() == [ref[k]["count"] for k in df.index]
    for k, row in df.iterrows():
        r = ref[k]
        np.testing.assert_allclose([row[f"centroid_{d}"] for d in dims], r["centroid"], rtol=1e-12)
        for a, b in _pairs(len(dims)):
            np.testing.assert_allclose(row[f"cov_{dims[a]}_{dims[b]}"], r["cov"][a, b], atol=1e-9)
        np.testing.assert_array_equal([row[f"bbox_min_{d}"] for d in dims], r["bbox_min"])
        np.testing.assert_array_equal([row[f"bbox_max_{d}"] for d in dims], r["bbox_max"])


def test_chunk_stats_rows_are_per_chunk():
    lab = np.zeros((4, 6), dtype=np.int32)
    lab[1:3, 2:5] = 7  # spans the chunk border at x = 3
    stats = compute_label_chunk_stats(da.from_array(lab, chunks=(4, 3)), ("y", "x"))
    assert stats.chunk_offsets.tolist() == [0, 2, 4]
    assert stats.label.tolist() == [0, 7, 0, 7]
    assert stats.count.tolist() == [10, 2, 8, 4]
    # chunk-local sums of the x index of label 7: chunk 0 has x = 2 (twice), chunk 1 has x = 0, 1 (twice each)
    assert stats.sum[[1, 3], 1].tolist() == [4, 2]
    assert stats.bbox_min[3].tolist() == [1, 0] and stats.bbox_max[3].tolist() == [3, 2]
    df = stats.per_label()
    assert df.loc[7, "count"] == 6
    assert df.loc[7, "centroid_x"] == pytest.approx(3.5)
    assert df.loc[7, ["bbox_min_x", "bbox_max_x"]].tolist() == [2, 5]


def test_chunk_stats_optional_parts_and_numpy_input():
    lab = _blob_labels((20, 20), n_labels=5)
    stats = compute_label_chunk_stats(lab, ("y", "x"), second_moments=False, bbox=False)
    assert stats.n_chunks == 1 and stats.sum2 is None and stats.bbox_min is None
    df = stats.per_label()
    assert list(df.columns) == ["count", "centroid_y", "centroid_x"]
    assert df["count"].sum() == lab.size


def test_chunk_stats_large_coordinates_are_precise():
    # small labels far from the origin, one of them spanning two chunks: no precision loss to the large offset
    lab = np.zeros((150_010, 4), dtype=np.uint32)
    lab[150_001:150_004, 1:3] = 3
    lab[149_998:150_002, 0] = 4  # rows 149998..150001, across the chunk border at 150000
    stats = compute_label_chunk_stats(da.from_array(lab, chunks=((150_000, 10), (4,))), ("y", "x"))
    df = stats.per_label(return_background=False)
    assert df.loc[3, "count"] == 6
    assert df.loc[3, "centroid_y"] == 150_002.5
    assert df.loc[3, "cov_y_y"] == pytest.approx(2 / 3, abs=1e-12)
    assert df.loc[3, "cov_x_x"] == pytest.approx(1 / 4, abs=1e-12)
    assert df.loc[3, "cov_y_x"] == pytest.approx(0, abs=1e-12)
    assert df.loc[4, "centroid_y"] == 150_000.0
    assert df.loc[4, "cov_y_y"] == pytest.approx(5 / 4, abs=1e-12)
    assert df.loc[4, ["bbox_min_y", "bbox_max_y"]].tolist() == [149_998, 150_002]


def test_chunk_stats_noise_and_empty():
    # worst case for the run-length encoding: every run is a single pixel
    lab = RNG.integers(0, 50, (33, 41)).astype(np.int16)
    df = compute_label_chunk_stats(da.from_array(lab, chunks=(10, 12)), ("y", "x")).per_label()
    ref = _reference(lab)
    assert df["count"].sum() == lab.size
    for k in [1, 17, 49]:
        assert df.loc[k, "count"] == ref[k]["count"]
        np.testing.assert_allclose(df.loc[k, ["centroid_y", "centroid_x"]].to_numpy(float), ref[k]["centroid"])
        np.testing.assert_allclose(df.loc[k, "cov_y_x"], ref[k]["cov"][0, 1], atol=1e-9)

    empty = compute_label_chunk_stats(np.zeros((0, 5), dtype=np.uint8), ("y", "x"))
    assert len(empty.per_label()) == 0
