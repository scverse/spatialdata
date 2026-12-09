from __future__ import annotations

import dask.array as da
import numpy as np
import pandas as pd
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
    stats = compute_label_chunk_stats(da.from_array(lab, chunks=chunks), dims, merge_small_chunks=False)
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
    stats = compute_label_chunk_stats(da.from_array(lab, chunks=(4, 3)), ("y", "x"), merge_small_chunks=False)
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
    df = compute_label_chunk_stats(
        da.from_array(lab, chunks=(10, 12)), ("y", "x"), merge_small_chunks=False
    ).per_label()
    ref = _reference(lab)
    assert df["count"].sum() == lab.size
    for k in [1, 17, 49]:
        assert df.loc[k, "count"] == ref[k]["count"]
        np.testing.assert_allclose(df.loc[k, ["centroid_y", "centroid_x"]].to_numpy(float), ref[k]["centroid"])
        np.testing.assert_allclose(df.loc[k, "cov_y_x"], ref[k]["cov"][0, 1], atol=1e-9)

    empty = compute_label_chunk_stats(np.zeros((0, 5), dtype=np.uint8), ("y", "x"))
    assert len(empty.per_label()) == 0


# --- regressions from the review of #1338 ---


def test_uint64_ids_above_2_53_stay_distinct():
    big = np.uint64(2**53)
    lab = np.array([[big + 1, big + 1, big + 2], [big + 3, big + 2, 0]], dtype=np.uint64)
    df = compute_label_chunk_stats(da.from_array(lab, chunks=(1, 2)), ("y", "x"), merge_small_chunks=False).per_label()
    assert df.index.dtype == np.uint64
    assert df.index.tolist() == [0, 2**53 + 1, 2**53 + 2, 2**53 + 3]
    assert df["count"].tolist() == [1, 2, 2, 1]


@pytest.mark.parametrize(
    ("dtype", "values"),
    [(np.bool_, [False, True]), (np.int8, [-1, 0, 127]), (np.int16, [-1, 0, 32767]), (np.int8, [-128, 127])],
)
def test_small_and_bool_dtypes(dtype, values):
    # large enough (one run per pixel) for the bincount path, where values - vmin used to wrap in the label dtype
    lab = np.resize(np.array(values, dtype=dtype), (100, 101))
    df = compute_label_chunk_stats(da.from_array(lab, chunks=-1), ("y", "x")).per_label()
    uniq, counts = np.unique(lab, return_counts=True)
    assert df.index.tolist() == uniq.tolist()
    assert df["count"].tolist() == counts.tolist()


def test_negative_labels_drop_only_background():
    lab = np.array([[-2, -1, 0, 1]], dtype=np.int32)
    df = compute_label_chunk_stats(lab, ("y", "x")).per_label(return_background=False)
    assert df.index.tolist() == [-2, -1, 1]


def test_coords_positions_average_the_coordinate_values():
    lab = _blob_labels((20, 30), n_labels=6)
    coords = [np.sort(RNG.random(20)) * 100, np.cumsum(RNG.random(30))]  # irregular
    stats = compute_label_chunk_stats(
        da.from_array(lab, chunks=(7, 8)), ("y", "x"), coords=coords, merge_small_chunks=False
    )
    df = stats.per_label()
    yy, xx = np.meshgrid(*coords, indexing="ij")
    for k in [0, 3, 6]:
        mask = lab == k
        assert df.loc[k, "centroid_y"] == pytest.approx(yy[mask].mean(), rel=1e-12)
        assert df.loc[k, "centroid_x"] == pytest.approx(xx[mask].mean(), rel=1e-12)
        assert df.loc[k, "cov_y_x"] == pytest.approx(np.cov(yy[mask], xx[mask], bias=True)[0, 1], rel=1e-9, abs=1e-9)


@pytest.mark.parametrize("shape", [(0, 5), (4, 0), (0, 0)])
def test_zero_length_axis(shape):
    stats = compute_label_chunk_stats(da.zeros(shape, dtype=np.uint16, chunks=2), ("y", "x"))
    assert len(stats.per_label()) == 0


def test_many_chunks_single_graph_layer(monkeypatch):
    # one map_blocks layer instead of one delayed per chunk: the graph does not grow by a layer per chunk
    layers = []
    original = da.Array.compute

    def compute(self, **kwargs):
        layers.append(len(self.dask.layers))
        return original(self, **kwargs)

    monkeypatch.setattr(da.Array, "compute", compute)
    lab = _blob_labels((64, 64), n_labels=20)
    ref = compute_label_chunk_stats(lab, ("y", "x")).per_label()
    for merge in (False, True):
        layers.clear()
        stats = compute_label_chunk_stats(da.from_array(lab, chunks=4), ("y", "x"), merge_small_chunks=merge)
        assert layers and max(layers) <= 3  # input, (merge-rechunk), map_blocks
        assert stats.n_chunks == (1 if merge else 256)  # merging small chunks into tasks of ~1M pixels
        pd.testing.assert_frame_equal(stats.per_label(), ref)


def test_workspace_is_bounded_for_short_runs():
    # every pixel its own run: the per-run temporaries must not scale with the chunk
    import tracemalloc

    from spatialdata._core._labels_chunk_stats import _block_stats

    block = RNG.integers(0, 200, (2048, 2048)).astype(np.uint8)  # 4 MB, ~4M runs
    pos = [np.arange(s, dtype=np.int64) for s in block.shape]
    tracemalloc.start()
    _block_stats(block, pos, second_moments=True, bbox=True)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert peak < 80e6  # was ~600 MB with whole-chunk run arrays


def test_second_moments_do_not_overflow_for_huge_labels():
    # a 80 000 x 80 000 background in four 40 000^2 chunks (built from closed-form sums, nothing allocated)
    from spatialdata._core._labels_chunk_stats import LabelChunkStats

    w = 40_000
    s1 = w * w * (w - 1) // 2  # Σu over a w x w chunk
    s2 = w * (w - 1) * w * (2 * w - 1) // 6  # Σu²
    sxy = (w * (w - 1) // 2) ** 2  # Σu·v
    stats = LabelChunkStats(
        dims=("y", "x"),
        chunks=((w, w), (w, w)),
        chunk_offsets=np.arange(5),
        label=np.zeros(4, np.uint32),
        count=np.full(4, w * w, np.int64),
        sum=np.full((4, 2), s1, np.int64),
        sum2=np.tile(np.array([s2, sxy, s2], np.int64), (4, 1)),
        bbox_min=np.zeros((4, 2), np.int64),
        bbox_max=np.full((4, 2), w, np.int64),
    )
    row = stats.per_label().loc[0]
    n = 2 * w
    assert row["count"] == n * n
    assert row["centroid_x"] == pytest.approx(n / 2)
    assert row["cov_x_x"] == pytest.approx((n * n - 1) / 12, rel=1e-12)
    assert row["cov_y_x"] == pytest.approx(0, abs=1e-3)


def test_chunks_too_large_for_int64_moments_are_split(monkeypatch):
    import spatialdata._core._labels_chunk_stats as m

    monkeypatch.setattr(m, "_INT64_MOMENT_LIMIT", 1000)
    lab = _blob_labels((30, 40), n_labels=5)
    stats = compute_label_chunk_stats(da.from_array(lab, chunks=-1), ("y", "x"))
    assert stats.n_chunks > 1
    ref = compute_label_chunk_stats(da.from_array(lab, chunks=(7, 9)), ("y", "x")).per_label()
    pd.testing.assert_frame_equal(stats.per_label(), ref)


def test_stats_compare_by_identity():
    stats = compute_label_chunk_stats(np.zeros((2, 2), np.uint8), ("y", "x"))
    assert stats == stats and stats != compute_label_chunk_stats(np.zeros((2, 2), np.uint8), ("y", "x"))
