"""Per-chunk statistics of labels: pixel counts, coordinate sums, second-order sums and bounding boxes.

For every chunk of a (dask-backed) labels array, one row per label value present in that chunk is computed, in a
single pass over the chunks. All statistics are additive over chunks, so per-label totals (centroids, areas/volumes,
covariances, bounding boxes) follow by grouping the rows by label, without reading the pixels again. Because the
moments are sums of positions, centroids and sizes can be mapped exactly into any coordinate system reached by an
affine transformation (centroid = T(mean), size = count * |det A|, covariance = A Σ Aᵀ).

Conventions
-----------
- Positions are along the array's dimensions in array order (e.g. ``("y", "x")``), either
  - in the *index* frame (``positions="index"``): pixel ``i`` spans ``[i, i + 1)``, its centre is ``i + 0.5``. Sums are
    over chunk-local integer indices ``u = i - chunk_origin`` and are exact integers; or
  - at given *coordinate values* (``positions="coords"``), e.g. irregularly spaced coordinates: pixel ``i`` sits at
    ``coords[i]``. Sums are float, over ``coords[i] - coords[chunk_origin]``.
- ``bbox_min`` / ``bbox_max`` are chunk-local, half-open (``[min, max)``) integer indices in both cases.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Sequence
from dataclasses import dataclass
from functools import partial
from typing import Any, Literal

import dask.array as da
import numpy as np
import pandas as pd
import xarray as xr

__all__ = ["LabelChunkStats", "compute_label_chunk_stats", "labels_coordinate_values", "regular_grid"]

# Chunks whose label values span at most this many times the number of runs are densified with ``np.bincount``
# (O(n)); others fall back to a sort (``np.unique``).
_DENSE_RANGE_FACTOR = 4
# Runs per slab: a chunk is processed in slabs of whole rows with about this many runs, which bounds the per-run
# temporaries (about 200 bytes per run) independently of the chunk size.
_SLAB_RUNS = 1 << 18
# Chunks smaller than this (on average, in pixels) are merged into larger tasks: per-task overhead dominates otherwise.
_MIN_TASK_PIXELS = 1 << 20
# Largest number of pixels times squared extent of a chunk for which the integer second-order sums fit in int64.
_INT64_MOMENT_LIMIT = 1 << 62


def _pairs(ndim: int) -> list[tuple[int, int]]:
    """Index pairs ``(a, b)`` with ``a <= b``, the order in which second-order sums are stored."""
    return list(itertools.combinations_with_replacement(range(ndim), 2))


@dataclass(frozen=True, eq=False)
class LabelChunkStats:
    """Per-chunk, per-label statistics of a labels array, stored chunk-major in CSR layout.

    Rows ``chunk_offsets[k]:chunk_offsets[k + 1]`` belong to the ``k``-th chunk in C order of the chunk grid.
    """

    dims: tuple[str, ...]
    """Array dimensions, in array order; all positional columns follow this order."""
    chunks: tuple[tuple[int, ...], ...]
    """Chunk sizes along each dimension (dask convention)."""
    chunk_offsets: np.ndarray
    """``(n_chunks + 1,)`` row range of each chunk."""
    label: np.ndarray
    """``(n_rows,)`` label value."""
    count: np.ndarray
    """``(n_rows,)`` number of pixels (voxels) of the label in the chunk."""
    sum: np.ndarray
    """``(n_rows, ndim)`` sums of chunk-local positions (int64 for ``positions="index"``, else float64)."""
    sum2: np.ndarray | None
    """``(n_rows, ndim * (ndim + 1) / 2)`` sums of products of chunk-local positions, pairs ``(a, b)``, ``a <= b``,
    in :func:`itertools.combinations_with_replacement` order (2D ``(y, x)``: ``yy, yx, xx``)."""
    bbox_min: np.ndarray | None
    """``(n_rows, ndim)`` chunk-local minimum index of the label (inclusive)."""
    bbox_max: np.ndarray | None
    """``(n_rows, ndim)`` chunk-local maximum index of the label (exclusive)."""
    positions: Literal["index", "coords"] = "index"
    """Frame of the positions (see the module docstring)."""
    chunk_origin_positions: np.ndarray | None = None
    """``(n_chunks, ndim)`` position of each chunk's first pixel, for ``positions="coords"``."""

    @property
    def ndim(self) -> int:
        return len(self.dims)

    @property
    def n_chunks(self) -> int:
        return len(self.chunk_offsets) - 1

    def chunk_origins(self) -> np.ndarray:
        """``(n_chunks, ndim)`` global index of the first pixel of each chunk, in C order of the chunk grid."""
        starts = [np.concatenate([[0], np.cumsum(c)[:-1]]).astype(np.int64) for c in self.chunks]
        grid = np.meshgrid(*starts, indexing="ij")
        return np.stack([g.ravel() for g in grid], axis=1).astype(np.int64)

    def per_label(self, return_background: bool = True) -> pd.DataFrame:
        """Aggregate the rows into one row per label.

        Parameters
        ----------
        return_background
            Whether to keep the row of label ``0``.

        Returns
        -------
        A DataFrame indexed by label value (sorted) with the columns

        - ``count``: number of pixels (voxels);
        - ``centroid_<dim>``: mean position (index frame: pixel ``i`` spans ``[i, i + 1)``; or coordinate values);
        - ``cov_<dim_a>_<dim_b>``: population covariance of the pixel positions (if second-order sums were computed);
        - ``bbox_min_<dim>`` / ``bbox_max_<dim>``: global half-open index bounding box (if computed).
        """
        n_rows = len(self.label)
        # work in label-sorted row order, one column at a time, to keep the temporaries at a few arrays of n_rows
        order = np.argsort(self.label, kind="stable")
        label_sorted = self.label[order]
        starts = np.flatnonzero(np.r_[True, label_sorted[1:] != label_sorted[:-1]]) if n_rows else np.zeros(0, int)
        sizes = np.diff(np.r_[starts, n_rows])
        labels = label_sorted[starts]
        del label_sorted
        chunk_of_row = np.searchsorted(self.chunk_offsets, order, side="right") - 1

        def reduce(x: np.ndarray, ufunc: np.ufunc = np.add) -> np.ndarray:
            """Reduce rows that are already in sorted order per label."""
            if not n_rows:
                return x[:0]
            out: np.ndarray = ufunc.reduceat(x, starts, axis=0)
            return out

        count_sorted = self.count[order].astype(np.int64)
        count = reduce(count_sorted)
        n_s = count_sorted.astype(np.float64)
        del count_sorted
        if self.positions == "index":
            origin_positions = self.chunk_origins().astype(np.float64)
        else:
            assert self.chunk_origin_positions is not None
            origin_positions = self.chunk_origin_positions

        data: dict[str, np.ndarray] = {"count": count}
        shift = 0.5 if self.positions == "index" else 0.0
        # per axis: the row means relative to a reference point per label (its smallest chunk origin), so that the
        # moments stay well conditioned for small labels far from the origin
        mean_rel_rows: list[np.ndarray] = []
        mean_rel: list[np.ndarray] = []
        for j, dim in enumerate(self.dims):
            origin = origin_positions[chunk_of_row, j]
            ref = reduce(origin, np.minimum)
            rel = origin - np.repeat(ref, sizes)
            del origin
            rel += self.sum[order, j].astype(np.float64) / n_s
            mean = reduce(rel * n_s) / count
            data[f"centroid_{dim}"] = ref + mean + shift
            if self.sum2 is not None:
                mean_rel_rows.append(rel)
                mean_rel.append(mean)
            del rel

        if self.sum2 is not None:
            # Chan et al.'s pairwise combination of central moments, in float64: no int64 overflow for huge labels
            for k, (a, b) in enumerate(_pairs(self.ndim)):
                s_a = self.sum[order, a].astype(np.float64)
                s_b = self.sum[order, b].astype(np.float64)
                m2_rows = self.sum2[order, k].astype(np.float64) - s_a * s_b / n_s
                del s_a, s_b
                dev_a = mean_rel_rows[a] - np.repeat(mean_rel[a], sizes)
                dev_b = mean_rel_rows[b] - np.repeat(mean_rel[b], sizes)
                m2_rows += n_s * dev_a * dev_b
                del dev_a, dev_b
                data[f"cov_{self.dims[a]}_{self.dims[b]}"] = reduce(m2_rows) / count
                del m2_rows

        if self.bbox_min is not None and self.bbox_max is not None:
            index_origins = self.chunk_origins()
            for name, local, ufunc in (("min", self.bbox_min, np.minimum), ("max", self.bbox_max, np.maximum)):
                for j, dim in enumerate(self.dims):
                    data[f"bbox_{name}_{dim}"] = reduce(index_origins[chunk_of_row, j] + local[order, j], ufunc)

        df = pd.DataFrame(data, index=pd.Index(labels, name="label"))
        if not return_background:
            df = df[df.index != 0]
        return df


def _densify(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Map label values to dense ids ``0..k-1`` (sorted by value). Returns ``(labels, ids)``."""
    if values.size == 0:
        return values[:0], np.zeros(0, dtype=np.intp)
    if values.dtype.kind not in "biu":  # e.g. float labels
        labels, ids = np.unique(values, return_inverse=True)
        return labels, ids.ravel()
    # widen first: bools cannot be subtracted, and small signed types can overflow in ``values - vmin``
    wide = values.astype(np.uint64 if values.dtype.kind == "u" else np.int64, copy=False)
    vmin = wide.min()
    value_range = int(wide.max()) - int(vmin) + 1
    if value_range <= _DENSE_RANGE_FACTOR * values.size:
        shifted = (wide - vmin).astype(np.intp, copy=False)
        present = np.flatnonzero(np.bincount(shifted, minlength=value_range))
        lut = np.empty(value_range, dtype=np.intp)
        lut[present] = np.arange(len(present))
        # add in the (widened) label dtype: intp + uint64 would go through float64 and lose ids >= 2**53
        return (present.astype(wide.dtype) + vmin).astype(values.dtype), lut[shifted]
    labels, ids = np.unique(values, return_inverse=True)
    return labels, ids.ravel()


def _group(labels: np.ndarray, parts: dict[str, np.ndarray], minmax: dict[str, np.ufunc]) -> dict[str, np.ndarray]:
    """Sum (or min/max) the rows of ``parts`` per label value."""
    uniq, ids = _densify(labels)
    order = np.argsort(ids, kind="stable")
    ids_sorted = ids[order]
    group_starts = np.flatnonzero(np.r_[True, ids_sorted[1:] != ids_sorted[:-1]])
    out = {"label": uniq}
    for key, x in parts.items():
        out[key] = minmax.get(key, np.add).reduceat(x[order], group_starts, axis=0)
    return out


def _slab_stats(
    rows: np.ndarray,
    change: np.ndarray,
    row0: int,
    lead_shape: tuple[int, ...],
    pos: list[np.ndarray],
    cum: np.ndarray,
    cum2: np.ndarray,
    second_moments: bool,
    bbox: bool,
) -> dict[str, np.ndarray]:
    """Statistics of the rows ``rows`` (2D, rows of the chunk starting at row ``row0``), grouped by label.

    ``change`` marks the first pixel of each run in ``rows``.
    """
    width = rows.shape[1]
    ndim = len(lead_shape) + 1
    starts = np.flatnonzero(change).astype(np.int64)
    values = rows.ravel()[starts]
    row = starts // width
    x0 = starts - row * width
    del starts
    # exclusive end of each run; runs never cross rows because every row starts a new run
    x1 = np.empty_like(x0)
    x1[:-1] = np.where(row[1:] == row[:-1], x0[1:], width)
    x1[-1] = width
    length = x1 - x0
    lead = np.stack(np.unravel_index(row + row0, lead_shape), axis=1) if ndim > 1 else np.zeros((len(row), 0), int)
    del row
    lead_pos = [pos[a][lead[:, a]] for a in range(ndim - 1)]
    sum_last = cum[x1] - cum[x0]  # Σ of the last axis' positions over the run
    parts = {
        "count": length,
        "sum": np.stack([p * length for p in lead_pos] + [sum_last], axis=1),
    }
    if second_moments:
        last = ndim - 1
        sum_last2 = cum2[x1] - cum2[x0]
        cols = []
        for a, b in _pairs(ndim):
            if b == last:
                cols.append(sum_last2 if a == last else lead_pos[a] * sum_last)
            else:
                cols.append(lead_pos[a] * lead_pos[b] * length)
        parts["sum2"] = np.stack(cols, axis=1)
    minmax: dict[str, np.ufunc] = {}
    if bbox:
        parts["bbox_min"] = np.concatenate([lead, x0[:, None]], axis=1)
        parts["bbox_max"] = np.concatenate([lead + 1, x1[:, None]], axis=1)
        minmax = {"bbox_min": np.minimum, "bbox_max": np.maximum}
    return _group(values, parts, minmax)


def _block_stats(block: np.ndarray, pos: list[np.ndarray], second_moments: bool, bbox: bool) -> dict[str, np.ndarray]:
    """Statistics of one chunk (see :class:`LabelChunkStats`).

    ``pos[a]`` holds the chunk-local position of each index along axis ``a`` (``arange`` in the index frame). The chunk
    is run-length encoded along its last axis; the statistics are computed per run in closed form (prefix sums of
    the positions) and summed per label. Only the run detection touches every pixel, so segmentation-like labels
    (long runs) are cheap; the result is exact for any input. Rows are processed in slabs of about
    ``_SLAB_RUNS`` runs to bound the temporaries.
    """
    block = np.asarray(block)
    width = block.shape[-1]
    rows = block.reshape(-1, width)
    last = pos[-1]
    cum = np.concatenate([np.zeros(1, last.dtype), np.cumsum(last)])
    cum2 = np.concatenate([np.zeros(1, last.dtype), np.cumsum(last * last)])
    change = np.empty(rows.shape, dtype=bool)
    change[:, 0] = True
    np.not_equal(rows[:, 1:], rows[:, :-1], out=change[:, 1:])
    # slabs of whole rows with at most about _SLAB_RUNS runs each: few slabs for segmentation-like labels, many
    # (bounding the per-run temporaries) when runs are short
    runs_before = np.concatenate([[0], np.cumsum(change.sum(axis=1, dtype=np.int64))])
    cuts = np.unique(np.searchsorted(runs_before, np.arange(0, runs_before[-1], _SLAB_RUNS), side="right") - 1)
    bounds = [*cuts.tolist(), rows.shape[0]]
    slabs = [
        _slab_stats(rows[r0:r1], change[r0:r1], r0, block.shape[:-1], pos, cum, cum2, second_moments, bbox)
        for r0, r1 in zip(bounds[:-1], bounds[1:], strict=True)
        if r1 > r0
    ]
    del change
    if len(slabs) == 1:
        return slabs[0]
    keys = [k for k in slabs[0] if k != "label"]
    merged = {k: np.concatenate([s[k] for s in slabs], axis=0) for k in keys}
    return _group(np.concatenate([s["label"] for s in slabs]), merged, {"bbox_min": np.minimum, "bbox_max": np.maximum})


def _empty_block_stats(
    dtype: np.dtype, ndim: int, sum_dtype: type, second_moments: bool, bbox: bool
) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {
        "label": np.zeros(0, dtype=dtype),
        "count": np.zeros(0, np.int64),
        "sum": np.zeros((0, ndim), sum_dtype),
    }
    if second_moments:
        out["sum2"] = np.zeros((0, len(_pairs(ndim))), sum_dtype)
    if bbox:
        out["bbox_min"] = out["bbox_max"] = np.zeros((0, ndim), np.int64)
    return out


def _block_task(
    block: np.ndarray,
    coords: list[np.ndarray] | None,
    second_moments: bool,
    bbox: bool,
    block_info: dict[Any, Any] | None = None,
) -> np.ndarray:
    """``map_blocks`` kernel: the statistics of one chunk, wrapped in a one-element object array."""
    assert block_info is not None
    location = block_info[0]["array-location"]
    if coords is None:
        pos = [np.arange(stop - start, dtype=np.int64) for start, stop in location]
    else:
        pos = [c[start:stop] - c[start] for c, (start, stop) in zip(coords, location, strict=True)]
    if block.size == 0:
        result = _empty_block_stats(block.dtype, block.ndim, pos[0].dtype.type, second_moments, bbox)
    else:
        result = _block_stats(block, pos, second_moments, bbox)
    out = np.empty((1,) * block.ndim, dtype=object)
    out[(0,) * block.ndim] = result
    return out


def compute_label_chunk_stats(
    data: da.Array | np.ndarray,
    dims: tuple[str, ...] | list[str],
    second_moments: bool = True,
    bbox: bool = True,
    coords: Sequence[np.ndarray] | None = None,
    merge_small_chunks: bool = True,
) -> LabelChunkStats:
    """Compute :class:`LabelChunkStats` for a labels array in one pass over its chunks.

    Parameters
    ----------
    data
        The labels array (dask or numpy). A numpy array is split into dask's default chunks.
    dims
        The array's dimension names, in array order.
    second_moments
        Whether to compute second-order sums (for covariances / ellipse fits).
    bbox
        Whether to compute per-chunk bounding boxes.
    coords
        Optional coordinate values per dimension (one 1D array per dimension, in array order). If given, positions
        are these values (``positions="coords"``) instead of pixel indices, e.g. for irregularly spaced coordinates.
    merge_small_chunks
        Whether to merge neighbouring chunks into tasks of about a million pixels when the chunks are smaller than
        that on average. The rows then belong to the merged chunks (see :attr:`LabelChunkStats.chunks`).

    Returns
    -------
    The per-chunk statistics.

    Notes
    -----
    Runs on the active dask scheduler as a single ``map_blocks``; each task reads one chunk and returns one row per
    label present in it. Besides the chunk, a task needs a workspace for the runs of one slab of rows (at most about
    50 MB, reached when every pixel is its own run) plus a few hundred bytes per returned row. So memory stays near
    the chunk size for segmentation-like labels, but grows with the number of distinct labels per chunk, up to
    about 75 times a uint32 chunk when every pixel has its own label. Chunks so large that the integer second-order
    sums could overflow int64 are split first; chunks much smaller than a million pixels are merged into larger
    tasks (``merge_small_chunks``).
    """
    dims = tuple(str(d) for d in dims)
    darr = data if isinstance(data, da.Array) else da.from_array(np.asarray(data))
    if darr.ndim != len(dims):
        raise ValueError(f"Expected {darr.ndim} dimension names, got {dims}.")
    ndim = darr.ndim
    if ndim == 0:
        raise ValueError("Labels must have at least one dimension.")
    if merge_small_chunks and darr.size and darr.size / _n_chunks(darr) < _MIN_TASK_PIXELS / 4:
        darr = darr.rechunk(_merged_chunks(darr.chunks, _MIN_TASK_PIXELS))
    if coords is not None:
        coords = [np.asarray(c, dtype=np.float64) for c in coords]
        if [len(c) for c in coords] != list(darr.shape):
            raise ValueError("`coords` must hold one coordinate value per pixel along each dimension.")
    elif second_moments and darr.size:
        largest = [max(c) for c in darr.chunks]  # an upper bound for every chunk
        if math.prod(largest) * max(largest) ** 2 >= _INT64_MOMENT_LIMIT:
            edge = int(_INT64_MOMENT_LIMIT ** (1 / (ndim + 2)))  # n_pixels * extent**2 <= edge**(ndim + 2)
            darr = darr.rechunk(dict.fromkeys(range(ndim), max(edge, 1)))
    sum_dtype = np.int64 if coords is None else np.float64

    if darr.size == 0:
        results = [
            _empty_block_stats(darr.dtype, ndim, sum_dtype, second_moments, bbox) for _ in range(_n_chunks(darr))
        ]
    else:
        stats = da.map_blocks(
            partial(_block_task, coords=coords, second_moments=second_moments, bbox=bbox),
            darr,
            dtype=object,
            chunks=tuple((1,) * len(c) for c in darr.chunks),
            meta=np.empty((0,) * ndim, dtype=object),
        )
        results = list(stats.compute().ravel())

    sizes = np.array([len(r["label"]) for r in results], dtype=np.int64)
    offsets = np.concatenate([[0], np.cumsum(sizes)]).astype(np.int64)

    def cat(key: str, width: int | None, dtype: Any) -> np.ndarray:
        if not results:
            return np.zeros((0,) if width is None else (0, width), dtype=dtype)
        return np.concatenate([r[key] for r in results], axis=0).astype(dtype, copy=False)

    chunks = tuple(tuple(int(s) for s in c) for c in darr.chunks)
    origin_positions = None
    if coords is not None:
        starts = [np.concatenate([[0], np.cumsum(c)[:-1]]).astype(int) for c in chunks]
        grid = np.meshgrid(
            *[c[s] if len(c) else s.astype(float) for c, s in zip(coords, starts, strict=True)], indexing="ij"
        )
        origin_positions = np.stack([g.ravel() for g in grid], axis=1).astype(np.float64)
    return LabelChunkStats(
        dims=dims,
        chunks=chunks,
        chunk_offsets=offsets,
        label=cat("label", None, darr.dtype),
        count=cat("count", None, np.int64),
        sum=cat("sum", ndim, sum_dtype),
        sum2=cat("sum2", len(_pairs(ndim)), sum_dtype) if second_moments else None,
        bbox_min=cat("bbox_min", ndim, np.int64) if bbox else None,
        bbox_max=cat("bbox_max", ndim, np.int64) if bbox else None,
        positions="index" if coords is None else "coords",
        chunk_origin_positions=origin_positions,
    )


def _merged_chunks(chunks: tuple[tuple[int, ...], ...], target_pixels: int) -> tuple[tuple[int, ...], ...]:
    """Merge runs of neighbouring chunks along each axis (never split one) to reach about ``target_pixels``."""
    edge = target_pixels ** (1 / len(chunks))
    merged = []
    for sizes in chunks:
        out: list[int] = []
        acc = 0
        for size in sizes:
            acc += size
            if acc >= edge:
                out.append(acc)
                acc = 0
        if acc:
            out.append(acc)
        merged.append(tuple(out))
    return tuple(merged)


def _n_chunks(darr: da.Array) -> int:
    return int(np.prod([len(c) for c in darr.chunks]))


def labels_coordinate_values(xdata: xr.DataArray) -> list[np.ndarray]:
    """Coordinate values of each pixel of ``xdata`` along each dimension (array order), as float64.

    Along a dimension without coordinate values, pixel ``i`` is at the index ``i`` (as before chunk-wise statistics).
    """
    return [
        xdata[dim].to_numpy().astype(np.float64)
        if dim in xdata.coords
        else np.arange(xdata.sizes[dim], dtype=np.float64)
        for dim in xdata.dims
    ]


def regular_grid(values: Sequence[np.ndarray]) -> tuple[np.ndarray, np.ndarray] | None:
    """``(offset, step)`` per dimension if pixel ``i`` sits at ``offset + step * i`` (to within 1e-9 pixel), else None.

    Coordinates that are not such a grid (e.g. after a fancy ``isel``, or rounded to float32) are then handled by
    summing the actual coordinate values (``compute_label_chunk_stats(..., coords=values)``).
    """
    offsets, steps = [], []
    for v in values:
        n = len(v)
        if n == 0:
            offsets.append(0.5)
            steps.append(1.0)
            continue
        step = float(v[-1] - v[0]) / (n - 1) if n > 1 else 1.0
        if n > 1 and (step == 0 or not np.all(np.abs(v - (v[0] + step * np.arange(n))) <= 1e-9 * abs(step))):
            return None
        offsets.append(float(v[0]))
        steps.append(step)
    return np.array(offsets), np.array(steps)
