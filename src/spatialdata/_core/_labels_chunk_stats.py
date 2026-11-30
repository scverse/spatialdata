"""Per-chunk statistics of labels: pixel counts, coordinate sums, second-order sums and bounding boxes.

For every chunk of a (dask-backed) labels array, one row per label value present in that chunk is computed, in a
single pass that holds only one chunk per worker in memory. All statistics are additive over chunks, so per-label
totals (centroids, areas/volumes, covariances, bounding boxes) follow by grouping the rows by label, without reading
the pixels again. Because the moments are exact sums of pixel indices, centroids and sizes can be mapped exactly into
any coordinate system reached by an affine transformation (centroid = T(mean), size = count * |det A|,
covariance = A Σ Aᵀ).

Conventions
-----------
- Positions are in the intrinsic *index* frame of the array, along its dimensions in array order (e.g. ``("y", "x")``).
- Pixel ``i`` spans ``[i, i + 1)``; its centre is ``i + 0.5`` (the convention used by ``get_centroids``).
- Within a chunk, sums are over *chunk-local* integer indices ``u = i - chunk_origin`` and stored as exact integers;
  ``bbox_min`` / ``bbox_max`` are chunk-local, half-open (``[min, max)``).
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass

import dask.array as da
import numpy as np
import pandas as pd
from dask.base import compute as dask_compute
from dask.delayed import delayed

__all__ = ["LabelChunkStats", "compute_label_chunk_stats"]

# Chunks whose label values span at most this many times the chunk size are densified with ``np.bincount`` (O(n));
# others fall back to a sort (``np.unique``).
_DENSE_RANGE_FACTOR = 4


def _pairs(ndim: int) -> list[tuple[int, int]]:
    """Index pairs ``(a, b)`` with ``a <= b``, the order in which second-order sums are stored."""
    return list(itertools.combinations_with_replacement(range(ndim), 2))


@dataclass(frozen=True)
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
    """``(n_rows, ndim)`` sums of chunk-local pixel indices."""
    sum2: np.ndarray | None
    """``(n_rows, ndim * (ndim + 1) / 2)`` sums of products of chunk-local indices, pairs ``(a, b)``, ``a <= b``,
    in :func:`itertools.combinations_with_replacement` order (2D ``(y, x)``: ``yy, yx, xx``)."""
    bbox_min: np.ndarray | None
    """``(n_rows, ndim)`` chunk-local minimum index of the label (inclusive)."""
    bbox_max: np.ndarray | None
    """``(n_rows, ndim)`` chunk-local maximum index of the label (exclusive)."""

    @property
    def ndim(self) -> int:
        return len(self.dims)

    @property
    def n_chunks(self) -> int:
        return len(self.chunk_offsets) - 1

    def chunk_origins(self) -> np.ndarray:
        """``(n_chunks, ndim)`` global index of the first pixel of each chunk, in C order of the chunk grid."""
        starts = [np.concatenate([[0], np.cumsum(c)[:-1]]) for c in self.chunks]
        grid = np.meshgrid(*starts, indexing="ij")
        return np.stack([g.ravel() for g in grid], axis=1).astype(np.int64)

    def row_origins(self) -> np.ndarray:
        """``(n_rows, ndim)`` global index of the origin of the chunk each row belongs to."""
        return np.repeat(self.chunk_origins(), np.diff(self.chunk_offsets), axis=0)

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
        - ``centroid_<dim>``: centroid in the intrinsic index frame (pixel ``i`` spans ``[i, i + 1)``);
        - ``cov_<dim_a>_<dim_b>``: population covariance of the pixel centres (if second-order sums were computed);
        - ``bbox_min_<dim>`` / ``bbox_max_<dim>``: global half-open bounding box (if bounding boxes were computed).
        """
        order = np.argsort(self.label, kind="stable")
        label_sorted = self.label[order]
        starts = np.flatnonzero(np.r_[True, label_sorted[1:] != label_sorted[:-1]]) if len(order) else np.array([], int)
        labels = label_sorted[starts]
        origins = self.row_origins()[order]
        count_rows = self.count[order]
        count = np.add.reduceat(count_rows, starts) if len(order) else count_rows

        # reference point per label (in global index space), to keep the moments small and exact in int64
        local_min = self.bbox_min[order] if self.bbox_min is not None else np.zeros_like(origins)
        ref = np.minimum.reduceat(origins + local_min, starts, axis=0) if len(order) else origins
        ref_rows = np.repeat(ref, np.diff(np.r_[starts, len(order)]), axis=0)
        d = origins - ref_rows  # shift of each row's chunk-local frame w.r.t. the label's reference point
        sum_rows = self.sum[order] + d * count_rows[:, None]  # Σ (u + d)
        s1 = np.add.reduceat(sum_rows, starts, axis=0) if len(order) else sum_rows

        data: dict[str, np.ndarray] = {"count": count}
        mean_rel = s1 / count[:, None]  # mean index relative to ref
        for j, dim in enumerate(self.dims):
            data[f"centroid_{dim}"] = ref[:, j] + mean_rel[:, j] + 0.5

        if self.sum2 is not None:
            sum2_rows = self.sum2[order].copy()
            local_sum = self.sum[order]
            for k, (a, b) in enumerate(_pairs(self.ndim)):
                # Σ (u_a + d_a)(u_b + d_b) = Σ u_a u_b + d_a Σ u_b + d_b Σ u_a + n d_a d_b
                sum2_rows[:, k] += (
                    d[:, a] * local_sum[:, b] + d[:, b] * local_sum[:, a] + count_rows * d[:, a] * d[:, b]
                )
            s2 = np.add.reduceat(sum2_rows, starts, axis=0) if len(order) else sum2_rows
            for k, (a, b) in enumerate(_pairs(self.ndim)):
                cov = s2[:, k] / count - mean_rel[:, a] * mean_rel[:, b]
                data[f"cov_{self.dims[a]}_{self.dims[b]}"] = cov

        if self.bbox_min is not None and self.bbox_max is not None:
            gmin = np.minimum.reduceat(origins + self.bbox_min[order], starts, axis=0) if len(order) else origins
            gmax = np.maximum.reduceat(origins + self.bbox_max[order], starts, axis=0) if len(order) else origins
            for j, dim in enumerate(self.dims):
                data[f"bbox_min_{dim}"] = gmin[:, j]
            for j, dim in enumerate(self.dims):
                data[f"bbox_max_{dim}"] = gmax[:, j]

        df = pd.DataFrame(data, index=pd.Index(labels, name="label"))
        if not return_background and len(df) and df.index[0] == 0:
            df = df.iloc[1:]
        return df


def _densify(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Map label values to dense ids ``0..k-1`` (sorted by value). Returns ``(labels, ids)``."""
    if values.size == 0:
        return values[:0], np.zeros(0, dtype=np.intp)
    vmin = values.min()
    vmax = values.max()
    value_range = int(vmax) - int(vmin) + 1
    if value_range <= _DENSE_RANGE_FACTOR * values.size:
        shifted = (values - vmin).astype(np.intp, copy=False)
        present = np.flatnonzero(np.bincount(shifted, minlength=value_range))
        lut = np.empty(value_range, dtype=np.intp)
        lut[present] = np.arange(len(present))
        return (present + vmin).astype(values.dtype), lut[shifted]
    labels, ids = np.unique(values, return_inverse=True)
    return labels, ids.ravel()


def _sum_squares_below(n: np.ndarray) -> np.ndarray:
    """``sum(i**2 for i in range(n))`` for each element of ``n`` (int64)."""
    out: np.ndarray = (n - 1) * n * (2 * n - 1) // 6
    return out


def _block_stats(block: np.ndarray, second_moments: bool, bbox: bool) -> dict[str, np.ndarray]:
    """Statistics of one chunk (see :class:`LabelChunkStats`).

    The chunk is run-length encoded along its last axis; all statistics are then computed per run in closed form and
    summed per label in exact integer arithmetic. Only the run detection touches every pixel, so segmentation-like
    labels (long runs) are cheap; the result is exact for any input.
    """
    block = np.asarray(block)
    ndim = block.ndim
    if block.size == 0:
        empty = np.zeros((0, ndim), dtype=np.int64)
        out = {"label": block.ravel(), "count": np.zeros(0, np.int64), "sum": empty}
        if second_moments:
            out["sum2"] = np.zeros((0, len(_pairs(ndim))), dtype=np.int64)
        if bbox:
            out["bbox_min"] = out["bbox_max"] = empty
        return out
    width = block.shape[-1]
    rows = block.reshape(-1, width)

    change = np.empty(rows.shape, dtype=bool)
    change[:, 0] = True
    np.not_equal(rows[:, 1:], rows[:, :-1], out=change[:, 1:])
    starts = np.flatnonzero(change).astype(np.int64)
    del change
    values = rows.ravel()[starts]
    row = starts // width
    x0 = starts - row * width
    # exclusive end of each run; runs never cross rows because every row starts a new run
    x1 = np.empty_like(x0)
    x1[:-1] = np.where(row[1:] == row[:-1], x0[1:], width)
    x1[-1] = width
    length = x1 - x0
    # index of each run's row along the leading axes
    lead = np.stack(np.unravel_index(row, block.shape[:-1]), axis=1).astype(np.int64)

    labels, ids = _densify(values)
    order = np.argsort(ids, kind="stable")
    ids_sorted = ids[order]
    group_starts = np.flatnonzero(np.r_[True, ids_sorted[1:] != ids_sorted[:-1]])

    def per_label(x: np.ndarray, ufunc: np.ufunc = np.add) -> np.ndarray:
        reduced: np.ndarray = ufunc.reduceat(x[order], group_starts, axis=0)
        return reduced

    sum_x = length * (x0 + x1 - 1) // 2  # Σ i over [x0, x1); the product is always even
    run_sums = np.concatenate([lead * length[:, None], sum_x[:, None]], axis=1)
    out = {"label": labels, "count": per_label(length), "sum": per_label(run_sums)}

    if second_moments:
        sum_xx = _sum_squares_below(x1) - _sum_squares_below(x0)
        last = ndim - 1
        cols = [
            (sum_xx if a == last else lead[:, a] * sum_x) if b == last else lead[:, a] * lead[:, b] * length
            for a, b in _pairs(ndim)
        ]
        out["sum2"] = per_label(np.stack(cols, axis=1))

    if bbox:
        out["bbox_min"] = per_label(np.concatenate([lead, x0[:, None]], axis=1), np.minimum)
        out["bbox_max"] = per_label(np.concatenate([lead + 1, x1[:, None]], axis=1), np.maximum)
    return out


def compute_label_chunk_stats(
    data: da.Array | np.ndarray,
    dims: tuple[str, ...] | list[str],
    second_moments: bool = True,
    bbox: bool = True,
) -> LabelChunkStats:
    """Compute :class:`LabelChunkStats` for a labels array in one pass over its chunks.

    Parameters
    ----------
    data
        The labels array (dask or numpy). A numpy array is treated as a single chunk.
    dims
        The array's dimension names, in array order.
    second_moments
        Whether to compute second-order sums (for covariances / ellipse fits).
    bbox
        Whether to compute per-chunk bounding boxes.

    Returns
    -------
    The per-chunk statistics.

    Notes
    -----
    Runs on the active dask scheduler; each task reads one chunk and returns a few small arrays, so peak memory is
    about one chunk (plus a few chunk-sized temporaries) per worker. Second-order sums are exact as long as
    ``n_pixels_per_chunk * max_chunk_extent**2 < 2**53`` (e.g. chunks up to 8192 x 8192 in 2D).
    """
    dims = tuple(str(d) for d in dims)
    darr = data if isinstance(data, da.Array) else da.from_array(np.asarray(data), chunks=-1)
    if darr.ndim != len(dims):
        raise ValueError(f"Expected {darr.ndim} dimension names, got {dims}.")
    blocks = darr.to_delayed().ravel()
    tasks = [delayed(_block_stats)(b, second_moments, bbox) for b in blocks]
    results = dask_compute(*tasks)

    ndim = darr.ndim
    sizes = np.array([len(r["label"]) for r in results], dtype=np.int64)
    offsets = np.concatenate([[0], np.cumsum(sizes)])

    def cat(key: str, width: int | None) -> np.ndarray:
        if not results:
            return np.zeros((0,) if width is None else (0, width), dtype=np.int64)
        return np.concatenate([r[key] for r in results], axis=0)

    return LabelChunkStats(
        dims=dims,
        chunks=tuple(tuple(int(s) for s in c) for c in darr.chunks),
        chunk_offsets=offsets,
        label=cat("label", None).astype(darr.dtype, copy=False),
        count=cat("count", None),
        sum=cat("sum", ndim),
        sum2=cat("sum2", len(_pairs(ndim))) if second_moments else None,
        bbox_min=cat("bbox_min", ndim) if bbox else None,
        bbox_max=cat("bbox_max", ndim) if bbox else None,
    )
