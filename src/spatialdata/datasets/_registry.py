"""Downloaded datasets: entries of the shipped ``datasets.yaml`` registry, fetched with ``scverse_misc``."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from spatialdata._core.spatialdata import SpatialData

__all__ = ["cells"]


def _shipped_registry() -> tuple[str | None, dict[str, Any]]:
    """Parse the ``datasets.yaml`` registry shipped inside the ``spatialdata.datasets`` package."""
    import importlib.resources

    from scverse_misc.datasets import parse_registry

    registry = importlib.resources.files("spatialdata.datasets").joinpath("datasets.yaml")
    with importlib.resources.as_file(registry) as registry_path:
        base_url: str | None
        datasets: dict[str, Any]
        base_url, datasets = parse_registry(registry_path)
    return base_url, datasets


def _cache_dir(path: str | None) -> Path:
    """Resolve the cache directory, defaulting to the OS cache location for ``"spatialdata"``."""
    import pooch

    return Path(path) if path is not None else Path(pooch.os_cache("spatialdata"))


def cells(path: str | None = None) -> SpatialData:
    """
    Cells dataset.

    Download the ``cells`` example dataset and load it as a :class:`~spatialdata.SpatialData`
    object. The download is hash-verified and cached, so repeated calls reuse the local copy
    instead of downloading again.

    The dataset is a small region of a Xenium Prime Cervical Cancer sample and contains three
    multiscale images (``he_aligned``, ``he_image``, ``morphology_focus``), three multiscale
    label layers (``cell_labels``, ``nucleus_labels``, ``tissue_labels``), the ``transcripts``
    points, the ``cell_boundaries`` and ``nucleus_boundaries`` shapes, and a cell-by-gene
    ``table`` annotating the 94 cells.

    Notes
    -----
    Derived from the 10x Genomics Xenium Prime Cervical Cancer FFPE dataset
    (https://www.10xgenomics.com/datasets/xenium-prime-ffpe-human-cervical-cancer), subset to a
    small tissue region. Licensed under `CC BY 4.0 <https://creativecommons.org/licenses/by/4.0/>`_;
    see ``datasets.yaml`` for the attribution string shipped alongside the data.

    Parameters
    ----------
    path
        Directory in which to cache the downloaded data. If `None`, the default OS cache
        location is used (:func:`pooch.os_cache` for ``"spatialdata"``).

    Returns
    -------
    SpatialData object with the cells dataset.
    """
    from scverse_misc.datasets import fetch

    base_url, datasets = _shipped_registry()
    sdata: SpatialData = fetch(datasets["cells"], _cache_dir(path), base_url=base_url)
    return sdata
