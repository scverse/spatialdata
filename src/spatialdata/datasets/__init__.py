"""SpatialData datasets.

The implementation lives in private modules; this package's namespace is the public API.

- ``_blobs``: :func:`blobs` and :func:`blobs_annotating_element`, synthetic, generated locally.
- ``_raccoon``: :func:`raccoon`, generated locally from scipy's example image.
- ``_registry``: :func:`cells` and other datasets listed in ``datasets.yaml``, downloaded and cached.
- ``reference``: :func:`reference_object`, the frozen object every reference store holds, per data model version.
"""

from __future__ import annotations

from spatialdata.datasets._blobs import BlobsDataset as BlobsDataset
from spatialdata.datasets._blobs import BlobsTypes as BlobsTypes
from spatialdata.datasets._blobs import blobs, blobs_annotating_element
from spatialdata.datasets._raccoon import RaccoonDataset as RaccoonDataset
from spatialdata.datasets._raccoon import raccoon
from spatialdata.datasets._registry import cells
from spatialdata.datasets.reference import reference_object

# ``BlobsDataset``, ``BlobsTypes`` and ``RaccoonDataset`` stay importable from here, as before the
# split, but are not part of ``__all__``.
__all__ = ["blobs", "blobs_annotating_element", "cells", "raccoon", "reference_object"]
