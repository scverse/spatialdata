"""Reference objects of the SpatialData data model: one per data model version ``MAJOR.MINOR``.

Each reference object is built by a frozen module, ``object_data_model_<MAJOR>_<MINOR>.py``, and
stored by the reference stores in ``tests/data/reference_stores`` (published at
https://exampledata.scverse.org/spatialdata/reference_stores/). A new data model version gets a new
module; a released one is not edited. Patch versions of the data model need none.

The modules are standalone: ``tools/reference_stores/write.py`` loads them by file path in the
environment of old spatialdata releases. Here they are imported only when asked for.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from spatialdata._core.spatialdata import SpatialData

__all__ = ["DATA_MODELS", "reference_object"]

#: Data model version ``MAJOR.MINOR`` -> name of the module that builds its reference object.
DATA_MODELS: dict[str, str] = {"1.0": "object_data_model_1_0"}


def reference_object(data_model: str = "1.0") -> SpatialData:
    """
    Reference object for a version of the SpatialData data model.

    Every reference store of a storage format that encodes this data model version holds this
    object, so a reader can compare what it reads from a store with it. The object holds one small
    element of each type, with fixed data. It is frozen: each call returns an equal object.

    The stores, their checksums and a description of the object are published at
    https://exampledata.scverse.org/spatialdata/reference_stores/.

    Parameters
    ----------
    data_model
        Version ``MAJOR.MINOR`` of the data model, as in the specification's storage format
        versions table.

    Returns
    -------
    The reference object of that data model version.

    Raises
    ------
    ValueError
        If there is no reference object for ``data_model``.
    """
    try:
        module_name = DATA_MODELS[data_model]
    except KeyError:
        raise ValueError(
            f"no reference object for data model {data_model!r}; available: {', '.join(sorted(DATA_MODELS))}"
        ) from None
    module = importlib.import_module(f"{__name__}.{module_name}")
    sdata: SpatialData = module.build_sdata()
    return sdata
