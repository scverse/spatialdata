"""The SpatialData object stored in every reference store.

Frozen: the committed reference stores were written from this function, and the tests compare
what they read against it. Changing it means regenerating every store with ``generate.py``.

It must run unchanged with every writer release in ``generate.py`` (spatialdata 0.1.0 and later)
and with the current code on ``main``. So it uses only public APIs that exist in all of them,
and it must not import test helpers such as ``tests/conftest.py``.
"""

from __future__ import annotations

import geopandas as gpd
import numpy as np
import pandas as pd
from anndata import AnnData
from shapely.geometry import MultiPolygon, Point, Polygon

from spatialdata import SpatialData
from spatialdata.models import Image2DModel, Labels2DModel, PointsModel, ShapesModel, TableModel
from spatialdata.transformations import Identity, Scale, Translation


def build_sdata() -> SpatialData:
    """Build the reference object: one small element of each type, with fixed data."""
    image = Image2DModel.parse(
        np.arange(3 * 16 * 16, dtype=np.uint8).reshape(3, 16, 16),
        dims=("c", "y", "x"),
        c_coords=["r", "g", "b"],
        scale_factors=[2],
        # Over all of the image's axes, as writers store it: a Scale over ("y", "x") is written,
        # and read back, as Scale([1.0, 2.0, 2.0], axes=("c", "y", "x")).
        transformations={"global": Identity(), "aligned": Scale([1.0, 2.0, 2.0], axes=("c", "y", "x"))},
    )

    labels_array = np.zeros((16, 16), dtype=np.uint8)
    labels_array[2:6, 2:6] = 1
    labels_array[8:14, 9:15] = 2
    labels = Labels2DModel.parse(labels_array, dims=("y", "x"), transformations={"global": Identity()})

    points = PointsModel.parse(
        np.array([[1.0, 1.0], [2.5, 3.0], [4.0, 8.5], [12.0, 2.0], [15.0, 15.0]]),
        annotation=pd.DataFrame({"gene": ["a", "b", "a", "c", "b"], "cell_id": [0, 0, 1, 1, 1]}),
        feature_key="gene",
        instance_key="cell_id",
        transformations={"global": Identity()},
    )

    # Geometry first: storage format 0.1 stores geometry and radius as separate arrays, and readers
    # rebuild the columns in the order ("geometry", "radius").
    circles = ShapesModel.parse(
        gpd.GeoDataFrame({"geometry": [Point(3.0, 3.0), Point(11.0, 12.0)], "radius": [1.0, 2.0]}),
        transformations={"global": Identity(), "aligned": Translation([1.0, -1.0], axes=("x", "y"))},
    )
    square = Polygon([(0.0, 0.0), (4.0, 0.0), (4.0, 4.0), (0.0, 4.0)])
    triangle = Polygon([(10.0, 0.0), (12.0, 0.0), (11.0, 2.0)])
    polygon_with_hole = Polygon(
        [(6.0, 6.0), (14.0, 6.0), (14.0, 14.0), (6.0, 14.0)],
        holes=[[(8.0, 8.0), (10.0, 8.0), (10.0, 10.0), (8.0, 10.0)]],
    )
    # One geometry type only: storage format 0.1 stores shapes as ragged arrays of a single type, so
    # a mix of Polygon and MultiPolygon would be read back as MultiPolygon only.
    polygons = ShapesModel.parse(
        gpd.GeoDataFrame(geometry=[MultiPolygon([polygon_with_hole]), MultiPolygon([square, triangle])]),
        transformations={"global": Identity()},
    )

    adata = AnnData(
        X=np.arange(6, dtype=np.float32).reshape(2, 3),
        obs=pd.DataFrame(
            {
                "region": pd.Categorical(["circles", "circles"]),
                "instance_id": [0, 1],
                "cell_type": pd.Categorical(["a", "b"]),
            },
            index=["0", "1"],
        ),
        var=pd.DataFrame(index=["g0", "g1", "g2"]),
    )
    table = TableModel.parse(adata, region="circles", region_key="region", instance_key="instance_id")

    return SpatialData(
        images={"image_multiscale": image},
        labels={"labels_single_scale": labels},
        points={"points": points},
        shapes={"circles": circles, "polygons": polygons},
        tables={"table": table},
    )
