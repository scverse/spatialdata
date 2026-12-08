# /// script
# dependencies = [
#   "anndata",
#   "geopandas",
#   "numpy",
#   "pandas",
#   "shapely",
# ]
# ///
"""The reference object for data model 1.0, stored in every reference store that encodes it.

FROZEN: the committed reference stores were written from this module, and the tests compare what
they read against it. A new data model version gets a new module; this one is not edited.

The module must run unchanged with every writer release in ``tools/reference_stores/generate.py``
(spatialdata 0.1.0 and later) and with the current code, so it uses only public APIs that exist in
all of them. It is loaded by file path in each writer's environment: it must not import from the
rest of this package, nor test helpers.

The block above, in the format of PEP 723, lists the packages this module imports besides
spatialdata. ``generate.py`` adds them to every writer's environment.

The ``# %% [markdown]`` blocks describe the object. ``generate.py --export-md-only`` exports them
together with the code to ``tests/data/reference_stores/object_description_data_model_1_0.md``.
"""

from __future__ import annotations

# %% [markdown]
# # Reference object for data model 1.0
#
# Every reference store that encodes data model 1.0 holds this object: storage format versions
# 0.1, 0.2, 0.3 and 0.4. It is a reference object *for* data model 1.0, not the whole data model:
# it holds one small element of each type, limited to what every one of those storage formats can
# store. For the data model itself, see the
# [specification text of data model 1.0](https://spatialdata-spec.scverse.org/data-model/1.0/data-model.html)
# (tag [`data-model-1.0.1`](https://github.com/scverse/spatialdata-spec/tree/data-model-1.0.1)).
#
# A reader of the stores can compare what it reads with the values below. The object is frozen:
# a new data model version gets a new reference object, and the stores of this one stay as they
# are.
#
# The object is built with the Python package `spatialdata`, as
# `spatialdata.datasets.reference_object("1.0")`. The code below is the code that builds it.
#
# It uses two coordinate systems: `global`, which every element is in, and `aligned`, which only
# the image and the circles are in, with a transformation other than the identity.
# %%
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
from anndata import AnnData
from shapely.geometry import MultiPolygon, Point, Polygon

from spatialdata import SpatialData
from spatialdata.models import Image2DModel, Labels2DModel, PointsModel, ShapesModel, TableModel
from spatialdata.transformations import Identity, Scale, Translation

# %% [markdown]
# ## Image `image_multiscale`
#
# A 2D image with three channels (`r`, `g`, `b`) of 16 × 16 pixels and one downscaled level of
# 8 × 8 pixels, so readers are tested on a multiscale image. The values count up over all pixels
# and wrap around as `uint8`, so each channel holds `0` to `255` in row-major order, the same in
# all three channels: a transposed or shifted read changes the values, a swapped channel order
# does not.
#
# The transformation to `aligned` is a scale over all of the image's axes, including `c`: writers
# store a scale over `("y", "x")` that way, and read it back that way.


# %%
def _image() -> Any:
    return Image2DModel.parse(
        np.arange(3 * 16 * 16, dtype=np.uint8).reshape(3, 16, 16),
        dims=("c", "y", "x"),
        c_coords=["r", "g", "b"],
        scale_factors=[2],
        # Over all of the image's axes, as writers store it: a Scale over ("y", "x") is written,
        # and read back, as Scale([1.0, 2.0, 2.0], axes=("c", "y", "x")).
        transformations={"global": Identity(), "aligned": Scale([1.0, 2.0, 2.0], axes=("c", "y", "x"))},
    )


# %% [markdown]
# ## Labels `labels_single_scale`
#
# A 2D label image of 16 × 16 pixels at a single scale, as `uint8`, with background `0` and two
# square labels, `1` (4 × 4 pixels) and `2` (6 × 6 pixels).


# %%
def _labels() -> Any:
    labels_array = np.zeros((16, 16), dtype=np.uint8)
    labels_array[2:6, 2:6] = 1
    labels_array[8:14, 9:15] = 2
    return Labels2DModel.parse(labels_array, dims=("y", "x"), transformations={"global": Identity()})


# %% [markdown]
# ## Points `points`
#
# Five 2D points with a feature column (`gene`) and an instance column (`cell_id`), both declared
# in the element's metadata.


# %%
def _points() -> Any:
    return PointsModel.parse(
        np.array([[1.0, 1.0], [2.5, 3.0], [4.0, 8.5], [12.0, 2.0], [15.0, 15.0]]),
        annotation=pd.DataFrame({"gene": ["a", "b", "a", "c", "b"], "cell_id": [0, 0, 1, 1, 1]}),
        feature_key="gene",
        instance_key="cell_id",
        transformations={"global": Identity()},
    )


# %% [markdown]
# ## Shapes `circles`
#
# Two circles, as points with a `radius` column. The `geometry` column comes first: storage
# format 0.1 stores geometry and radius as separate arrays, and readers rebuild the columns in the
# order `("geometry", "radius")`. The table below annotates these circles.
#
# The transformation to `aligned` is a translation.


# %%
def _circles() -> gpd.GeoDataFrame:
    # Geometry first: storage format 0.1 stores geometry and radius as separate arrays, and readers
    # rebuild the columns in the order ("geometry", "radius").
    return ShapesModel.parse(
        gpd.GeoDataFrame({"geometry": [Point(3.0, 3.0), Point(11.0, 12.0)], "radius": [1.0, 2.0]}),
        transformations={"global": Identity(), "aligned": Translation([1.0, -1.0], axes=("x", "y"))},
    )


# %% [markdown]
# ## Shapes `polygons`
#
# Two multipolygons: one with a single polygon that has a hole, and one with two polygons (a square
# and a triangle). All geometries are of one type: storage format 0.1 stores shapes as ragged arrays
# of a single type, so a mix of polygons and multipolygons would be read back as multipolygons
# only.


# %%
def _polygons() -> gpd.GeoDataFrame:
    square = Polygon([(0.0, 0.0), (4.0, 0.0), (4.0, 4.0), (0.0, 4.0)])
    triangle = Polygon([(10.0, 0.0), (12.0, 0.0), (11.0, 2.0)])
    polygon_with_hole = Polygon(
        [(6.0, 6.0), (14.0, 6.0), (14.0, 14.0), (6.0, 14.0)],
        holes=[[(8.0, 8.0), (10.0, 8.0), (10.0, 10.0), (8.0, 10.0)]],
    )
    # One geometry type only: storage format 0.1 stores shapes as ragged arrays of a single type, so
    # a mix of Polygon and MultiPolygon would be read back as MultiPolygon only.
    return ShapesModel.parse(
        gpd.GeoDataFrame(geometry=[MultiPolygon([polygon_with_hole]), MultiPolygon([square, triangle])]),
        transformations={"global": Identity()},
    )


# %% [markdown]
# ## Table `table`
#
# A table of two observations and three variables (`g0`, `g1`, `g2`) that annotates the shapes
# `circles`: the `region` column names the annotated element and the `instance_id` column the
# instance of each observation. It also has a categorical column, `cell_type`.


# %%
def _table() -> AnnData:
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
    return TableModel.parse(adata, region="circles", region_key="region", instance_key="instance_id")


# %% [markdown]
# ## The object
#
# The elements above, under these names.


# %%
def build_sdata() -> SpatialData:
    """Build the reference object: one small element of each type, with fixed data."""
    return SpatialData(
        images={"image_multiscale": _image()},
        labels={"labels_single_scale": _labels()},
        points={"points": _points()},
        shapes={"circles": _circles(), "polygons": _polygons()},
        tables={"table": _table()},
    )
