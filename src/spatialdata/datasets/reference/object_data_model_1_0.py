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

The ``# %% [markdown]`` blocks describe the object completely, without the code: ``generate.py
--export-md-only`` exports them to
``tests/data/reference_stores/object_description_data_model_1_0.md``. Implementation details stay
in code comments. ``ELLIPSES`` must stay a plain literal, equal to the table in the description: a
test reads both without importing this module.
"""

from __future__ import annotations

# %% [markdown]
# # Reference object for data model 1.0
#
# Every reference store of a storage format that encodes data model 1.0 holds this object:
# storage format versions 0.1, 0.2, 0.3 and 0.4. It is a reference object *for* data model 1.0,
# not the whole data model: it has one small element of each type, and uses only what every one of
# those storage formats can store. For the data model itself, see the
# [specification of data model 1.0](https://spatialdata-spec.scverse.org/data-model/1.0/data-model.html)
# (tag [`data-model-1.0.1`](https://github.com/scverse/spatialdata-spec/tree/data-model-1.0.1)).
#
# A reader can compare what it reads from a store with the values described here. They are frozen:
# a new data model version gets a new reference object.
#
# In Python, the object is `spatialdata.datasets.reference_object("1.0")`.
#
# ## The Shepp–Logan phantom
#
# All elements are derived from the Shepp–Logan phantom, a model of a section through a human head
# made of ten ellipses, from Table I of L. A. Shepp and B. F. Logan, "The Fourier Reconstruction of
# a Head Section", *IEEE Transactions on Nuclear Science* 21(3), 21–43 (June 1974). See also
# [Wikipedia](https://en.wikipedia.org/wiki/Shepp%E2%80%93Logan_phantom), which shows it.
#
# The table below is derived from the paper's Table I, with these modifications:
#
# - y and the angle are negated, so that y increases downward, as in images. The phantom then looks
#   as it is usually shown: the larger ellipse d on the left, e at the top, h, i and j at the
#   bottom. The angle turns from the x axis toward the y axis.
# - The semi-axes are named by the axis they lie along before rotation (the paper's "major" and
#   "minor" axes).
# - The columns R, G and B are added: each ellipse's contribution to the three channels of the
#   image.
# - The column "used for" is added: the element that, besides the image, is derived from the
#   ellipse.
#
# Positions and lengths are in the paper's units: the phantom lies within the square from -1 to 1
# in x and y.
#
# | ellipse | centre x | centre y | semi-axis x | semi-axis y | angle (degrees) | grey level | R | G | B | used for |
# |---|---|---|---|---|---|---|---|---|---|---|
# | a | 0 | 0 | 0.69 | 0.92 | 0 | 2 | 255 | 255 | 255 | shapes `polygons`: skull, outside |
# | b | 0 | 0.0184 | 0.6624 | 0.874 | 0 | -0.98 | -205 | -205 | -205 | shapes `polygons`: skull, hole |
# | c | 0.22 | 0 | 0.11 | 0.31 | 18 | -0.02 | -50 | 0 | 0 | labels: label 1 |
# | d | -0.22 | 0 | 0.16 | 0.41 | -18 | -0.02 | -50 | 0 | 0 | labels: label 2 |
# | e | 0 | -0.35 | 0.21 | 0.25 | 0 | 0.01 | 100 | 0 | 0 | shapes `polygons`: bounding box |
# | f | 0 | -0.1 | 0.046 | 0.046 | 0 | 0.01 | 0 | 100 | 0 | shapes `circles`, table |
# | g | 0 | 0.1 | 0.046 | 0.046 | 0 | 0.01 | 0 | 100 | 0 | shapes `circles`, table |
# | h | -0.08 | 0.605 | 0.046 | 0.023 | 0 | 0.01 | 0 | 0 | 100 | points; shapes `polygons`: bounding box |
# | i | 0 | 0.605 | 0.023 | 0.023 | 0 | 0.01 | 0 | 0 | 100 | points; shapes `polygons`: bounding box |
# | j | 0.06 | 0.605 | 0.023 | 0.046 | 0 | 0.01 | 0 | 0 | 100 | points; shapes `polygons`: bounding box |
#
# The grey levels are the paper's; the image uses the R, G and B columns instead.
#
# ## Pixels and coordinate systems
#
# The image and the labels are 64 × 64 pixels. The pixel in column *x_index* and row *y_index*
# (both counted from 0, rows from the top) has its centre at
#
# - x = -1 + (*x_index* + 0.5) / 32
# - y = -1 + (*y_index* + 0.5) / 32
#
# in the paper's units. So the top-left pixel is centred at (-0.984375, -0.984375), and the
# bottom-right one at (0.984375, 0.984375). A pixel belongs to an ellipse when its centre lies
# inside the ellipse or on its boundary.
#
# Every element is in two coordinate systems, in which all elements line up:
#
# - `global`: pixel units. The image and the labels are in it as they are (identity). The points
#   and the shapes are translated by +1 in x and y, then scaled by 32.
# - `scaled_as_in_paper`: the paper's units, with y downward. The points and the shapes are in it as
#   they are (identity): their coordinates are in the paper's units. The image and the labels are
#   scaled by 1/32, then translated by -1 in x and y.
# %%
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
from anndata import AnnData
from shapely.geometry import MultiPolygon, Point, Polygon

from spatialdata import SpatialData
from spatialdata.models import Image2DModel, Labels2DModel, PointsModel, ShapesModel, TableModel
from spatialdata.transformations import Identity, Scale, Sequence, Translation

# The table of the description, row by row:
# (ellipse, centre x, centre y, semi-axis x, semi-axis y, angle in degrees, grey level, (R, G, B)).
# A plain literal: tests/io/test_reference_stores.py compares it with the description's table.
ELLIPSES = (
    ("a", 0.0, 0.0, 0.69, 0.92, 0.0, 2.0, (255, 255, 255)),
    ("b", 0.0, 0.0184, 0.6624, 0.874, 0.0, -0.98, (-205, -205, -205)),
    ("c", 0.22, 0.0, 0.11, 0.31, 18.0, -0.02, (-50, 0, 0)),
    ("d", -0.22, 0.0, 0.16, 0.41, -18.0, -0.02, (-50, 0, 0)),
    ("e", 0.0, -0.35, 0.21, 0.25, 0.0, 0.01, (100, 0, 0)),
    ("f", 0.0, -0.1, 0.046, 0.046, 0.0, 0.01, (0, 100, 0)),
    ("g", 0.0, 0.1, 0.046, 0.046, 0.0, 0.01, (0, 100, 0)),
    ("h", -0.08, 0.605, 0.046, 0.023, 0.0, 0.01, (0, 0, 100)),
    ("i", 0.0, 0.605, 0.023, 0.023, 0.0, 0.01, (0, 0, 100)),
    ("j", 0.06, 0.605, 0.023, 0.046, 0.0, 0.01, (0, 0, 100)),
)
_ELLIPSE = {row[0]: row for row in ELLIPSES}

N_PIXELS = 64
PIXELS_PER_UNIT = N_PIXELS / 2  # the phantom's square, from -1 to 1, spans the image
N_VERTICES = 64  # per ellipse outline in shapes `polygons`
DECIMALS = 6  # vector coordinates are rounded, so they don't depend on the platform's sin and cos

# Transformations are created per element, so elements don't share transformation objects.


# Raster elements: pixel units in `global`; to the paper's units, scale by 1/32, then translate by -1.
def _raster_transformations(axes: tuple[str, ...]) -> dict[str, Any]:
    # For the image, over all of its axes, as writers store it: a Scale over ("y", "x") is written,
    # and read back, as a Scale over ("c", "y", "x"); a Translation likewise.
    scale = [1.0 if axis == "c" else 1 / PIXELS_PER_UNIT for axis in axes]
    translation = [0.0 if axis == "c" else -1.0 for axis in axes]
    return {
        "global": Identity(),
        "scaled_as_in_paper": Sequence([Scale(scale, axes=axes), Translation(translation, axes=axes)]),
    }


# Vector elements: the paper's units in `scaled_as_in_paper`; to pixel units, translate by +1, then
# scale by 32.
def _vector_transformations() -> dict[str, Any]:
    return {
        "global": Sequence(
            [
                Translation([1.0, 1.0], axes=("x", "y")),
                Scale([PIXELS_PER_UNIT, PIXELS_PER_UNIT], axes=("x", "y")),
            ]
        ),
        "scaled_as_in_paper": Identity(),
    }


def _inside(name: str) -> Any:
    """Boolean mask over (y_index, x_index): pixel centres inside the ellipse or on its boundary."""
    _, cx, cy, sx, sy, angle, _, _ = _ELLIPSE[name]
    centres = -1 + (np.arange(N_PIXELS) + 0.5) / PIXELS_PER_UNIT
    x, y = np.meshgrid(centres, centres)  # x along columns, y along rows (downward)
    theta = np.deg2rad(angle)
    # Into the ellipse's frame: rotate by -angle about its centre.
    u = (x - cx) * np.cos(theta) + (y - cy) * np.sin(theta)
    v = -(x - cx) * np.sin(theta) + (y - cy) * np.cos(theta)
    return (u / sx) ** 2 + (v / sy) ** 2 <= 1


def _outline(name: str) -> list[tuple[float, float]]:
    """N_VERTICES points on an unrotated ellipse, evenly spaced in angle from the x axis toward y."""
    _, cx, cy, sx, sy, angle, _, _ = _ELLIPSE[name]
    assert angle == 0  # only the skull's ellipses (a, b) are outlined
    t = 2 * np.pi * np.arange(N_VERTICES) / N_VERTICES
    x = np.round(cx + sx * np.cos(t), DECIMALS) + 0.0  # + 0.0 turns -0.0 into 0.0
    y = np.round(cy + sy * np.sin(t), DECIMALS) + 0.0
    return [(float(a), float(b)) for a, b in zip(x, y, strict=True)]


def _bounding_box(*names: str) -> list[tuple[float, float]]:
    """Corners of the axis-aligned box around unrotated ellipses: centre ± semi-axes."""
    rows = [_ELLIPSE[name] for name in names]
    assert all(row[5] == 0 for row in rows)
    x_min = round(min(row[1] - row[3] for row in rows), DECIMALS) + 0.0
    x_max = round(max(row[1] + row[3] for row in rows), DECIMALS) + 0.0
    y_min = round(min(row[2] - row[4] for row in rows), DECIMALS) + 0.0
    y_max = round(max(row[2] + row[4] for row in rows), DECIMALS) + 0.0
    return [(x_min, y_min), (x_max, y_min), (x_max, y_max), (x_min, y_max)]


def image_array() -> Any:
    """The image's pixel values, (c, y, x), uint8: per channel, the sum over covering ellipses."""
    values = np.zeros((3, N_PIXELS, N_PIXELS), dtype=np.int16)
    for name, *_, rgb in ELLIPSES:
        mask = _inside(name)
        for channel, contribution in enumerate(rgb):
            values[channel][mask] += contribution
    assert values.min() >= 0
    assert values.max() <= 255
    return values.astype(np.uint8)


def labels_array() -> Any:
    """The labels' values, (y, x), uint8: 1 inside ellipse c, 2 inside ellipse d, 0 elsewhere."""
    labels = np.zeros((N_PIXELS, N_PIXELS), dtype=np.uint8)
    labels[_inside("c")] = 1
    labels[_inside("d")] = 2
    return labels


# %% [markdown]
# ## Image `image_multiscale`
#
# The phantom as an image with three channels, `r`, `g` and `b`, of 64 × 64 pixels, as `uint8`. In
# each channel, a pixel's value is the sum of that channel's column (R, G or B) over the ellipses
# the pixel belongs to, and 0 outside all of them. This gives these colours (R, G, B):
#
# - outside the phantom: (0, 0, 0)
# - skull (inside a, outside b): (255, 255, 255)
# - inside b only: (50, 50, 50)
# - inside c or d: (0, 50, 50)
# - inside e: (150, 50, 50)
# - inside f or g: (50, 150, 50)
# - inside h, i or j: (50, 50, 150)
# - where ellipses overlap, their contributions add up: (100, 50, 50) where d and e overlap, and
#   (150, 150, 50) where e and f overlap.
#
# The image is multiscale: it also has a level downscaled by 2, of 32 × 32 pixels, computed by
# spatialdata when the store was written.
#
# Coordinate systems: `global` (identity) and `scaled_as_in_paper` (scale by 1/32, then translate
# by -1), as above.


# %%
def _image() -> Any:
    return Image2DModel.parse(
        image_array(),
        dims=("c", "y", "x"),
        c_coords=["r", "g", "b"],
        scale_factors=[2],
        transformations=_raster_transformations(("c", "y", "x")),
    )


# %% [markdown]
# ## Labels `labels_single_scale`
#
# A label image of 64 × 64 pixels at a single scale, as `uint8`: 1 for the pixels that belong to
# ellipse c, 2 for those that belong to ellipse d, and 0 (background) elsewhere. Ellipses c and d
# don't overlap.
#
# Coordinate systems: as the image.


# %%
def _labels() -> Any:
    return Labels2DModel.parse(labels_array(), dims=("y", "x"), transformations=_raster_transformations(("y", "x")))


# %% [markdown]
# ## Points `points`
#
# Three 2D points, the centres of ellipses h, i and j, in this order:
#
# | x | y | `shape` | `ellipse_index` |
# |---|---|---|---|
# | -0.08 | 0.605 | ellipse | 7 |
# | 0 | 0.605 | circle | 8 |
# | 0.06 | 0.605 | ellipse | 9 |
#
# `shape` is the feature column (categorical): "circle" when the ellipse's semi-axes are equal.
# `ellipse_index` is the instance column: the ellipse's row in the phantom's table, counted from 0.
# Both are declared in the element's metadata.
#
# Coordinate systems: `global` (translate by +1, then scale by 32) and `scaled_as_in_paper`
# (identity), as above.


# %%
def _points() -> Any:
    names = ("h", "i", "j")
    coordinates = np.array([[_ELLIPSE[name][1], _ELLIPSE[name][2]] for name in names])
    return PointsModel.parse(
        coordinates,
        annotation=pd.DataFrame(
            {
                "shape": pd.Categorical(
                    ["circle" if _ELLIPSE[name][3] == _ELLIPSE[name][4] else "ellipse" for name in names]
                ),
                "ellipse_index": [[row[0] for row in ELLIPSES].index(name) for name in names],
            }
        ),
        feature_key="shape",
        instance_key="ellipse_index",
        transformations=_vector_transformations(),
    )


# %% [markdown]
# ## Shapes `circles`
#
# Two circles: ellipses f and g, in this order, as points with a radius.
#
# | index | x | y | radius |
# |---|---|---|---|
# | 0 | 0 | -0.1 | 0.046 |
# | 1 | 0 | 0.1 | 0.046 |
#
# The table annotates them.
#
# Coordinate systems: as the points.


# %%
def _circles() -> gpd.GeoDataFrame:
    names = ("f", "g")
    # Geometry first: storage format 0.1 stores geometry and radius as separate arrays, and readers
    # rebuild the columns in the order ("geometry", "radius").
    return ShapesModel.parse(
        gpd.GeoDataFrame(
            {
                "geometry": [Point(_ELLIPSE[name][1], _ELLIPSE[name][2]) for name in names],
                "radius": [_ELLIPSE[name][3] for name in names],
            }
        ),
        transformations=_vector_transformations(),
    )


# %% [markdown]
# ## Shapes `polygons`
#
# Two multipolygons, in this order:
#
# 0. The skull: one polygon, with ellipse a as its outside and ellipse b as its hole. Each
#    ellipse is drawn with 64 vertices, evenly spaced in angle: vertex *k* (from 0) is at
#    x = centre x + semi-axis x · cos(2π*k*/64), y = centre y + semi-axis y · sin(2π*k*/64),
#    rounded to 6 decimal places.
# 1. Two rectangles: the bounding box of ellipse e, and the bounding box of ellipses h, i and j
#    together. Each box spans centre ± semi-axes of its ellipses; its corners are listed from
#    (smallest x, smallest y), then increasing x, then increasing y:
#
#    | box | x from | x to | y from | y to |
#    |---|---|---|---|---|
#    | e | -0.21 | 0.21 | -0.6 | -0.1 |
#    | h, i, j | -0.126 | 0.083 | 0.559 | 0.651 |
#
# Both are multipolygons, although the skull has one part: storage format 0.1 stores all shapes of
# an element with one geometry type.
#
# Coordinate systems: as the points.


# %%
def _polygons() -> gpd.GeoDataFrame:
    skull = Polygon(_outline("a"), holes=[_outline("b")])
    boxes = [Polygon(_bounding_box("e")), Polygon(_bounding_box("h", "i", "j"))]
    # One geometry type only: storage format 0.1 stores shapes as ragged arrays of a single type, so
    # a mix of Polygon and MultiPolygon would be read back as MultiPolygon only.
    return ShapesModel.parse(
        gpd.GeoDataFrame(geometry=[MultiPolygon([skull]), MultiPolygon(boxes)]),
        transformations=_vector_transformations(),
    )


# %% [markdown]
# ## Table `table`
#
# A table that annotates the shapes `circles`: one observation per circle, with the circle's
# centre and radius as its three variables, as `float32`.
#
# | observation | `region` | `instance_id` | `ellipse` | `centre_x` | `centre_y` | `radius` |
# |---|---|---|---|---|---|---|
# | "0" | circles | 0 | f | 0 | -0.1 | 0.046 |
# | "1" | circles | 1 | g | 0 | 0.1 | 0.046 |
#
# `region` (categorical) names the annotated element and `instance_id` the annotated circle (its
# index in `circles`). `ellipse` (categorical) names the phantom's ellipse. `centre_x`, `centre_y`
# and `radius` are the variables.


# %%
def _table() -> AnnData:
    names = ("f", "g")
    adata = AnnData(
        X=np.array([[_ELLIPSE[name][1], _ELLIPSE[name][2], _ELLIPSE[name][3]] for name in names], dtype=np.float32),
        obs=pd.DataFrame(
            {
                "region": pd.Categorical(["circles", "circles"]),
                "instance_id": [0, 1],
                "ellipse": pd.Categorical(list(names)),
            },
            index=["0", "1"],
        ),
        var=pd.DataFrame(index=["centre_x", "centre_y", "radius"]),
    )
    return TableModel.parse(adata, region="circles", region_key="region", instance_key="instance_id")


# %% [markdown]
# ## The object
#
# The elements above, under these names: images `image_multiscale`, labels `labels_single_scale`,
# points `points`, shapes `circles` and `polygons`, and tables `table`.


# %%
def build_sdata() -> SpatialData:
    """Build the reference object: the Shepp–Logan phantom as one small element of each type."""
    return SpatialData(
        images={"image_multiscale": _image()},
        labels={"labels_single_scale": _labels()},
        points={"points": _points()},
        shapes={"circles": _circles(), "polygons": _polygons()},
        tables={"table": _table()},
    )
