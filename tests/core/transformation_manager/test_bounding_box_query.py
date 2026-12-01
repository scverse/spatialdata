# pyright: reportPrivateUsage=false

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Literal

import numpy as np
import pytest
import xarray as xr
import xarray.indexes as xri

from spatialdata._core.transformation_manager.transformations_facade import (
    AxisAlignedBoundingBox,
    Extent,
    Image,
    Label,
    MultiscaleRaster,
    SpatialDataCore,
)
from spatialdata.models.types import ElementKey
from spatialdata.transformations._graph import (
    Axis,
    CoordinateSystemNotFoundError,
    CoordSystem,
    IdentityEdge,
    ScaleEdge,
    TranslationEdge,
)
from spatialdata.transformations._graph.graph import UserCreated

Y = Axis.from_spatialdata_axis_name("y")
X = Axis.from_spatialdata_axis_name("x")
Z = Axis.from_spatialdata_axis_name("z")
CS_YX = CoordSystem(axes=(Y, X))


def _encoded_values(*, num_lines: int, num_cols: int) -> np.ndarray:
    """Pixel values that encode their own position, so any misalignment between data and coords is detectable."""
    return (1000 * np.arange(num_lines)[:, None] + np.arange(num_cols)[None, :]).astype(np.uint32)


def _make_tree(levels: Sequence[xr.DataArray]) -> xr.DataTree:
    return xr.DataTree.from_dict(  # pyright: ignore [reportUnknownMemberType]
        {f"scale{i}": xr.Dataset({"image": level}) for i, level in enumerate(levels)}
    )


def _image_level(ys: np.ndarray, xs: np.ndarray, n_channels: int = 2) -> xr.DataArray:
    yx = _encoded_values(num_lines=len(ys), num_cols=len(xs)).astype(np.float32)
    data = np.stack([yx + 0.5 * c for c in range(n_channels)])
    return xr.DataArray(data, dims=("c", "y", "x"), coords={"c": list(range(n_channels)), "y": ys, "x": xs})


def _label_level(ys: np.ndarray, xs: np.ndarray) -> xr.DataArray:
    return xr.DataArray(
        _encoded_values(num_lines=len(ys), num_cols=len(xs)), dims=("y", "x"), coords={"y": ys, "x": xs}
    )


def _make_image(ys: np.ndarray, xs: np.ndarray) -> Image:
    return Image.parse(_make_tree([_image_level(ys, xs)]), CS_YX)


def _make_label(ys: np.ndarray, xs: np.ndarray) -> Label:
    return Label.parse(_make_tree([_label_level(ys, xs)]), CS_YX)


def assert_cropped(
    cropped: xr.DataArray,
    original: xr.DataArray,
    *,
    expected_coords: Mapping[str, Sequence[float]],
) -> None:
    """
    Checks that `cropped` has exactly `expected_coords` along each spatial dim and that every pixel in `cropped`
    holds the same value as the pixel with the same coords in `original` (i.e. data and coords are still aligned).
    """
    for dim, expected in expected_coords.items():
        np.testing.assert_array_equal(cropped[dim].to_numpy(), np.asarray(expected, dtype=float), err_msg=dim)
        assert cropped.sizes[dim] == len(expected)
    # dims that were not part of the query (e.g. channels) must be untouched
    for dim in original.dims:
        if dim not in expected_coords:
            assert cropped.sizes[dim] == original.sizes[dim]
    # FIXME: xarray's annotation for `sel`'s `tolerance` parameter is incomplete
    expected_data = original.sel({dim: cropped[dim].to_numpy() for dim in expected_coords})  # pyright: ignore [reportUnknownMemberType]
    np.testing.assert_array_equal(cropped.to_numpy(), expected_data.to_numpy())


def test_identity_crops_images_and_labels() -> None:
    ys, xs = np.arange(10.0), np.arange(12.0)
    image, label = _make_image(ys, xs), _make_label(ys, xs)
    image_key, label_key = ElementKey.plain("image"), ElementKey.plain("label")

    sdata = SpatialDataCore.empty()
    intrinsic = sdata.add_spatial_element(image_key, image)
    sdata.add_spatial_element_into(label_key, label, cs_vert=intrinsic)
    global_cs = sdata.add_cs(CS_YX, UserCreated("global"))
    sdata.add_transformation(
        source=intrinsic, target=global_cs, transf=IdentityEdge(name=None, input=CS_YX, output=CS_YX), name=None
    )

    queried = sdata.bounding_box_query(
        global_cs, AxisAlignedBoundingBox(extents={Y: Extent.from_min_max(1.5, 4.5), X: Extent.from_min_max(2.5, 7.5)})
    )

    expected = {"y": [2, 3, 4], "x": [3, 4, 5, 6, 7]}
    assert_cropped(queried._images[image_key]._raster._scales[0], image._raster._scales[0], expected_coords=expected)
    assert_cropped(queried._labels[label_key]._raster._scales[0], label._raster._scales[0], expected_coords=expected)


def test_bounds_falling_exactly_on_coords_are_inclusive() -> None:
    ys, xs = np.arange(10.0), np.arange(10.0)
    image, key = _make_image(ys, xs), ElementKey.plain("image")
    sdata = SpatialDataCore.empty()
    intrinsic = sdata.add_spatial_element(key, image)

    queried = sdata.bounding_box_query(
        intrinsic, AxisAlignedBoundingBox(extents={Y: Extent.from_min_max(2, 5), X: Extent.from_min_max(0, 3)})
    )

    assert_cropped(
        queried._images[key]._raster._scales[0],
        image._raster._scales[0],
        expected_coords={"y": [2, 3, 4, 5], "x": [0, 1, 2, 3]},
    )


@pytest.mark.parametrize("edge_direction", ["intrinsic_to_target", "target_to_intrinsic"])
def test_translation(edge_direction: Literal["intrinsic_to_target", "target_to_intrinsic"]) -> None:
    """Element lives at (+100, +200) in the global coordinate system. Must work whichever way the edge points."""
    ys, xs = np.arange(10.0), np.arange(10.0)
    image, label = _make_image(ys, xs), _make_label(ys, xs)
    image_key, label_key = ElementKey.plain("image"), ElementKey.plain("label")

    sdata = SpatialDataCore.empty()
    intrinsic = sdata.add_spatial_element(image_key, image)
    sdata.add_spatial_element_into(label_key, label, cs_vert=intrinsic)
    global_cs = sdata.add_cs(CS_YX, UserCreated("global"))
    match edge_direction:
        case "intrinsic_to_target":
            sdata.add_transformation(
                source=intrinsic,
                target=global_cs,
                transf=TranslationEdge(translation=np.array([100, 200], dtype=float), input=CS_YX, output=CS_YX),
                name=None,
            )
        case "target_to_intrinsic":
            sdata.add_transformation(
                source=global_cs,
                target=intrinsic,
                transf=TranslationEdge(translation=np.array([-100, -200], dtype=float), input=CS_YX, output=CS_YX),
                name=None,
            )

    queried = sdata.bounding_box_query(
        global_cs,
        AxisAlignedBoundingBox(extents={Y: Extent.from_min_max(101.5, 104.5), X: Extent.from_min_max(202.5, 205.5)}),
    )

    expected = {"y": [2, 3, 4], "x": [3, 4, 5]}
    assert_cropped(queried._images[image_key]._raster._scales[0], image._raster._scales[0], expected_coords=expected)
    assert_cropped(queried._labels[label_key]._raster._scales[0], label._raster._scales[0], expected_coords=expected)


def test_scale() -> None:
    """Pixel size of 0.5 in y and 2.0 in x in the global coordinate system."""
    ys, xs = np.arange(20.0), np.arange(20.0)
    image, key = _make_image(ys, xs), ElementKey.plain("image")
    sdata = SpatialDataCore.empty()
    intrinsic = sdata.add_spatial_element(key, image)
    global_cs = sdata.add_cs(CS_YX, UserCreated("global"))
    sdata.add_transformation(
        source=intrinsic,
        target=global_cs,
        transf=ScaleEdge(scale=np.array([0.5, 2.0], dtype=float), input=CS_YX, output=CS_YX),
        name=None,
    )

    # y: [1.25, 2.75] / 0.5 -> [2.5, 5.5]; x: [5, 15] / 2 -> [2.5, 7.5]
    queried = sdata.bounding_box_query(
        global_cs, AxisAlignedBoundingBox(extents={Y: Extent.from_min_max(1.25, 2.75), X: Extent.from_min_max(5, 15)})
    )

    assert_cropped(
        queried._images[key]._raster._scales[0],
        image._raster._scales[0],
        expected_coords={"y": [3, 4, 5], "x": [3, 4, 5, 6, 7]},
    )


def test_multi_hop_path() -> None:
    """intrinsic --scale--> intermediate --translation--> global"""
    ys, xs = np.arange(10.0), np.arange(10.0)
    image, key = _make_image(ys, xs), ElementKey.plain("image")
    sdata = SpatialDataCore.empty()
    intrinsic = sdata.add_spatial_element(key, image)
    intermediate = sdata.add_cs(CS_YX, UserCreated("intermediate"))
    global_cs = sdata.add_cs(CS_YX, UserCreated("global"))
    sdata.add_transformation(
        source=intrinsic,
        target=intermediate,
        transf=ScaleEdge(scale=np.array([2, 3], dtype=float), input=CS_YX, output=CS_YX),
        name=None,
    )
    sdata.add_transformation(
        source=intermediate,
        target=global_cs,
        transf=TranslationEdge(translation=np.array([10, 20], dtype=float), input=CS_YX, output=CS_YX),
        name=None,
    )

    # y: ([13, 19] - 10) / 2 -> [1.5, 4.5];  x: ([27.5, 36.5] - 20) / 3 -> [2.5, 5.5]
    queried = sdata.bounding_box_query(
        global_cs, AxisAlignedBoundingBox(extents={Y: Extent.from_min_max(13, 19), X: Extent.from_min_max(27.5, 36.5)})
    )

    assert_cropped(
        queried._images[key]._raster._scales[0],
        image._raster._scales[0],
        expected_coords={"y": [2, 3, 4], "x": [3, 4, 5]},
    )


def test_elements_in_different_intrinsics_are_cropped_independently() -> None:
    ys, xs = np.arange(10.0), np.arange(10.0)
    image_a, image_b, label_c = _make_image(ys, xs), _make_image(ys, xs), _make_label(ys, xs)
    key_a, key_b, key_c = (
        ElementKey.plain("a"),
        ElementKey.plain("b"),
        ElementKey.plain("c"),
    )

    sdata = SpatialDataCore.empty()
    intrinsic_a = sdata.add_spatial_element(key_a, image_a)
    intrinsic_b = sdata.add_spatial_element(key_b, image_b)
    intrinsic_c = sdata.add_spatial_element(key_c, label_c)
    global_cs = sdata.add_cs(CS_YX, UserCreated("global"))
    sdata.add_transformation(
        source=intrinsic_a,
        target=global_cs,
        transf=TranslationEdge(translation=np.array([0, 0], dtype=float), input=CS_YX, output=CS_YX),
        name=None,
    )
    sdata.add_transformation(
        source=intrinsic_b,
        target=global_cs,
        transf=TranslationEdge(translation=np.array([2, -3], dtype=float), input=CS_YX, output=CS_YX),
        name=None,
    )
    sdata.add_transformation(
        source=intrinsic_c,
        target=global_cs,
        transf=ScaleEdge(scale=np.array([2, 2], dtype=float), input=CS_YX, output=CS_YX),
        name=None,
    )

    queried = sdata.bounding_box_query(
        global_cs, AxisAlignedBoundingBox(extents={Y: Extent.from_min_max(3.5, 6.5), X: Extent.from_min_max(0.5, 4.5)})
    )

    assert_cropped(
        queried._images[key_a]._raster._scales[0],
        image_a._raster._scales[0],
        expected_coords={"y": [4, 5, 6], "x": [1, 2, 3, 4]},
    )
    assert_cropped(
        queried._images[key_b]._raster._scales[0],
        image_b._raster._scales[0],
        expected_coords={"y": [2, 3, 4], "x": [4, 5, 6, 7]},  # y: [1.5, 4.5], x: [3.5, 7.5]
    )
    assert_cropped(
        queried._labels[key_c]._raster._scales[0],
        label_c._raster._scales[0],
        expected_coords={"y": [2, 3], "x": [1, 2]},  # y: [1.75, 3.25], x: [0.25, 2.25]
    )


def test_multiscale_crops_every_level() -> None:
    ys, xs = np.arange(16.0), np.arange(16.0)
    level0 = _image_level(ys, xs)
    # each level's coords are expressed in the intrinsic (full resolution) coordinate system
    # coords: 0.5, 2.5, 4.5, ...
    level1 = level0.coarsen(y=2, x=2).mean()  # pyright: ignore
    # coords: 1.5, 5.5, 9.5, 13.5
    level2 = level0.coarsen(y=4, x=4).mean()  # pyright: ignore
    assert isinstance(level1, xr.DataArray)
    assert isinstance(level2, xr.DataArray)
    image = Image.parse(_make_tree([level0, level1, level2]), CS_YX)
    key = ElementKey.plain("image")

    sdata = SpatialDataCore.empty()
    intrinsic = sdata.add_spatial_element(key, image)
    global_cs = sdata.add_cs(CS_YX, UserCreated("global"))
    sdata.add_transformation(
        source=intrinsic,
        target=global_cs,
        transf=TranslationEdge(translation=np.array([100, 100], dtype=float), input=CS_YX, output=CS_YX),
        name=None,
    )

    queried = sdata.bounding_box_query(
        global_cs,
        AxisAlignedBoundingBox(extents={Y: Extent.from_min_max(101.2, 109.8), X: Extent.from_min_max(100.0, 106.0)}),
    )
    cropped = queried._images[key]._raster._scales
    original = image._raster._scales

    assert len(cropped) == 3
    assert_cropped(cropped[0], original[0], expected_coords={"y": [2, 3, 4, 5, 6, 7, 8, 9], "x": [0, 1, 2, 3, 4, 5, 6]})
    assert_cropped(cropped[1], original[1], expected_coords={"y": [2.5, 4.5, 6.5, 8.5], "x": [0.5, 2.5, 4.5]})
    assert_cropped(cropped[2], original[2], expected_coords={"y": [1.5, 5.5, 9.5], "x": [1.5, 5.5]})


def test_decreasing_coords() -> None:
    ys, xs = np.arange(9.0, -1.0, -1.0), np.arange(10.0)  # y goes 9, 8, ..., 0
    image, key = _make_image(ys, xs), ElementKey.plain("image")
    sdata = SpatialDataCore.empty()
    intrinsic = sdata.add_spatial_element(key, image)

    queried = sdata.bounding_box_query(
        intrinsic, AxisAlignedBoundingBox(extents={Y: Extent.from_min_max(1.5, 4.5), X: Extent.from_min_max(2.5, 5.5)})
    )

    assert_cropped(
        queried._images[key]._raster._scales[0],
        image._raster._scales[0],
        expected_coords={"y": [4, 3, 2], "x": [3, 4, 5]},
    )


def test_box_axes_order_does_not_matter() -> None:
    ys, xs = np.arange(10.0), np.arange(10.0)
    image, key = _make_image(ys, xs), ElementKey.plain("image")
    sdata = SpatialDataCore.empty()
    intrinsic = sdata.add_spatial_element(key, image)
    global_cs = sdata.add_cs(CS_YX, UserCreated("global"))
    sdata.add_transformation(
        source=intrinsic,
        target=global_cs,
        transf=TranslationEdge(translation=np.array([10, 20], dtype=float), input=CS_YX, output=CS_YX),
        name=None,
    )

    box_xy = AxisAlignedBoundingBox(extents={X: Extent.from_min_max(22.5, 25.5), Y: Extent.from_min_max(11.5, 14.5)})
    queried = sdata.bounding_box_query(global_cs, box_xy)

    assert_cropped(
        queried._images[key]._raster._scales[0],
        image._raster._scales[0],
        expected_coords={"y": [2, 3, 4], "x": [3, 4, 5]},
    )


def test_box_partially_outside_is_clipped() -> None:
    ys, xs = np.arange(10.0), np.arange(10.0)
    image, key = _make_image(ys, xs), ElementKey.plain("image")
    sdata = SpatialDataCore.empty()
    intrinsic = sdata.add_spatial_element(key, image)

    queried = sdata.bounding_box_query(
        intrinsic, AxisAlignedBoundingBox(extents={Y: Extent.from_min_max(-50, 1.5), X: Extent.from_min_max(7.5, 50)})
    )

    assert_cropped(
        queried._images[key]._raster._scales[0], image._raster._scales[0], expected_coords={"y": [0, 1], "x": [8, 9]}
    )


def test_box_fully_outside_yields_empty_elements() -> None:
    ys, xs = np.arange(10.0), np.arange(10.0)
    image, label = _make_image(ys, xs), _make_label(ys, xs)
    image_key, label_key = ElementKey.plain("image"), ElementKey.plain("label")
    sdata = SpatialDataCore.empty()
    intrinsic = sdata.add_spatial_element(image_key, image)
    sdata.add_spatial_element_into(label_key, label, cs_vert=intrinsic)

    queried = sdata.bounding_box_query(
        intrinsic, AxisAlignedBoundingBox(extents={Y: Extent.from_min_max(100, 110), X: Extent.from_min_max(100, 110)})
    )

    cropped_image = queried._images[image_key]._raster._scales[0]
    cropped_label = queried._labels[label_key]._raster._scales[0]
    assert cropped_image.sizes["y"] == cropped_image.sizes["x"] == 0
    assert cropped_label.sizes["y"] == cropped_label.sizes["x"] == 0


def test_original_is_not_modified() -> None:
    ys, xs = np.arange(10.0), np.arange(10.0)
    image, key = _make_image(ys, xs), ElementKey.plain("image")
    original_level0 = image._raster._scales[0].copy(deep=True)
    sdata = SpatialDataCore.empty()
    intrinsic = sdata.add_spatial_element(key, image)

    _ = sdata.bounding_box_query(
        intrinsic, AxisAlignedBoundingBox(extents={Y: Extent.from_min_max(1.5, 4.5), X: Extent.from_min_max(2.5, 5.5)})
    )

    assert sdata._images[key]._raster._scales[0].identical(original_level0)


def test_query_result_can_be_queried_again() -> None:
    ys, xs = np.arange(10.0), np.arange(10.0)
    image, key = _make_image(ys, xs), ElementKey.plain("image")
    sdata = SpatialDataCore.empty()
    intrinsic = sdata.add_spatial_element(key, image)
    global_cs = sdata.add_cs(CS_YX, UserCreated("global"))
    sdata.add_transformation(
        source=intrinsic,
        target=global_cs,
        transf=TranslationEdge(translation=np.array([10, 10], dtype=float), input=CS_YX, output=CS_YX),
        name=None,
    )

    first = sdata.bounding_box_query(
        global_cs,
        AxisAlignedBoundingBox(extents={Y: Extent.from_min_max(10.5, 16.5), X: Extent.from_min_max(10.5, 16.5)}),
    )
    second = first.bounding_box_query(
        global_cs, AxisAlignedBoundingBox(extents={Y: Extent.from_min_max(12.5, 20), X: Extent.from_min_max(0, 13.5)})
    )

    assert_cropped(
        second._images[key]._raster._scales[0],
        image._raster._scales[0],
        expected_coords={"y": [3, 4, 5, 6], "x": [1, 2, 3]},
    )


def test_box_axes_must_match_target_axes() -> None:
    image, key = _make_image(np.arange(10.0), np.arange(10.0)), ElementKey.plain("image")
    sdata = SpatialDataCore.empty()
    intrinsic = sdata.add_spatial_element(key, image)

    box_zx = AxisAlignedBoundingBox(extents={Z: Extent.from_min_max(0, 1), X: Extent.from_min_max(0, 1)})
    with pytest.raises(ValueError, match="same axes"):
        _ = sdata.bounding_box_query(intrinsic, box_zx)


def test_target_must_exist_in_graph() -> None:
    image, key = _make_image(np.arange(10.0), np.arange(10.0)), ElementKey.plain("image")
    sdata = SpatialDataCore.empty()
    _ = sdata.add_spatial_element(key, image)
    not_in_graph = SpatialDataCore.empty().add_cs(CS_YX, UserCreated("elsewhere"))

    with pytest.raises(CoordinateSystemNotFoundError):
        _ = sdata.bounding_box_query(
            not_in_graph, AxisAlignedBoundingBox(extents={Y: Extent.from_min_max(0, 1), X: Extent.from_min_max(0, 1)})
        )


def test_element_without_path_to_target_raises() -> None:
    image, key = _make_image(np.arange(10.0), np.arange(10.0)), ElementKey.plain("image")
    sdata = SpatialDataCore.empty()
    _ = sdata.add_spatial_element(key, image)
    disconnected = sdata.add_cs(CS_YX, UserCreated("global"))

    with pytest.raises(ValueError, match="no transformation path"):
        _ = sdata.bounding_box_query(
            disconnected, AxisAlignedBoundingBox(extents={Y: Extent.from_min_max(0, 1), X: Extent.from_min_max(0, 1)})
        )


def test_non_invertible_reverse_path_raises() -> None:
    image, key = _make_image(np.arange(10.0), np.arange(10.0)), ElementKey.plain("image")
    sdata = SpatialDataCore.empty()
    intrinsic = sdata.add_spatial_element(key, image)
    global_cs = sdata.add_cs(CS_YX, UserCreated("global"))
    sdata.add_transformation(
        source=intrinsic,
        target=global_cs,
        transf=ScaleEdge(scale=np.array([0, 1], dtype=float), input=CS_YX, output=CS_YX),
        name=None,
    )

    with pytest.raises(ValueError, match="not invertible"):
        _ = sdata.bounding_box_query(
            global_cs, AxisAlignedBoundingBox(extents={Y: Extent.from_min_max(0, 1), X: Extent.from_min_max(0, 1)})
        )


def test_range_index_coords_behave_like_pandas_index_coords() -> None:
    y_coords = xr.Coordinates.from_xindex(xri.RangeIndex.arange(0, 10, 1, coord_name="y", dim="y"))
    x_coords = xr.Coordinates.from_xindex(xri.RangeIndex.arange(0, 10, 1, coord_name="x", dim="x"))
    level = xr.DataArray(
        np.arange(100.0).reshape(1, 10, 10), dims=("c", "y", "x"), coords=y_coords.merge(x_coords).coords
    )
    image = Image.parse(_make_tree([level]), CS_YX)
    key = ElementKey.plain("image")
    sdata = SpatialDataCore.empty()
    intrinsic = sdata.add_spatial_element(key, image)

    queried = sdata.bounding_box_query(
        intrinsic, AxisAlignedBoundingBox(extents={Y: Extent.from_min_max(1.6, 4.4), X: Extent.from_min_max(2, 5)})
    )

    cropped = queried._images[key]._raster._scales[0]
    np.testing.assert_array_equal(cropped["y"].to_numpy(), [2, 3, 4])
    np.testing.assert_array_equal(cropped["x"].to_numpy(), [2, 3, 4, 5])


@pytest.mark.parametrize("reverse", [False, True])
def test_range_index_coords_multiscale_match_pandas_index_coords(reverse: bool) -> None:
    def level(n: int, step: float) -> tuple[xr.DataArray, xr.DataArray]:
        start, stop = (n * step - step / 2, -step / 2) if reverse else (step / 2, n * step + step / 2)
        range_index = xri.RangeIndex.arange(start, stop, -step if reverse else step, coord_name="y", dim="y")
        assert range_index.size == n
        range_coords = xr.Coordinates.from_xindex(range_index)
        data = np.arange(float(n))
        ranged = xr.DataArray(data, dims=("y",), coords=range_coords)
        pandas = xr.DataArray(data, dims=("y",), coords={"y": ranged["y"].to_numpy()})
        return ranged, pandas

    # scale1 is a 2x downsample of scale0, so positions differ per level while labels stay comparable.
    (r0, p0), (r1, p1) = level(20, 0.1), level(10, 0.2)
    cs_y = CoordSystem(axes=(Y,))
    ranged = MultiscaleRaster.parse(_make_tree([r0, r1]), cs_y)
    pandas = MultiscaleRaster.parse(_make_tree([p0, p1]), cs_y)

    for lo, hi in [(0.25, 0.75), (0.3, 0.7), (-5.0, 0.35), (1.85, 5.0), (0.31, 0.32), (7.0, 8.0)]:
        extent = Extent.from_min_max(lo, hi)
        for got, expected in zip(ranged.sel(Y, extent)._scales, pandas.sel(Y, extent)._scales, strict=True):
            # Same pixels selected; labels may differ by an ULP since a sliced RangeIndex recomputes its start.
            np.testing.assert_array_equal(got.to_numpy(), expected.to_numpy())
            np.testing.assert_allclose(got["y"].to_numpy(), expected["y"].to_numpy(), rtol=0, atol=1e-12)
