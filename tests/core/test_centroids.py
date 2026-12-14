from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
from anndata import AnnData
from numpy.random import default_rng
from xarray import DataTree

from spatialdata._core.centroids import get_centroids
from spatialdata._core.operations.transform import transform
from spatialdata._core.query.relational_query import get_element_instances
from spatialdata.models import Labels2DModel, Labels3DModel, PointsModel, TableModel, get_axes_names
from spatialdata.transformations import Affine, Identity, Scale, get_transformation, set_transformation

RNG = default_rng(42)


def _get_affine() -> Affine:
    theta: float = math.pi / 18
    k = 10.0
    return Affine(
        [
            [2 * math.cos(theta), 2 * math.sin(-theta), -1000 / k],
            [2 * math.sin(theta), 2 * math.cos(theta), 300 / k],
            [0, 0, 1],
        ],
        input_axes=("x", "y"),
        output_axes=("x", "y"),
    )


affine = _get_affine()


@pytest.mark.parametrize("coordinate_system", ["global", "aligned"])
@pytest.mark.parametrize("is_3d", [False, True])
def test_get_centroids_points(points, coordinate_system: str, is_3d: bool):
    element = points["points_0"].compute()
    element.index = np.arange(len(element)) + 10
    element = PointsModel.parse(element)

    # by default, the coordinate system is global and the points are 2D; let's modify the points as instructed by the
    # test arguments
    if coordinate_system == "aligned":
        set_transformation(element, transformation=affine, to_coordinate_system=coordinate_system)
    if is_3d:
        element["z"] = element["x"]

    axes = get_axes_names(element)
    centroids = get_centroids(element, coordinate_system=coordinate_system)

    # the axes of the centroids should be the same as the axes of the element
    assert centroids.columns.tolist() == list(axes)

    # check the index is preserved
    assert np.array_equal(centroids.index.compute().values, element.index.compute().values)

    # the centroids should not contain extra columns
    assert "genes" in element.columns and "genes" not in centroids.columns

    # the centroids transformation to the target coordinate system should be an Identity because the transformation has
    # already been applied
    assert get_transformation(centroids, to_coordinate_system=coordinate_system) == Identity()

    # let's check the values
    if coordinate_system == "global":
        assert np.array_equal(centroids.compute().values, element[list(axes)].compute().values)
    else:
        matrix = affine.to_affine_matrix(input_axes=axes, output_axes=axes)
        centroids_untransformed = element[list(axes)].compute().values
        n = len(axes)
        centroids_transformed = np.dot(centroids_untransformed, matrix[:n, :n].T) + matrix[:n, n]
        assert np.allclose(centroids.compute().values, centroids_transformed)


@pytest.mark.parametrize("coordinate_system", ["global", "aligned"])
@pytest.mark.parametrize("shapes_name", ["circles", "poly", "multipoly"])
def test_get_centroids_shapes(shapes, coordinate_system: str, shapes_name: str):
    element = shapes[shapes_name]
    element.index = np.arange(len(element)) + 10

    if coordinate_system == "aligned":
        set_transformation(element, transformation=affine, to_coordinate_system=coordinate_system)
    centroids = get_centroids(element, coordinate_system=coordinate_system)

    assert np.array_equal(centroids.index.compute().values, element.index.values)

    if shapes_name == "circles":
        xy = element.geometry.get_coordinates().values
    else:
        assert shapes_name in ["poly", "multipoly"]
        xy = element.geometry.centroid.get_coordinates().values

    if coordinate_system == "global":
        assert np.array_equal(centroids.compute().values, xy)
    else:
        matrix = affine.to_affine_matrix(input_axes=("x", "y"), output_axes=("x", "y"))
        centroids_transformed = np.dot(xy, matrix[:2, :2].T) + matrix[:2, 2]
        assert np.allclose(centroids.compute().values, centroids_transformed)


@pytest.mark.parametrize("coordinate_system", ["global", "aligned"])
@pytest.mark.parametrize("is_multiscale", [False, True])
@pytest.mark.parametrize("is_3d", [False, True])
@pytest.mark.parametrize("return_background", [False, True])
def test_get_centroids_labels(
    labels, coordinate_system: str, is_multiscale: bool, is_3d: bool, return_background: bool
):
    scale_factors = [2] if is_multiscale else None
    if is_3d:
        model = Labels3DModel
        array = np.array(
            [
                [
                    [0, 0, 10, 10],
                    [0, 0, 10, 10],
                ],
                [
                    [20, 20, 10, 10],
                    [20, 20, 10, 10],
                ],
            ]
        )
        expected_centroids = pd.DataFrame(
            {
                "x": [1, 3, 1],
                "y": [1, 1.0, 1],
                "z": [0.5, 1, 1.5],
            },
            index=[0, 1, 2],
        )
        if not return_background:
            expected_centroids = expected_centroids.drop(index=0)
    else:
        array = np.array(
            [
                [10, 10, 10, 10],
                [20, 20, 20, 20],
                [20, 20, 20, 20],
                [20, 20, 20, 20],
            ]
        )
        model = Labels2DModel
        expected_centroids = pd.DataFrame(
            {
                "x": [2, 2],
                "y": [0.5, 2.5],
            },
            index=[1, 2],
        )
    element = model.parse(array, scale_factors=scale_factors)

    if coordinate_system == "aligned":
        set_transformation(element, transformation=affine, to_coordinate_system=coordinate_system)
    centroids = get_centroids(element, coordinate_system=coordinate_system, return_background=return_background)

    labels_indices = get_element_instances(element, return_background=return_background)
    assert np.array_equal(centroids.index.compute().values, labels_indices)

    if not return_background:
        assert not (centroids.index == 0).any()

    if coordinate_system == "global":
        assert np.array_equal(centroids.compute().values, expected_centroids.values)
    else:
        axes = get_axes_names(element)
        n = len(axes)
        # the axes from the labels have 'x' last, but we want it first to manually transform the points, so we sort
        matrix = affine.to_affine_matrix(input_axes=sorted(axes), output_axes=sorted(axes))
        centroids_transformed = np.dot(expected_centroids.values, matrix[:n, :n].T) + matrix[:n, n]
        assert np.allclose(centroids.compute().values, centroids_transformed)


def test_get_centroids_labels_area(labels):
    # area for labels is the per-label pixel count; it rides along as a feature column of the Points.
    element = labels["labels2d"]
    centroids = get_centroids(element, return_area=True)
    assert "area" in centroids.columns
    ids, counts = np.unique(np.asarray(element.data), return_counts=True)
    expected = dict(zip(ids, counts, strict=True))
    got = centroids[["area"]].compute()["area"]
    assert not (got.index == 0).any()  # background dropped
    for label_id, area in got.items():
        assert area == expected[label_id]


def test_get_centroids_shapes_area_circles(shapes):
    element = shapes["circles"]
    centroids = get_centroids(element, return_area=True)
    expected = np.pi * np.asarray(element["radius"], dtype=float) ** 2
    assert np.allclose(centroids["area"].compute().to_numpy(), expected)


@pytest.mark.parametrize("shapes_name", ["poly", "multipoly"])
def test_get_centroids_shapes_area_polygons(shapes, shapes_name: str):
    element = shapes[shapes_name]
    centroids = get_centroids(element, return_area=True)
    assert np.allclose(centroids["area"].compute().to_numpy(), element.geometry.area.to_numpy())


def test_get_centroids_points_area_raises(points):
    with pytest.raises(ValueError, match="not supported for points"):
        get_centroids(points["points_0"], return_area=True)


def _label_counts(element) -> dict[int, int]:
    """Pixel/voxel count per label id, measured on the full-resolution level."""
    data = next(iter(element.children["scale0"].data_vars.values())) if isinstance(element, DataTree) else element
    ids, counts = np.unique(data.to_numpy(), return_counts=True)
    return dict(zip(ids.tolist(), counts.tolist(), strict=True))


def test_get_centroids_labels_area_multiscale(labels):
    # multiscale labels are measured on the full-resolution scale0 level
    element = labels["labels2d_multiscale"]
    area = get_centroids(element, return_area=True)["area"].compute()
    expected = _label_counts(element)
    assert area.to_dict() == {k: float(v) for k, v in expected.items() if k != 0}


def test_get_centroids_labels3d_area(labels):
    # for 3D labels, `area` is the voxel count (a volume), as in skimage's regionprops
    element = labels["labels3d_numpy"]
    centroids = get_centroids(element, return_area=True, return_background=True).compute()
    assert centroids["area"].to_dict() == {k: float(v) for k, v in _label_counts(element).items()}


def test_get_centroids_labels3d_area_scaled(labels):
    # the z scale counts too: the 3D size scales by the 3x3 determinant
    element = labels["labels3d_numpy"]
    set_transformation(element, Scale([2.0, 0.5, 3.0], axes=("z", "y", "x")), "scaled")
    intrinsic = get_centroids(element, return_area=True)["area"].compute()
    scaled = get_centroids(element, coordinate_system="scaled", return_area=True)["area"].compute()
    assert np.allclose(scaled.to_numpy(), 3.0 * intrinsic.to_numpy())


@pytest.mark.parametrize("shapes_name", ["circles", "poly", "multipoly"])
def test_get_centroids_shapes_area_transformed(shapes, shapes_name: str):
    # under an affine map, areas scale by |det| of the linear part; check against transforming the shapes
    # themselves and measuring the result (circles stay circles only under similarities, so compare to pi*r**2*|det|)
    element = shapes[shapes_name]
    set_transformation(element, affine, "aligned")
    area = get_centroids(element, coordinate_system="aligned", return_area=True)["area"].compute().to_numpy()
    det = abs(np.linalg.det(affine.to_affine_matrix(input_axes=("x", "y"), output_axes=("x", "y"))[:2, :2]))
    if shapes_name == "circles":
        expected = np.pi * element["radius"].to_numpy(dtype=float) ** 2 * det
    else:
        expected = transform(element, to_coordinate_system="aligned").geometry.area.to_numpy()
    assert np.allclose(area, expected)


def test_get_centroids_labels_area_transformed(labels):
    # labels: the transformed area equals the pixel count times |det|, for a rotation + anisotropic scale
    element = labels["labels2d"]
    set_transformation(element, affine, "aligned")
    set_transformation(element, Scale([0.5, 3.0], axes=("y", "x")), "scaled")
    intrinsic = get_centroids(element, return_area=True)["area"].compute().to_numpy()
    aligned = get_centroids(element, coordinate_system="aligned", return_area=True)["area"].compute().to_numpy()
    scaled = get_centroids(element, coordinate_system="scaled", return_area=True)["area"].compute().to_numpy()
    assert np.allclose(aligned, intrinsic * 4.0)  # `affine` is a rotation composed with an isotropic scale by 2
    assert np.allclose(scaled, intrinsic * 1.5)


def test_get_centroids_area_does_not_change_centroids(labels):
    element = labels["labels2d"]
    set_transformation(element, affine, "aligned")
    with_area = get_centroids(element, coordinate_system="aligned", return_area=True).compute()
    without = get_centroids(element, coordinate_system="aligned").compute()
    pd.testing.assert_frame_equal(with_area[["x", "y"]], without[["x", "y"]])


def test_get_centroids_invalid_element(images):
    # cannot compute centroids for images
    with pytest.raises(ValueError, match="Centroids are not supported for elements modeled by Image2DModel"):
        get_centroids(images["image2d"])

    # cannot compute centroids for tables
    N = 10
    adata = TableModel.parse(
        AnnData(X=RNG.random((N, N)), obs={"region": pd.Categorical(["dummy"] * N), "instance_id": np.arange(N)}),
        region="dummy",
        region_key="region",
        instance_key="instance_id",
    )
    with pytest.raises(ValueError, match=r"The object type <class 'anndata.*AnnData'> is not supported"):
        get_centroids(adata)


def test_get_centroids_invalid_coordinate_system(points):
    with pytest.raises(ValueError, match="No transformation to coordinate system"):
        get_centroids(points["points_0"], coordinate_system="invalid")


def _squares(index: list[int], z: bool = False):
    from geopandas import GeoDataFrame
    from shapely import box

    from spatialdata.models import ShapesModel

    gdf = GeoDataFrame(geometry=[box(0, 0, 10 * (i + 1), 10) for i in range(len(index))], index=index)
    if z:
        gdf["z"] = 1.0
    return ShapesModel.parse(gdf)


def test_get_centroids_shapes_area_duplicated_unsorted_index():
    # e.g. pd.concat of per-FOV tables that each start at 0
    element = _squares([0, 1, 2, 0, 1])
    centroids = get_centroids(element, return_area=True).compute()
    assert list(centroids.index) == [0, 1, 2, 0, 1]
    np.testing.assert_allclose(centroids["area"], element.geometry.area)
    np.testing.assert_allclose(centroids["x"], element.centroid.x)


def test_get_centroids_shapes_area_ignores_z_scale():
    # the area is planar, so a z scale must not change it
    element = _squares([0, 1], z=True)
    set_transformation(element, Scale([0.2, 0.2, 1.5], axes=("x", "y", "z")), "phys")
    area = get_centroids(element, coordinate_system="phys", return_area=True)["area"].compute()
    np.testing.assert_allclose(area, element.geometry.area * 0.04)


def test_get_centroids_area_column_last(labels):
    # coordinates come first, as without return_area, so positional access keeps working
    assert list(get_centroids(labels["labels2d"], return_area=True).columns) == ["x", "y", "area"]


@pytest.mark.parametrize("shapes_name", ["poly", "multipoly"])
def test_get_centroids_shapes_area_sheared(shapes, shapes_name: str):
    # a shear has off-diagonal terms, so only |det| (here 6), not the product of the diagonal (8), gives the area
    element = shapes[shapes_name]
    shear = Affine(
        np.array([[2.0, 1.0, 0.0], [2.0, 4.0, 0.0], [0.0, 0.0, 1.0]]), input_axes=("x", "y"), output_axes=("x", "y")
    )
    set_transformation(element, shear, "sheared")
    area = get_centroids(element, coordinate_system="sheared", return_area=True)["area"].compute().to_numpy()
    expected = transform(element, to_coordinate_system="sheared").geometry.area.to_numpy()
    np.testing.assert_allclose(area, expected)
    np.testing.assert_allclose(area, element.geometry.area.to_numpy() * 6.0)


# --- regressions from the review of #1338: centroids are means of the pixels' actual coordinate values ---


def _brute_force_centroids(xdata) -> pd.DataFrame:
    """Mean coordinate value per label, as the implementation before #1338 computed it."""
    arr = np.asarray(xdata.data)
    values = [
        xdata[d].to_numpy().astype(float) if d in xdata.coords else np.arange(xdata.sizes[d]) + 0.5 for d in xdata.dims
    ]
    grids = np.meshgrid(*values, indexing="ij")
    ids = np.unique(arr)
    return pd.DataFrame(
        {d: [g[arr == i].mean() for i in ids] for d, g in zip(xdata.dims, grids, strict=True)}, index=ids
    )


def _labels_for_coords_tests():
    rng = default_rng(3)
    arr = rng.integers(0, 4, (12, 15)).astype(np.uint16)
    return Labels2DModel.parse(arr, dims=("y", "x"), chunks=(5, 4))


def _check_against_brute_force(element):
    got = get_centroids(element, coordinate_system="global", return_background=True).compute()
    expected = _brute_force_centroids(element)
    np.testing.assert_allclose(got[["x", "y"]].to_numpy(), expected[["x", "y"]].to_numpy(), rtol=1e-10)


def test_get_centroids_labels_fancy_isel_coordinates():
    element = _labels_for_coords_tests()
    picked = element.isel(x=[0, 1, 2, 7, 8, 14], y=[0, 3, 4, 5, 11])  # irregular coordinate values
    _check_against_brute_force(picked)


def test_get_centroids_labels_float32_coordinates():
    element = _labels_for_coords_tests()
    element = element.assign_coords(x=(element.x * 0.1 + 1000).astype(np.float32))
    _check_against_brute_force(element)


def test_get_centroids_labels_tiny_uneven_steps():
    # steps of 1e-9 that are not even: must not be treated as a regular grid
    element = _labels_for_coords_tests()
    x = np.cumsum(np.where(np.arange(15) % 2, 1e-9, 3e-9))
    _check_against_brute_force(element.assign_coords(x=x))


def test_get_centroids_labels_without_coordinate_variables():
    # without coordinate variables, pixel i is at the index i (unchanged from before the chunk-wise statistics); the
    # default coordinates put it at i + 0.5. The pixel convention itself is left to a separate change.
    element = _labels_for_coords_tests()
    bare = element.drop_vars(["x", "y"])
    got = get_centroids(bare, return_background=True).compute()
    with_coords = get_centroids(element, return_background=True).compute()
    pd.testing.assert_frame_equal(got, with_coords - 0.5)
    single = Labels2DModel.parse(np.array([[1, 0], [0, 0]], dtype=np.uint8), dims=("y", "x")).drop_vars(["x", "y"])
    assert get_centroids(single).compute().loc[1].tolist() == [0.0, 0.0]


@pytest.mark.parametrize("axis", ["x", "y"])
def test_get_centroids_labels_zero_length_axis(axis):
    element = _labels_for_coords_tests().isel({axis: slice(0, 0)})
    assert len(get_centroids(element, return_area=True).compute()) == 0


@pytest.mark.parametrize(
    ("dtype", "values"),
    [(np.uint64, [2**53, 2**53 + 1, 2**53 + 2]), (np.int16, [-1, 0, 32767]), (np.int8, [-1, 0, 127])],
)
def test_get_centroids_labels_dtypes(dtype, values):
    arr = np.resize(np.array(values, dtype=dtype), (100, 101))  # one run per pixel: the bincount path
    element = Labels2DModel.parse(arr, dims=("y", "x"), chunks=-1)
    got = get_centroids(element, return_background=True, return_area=True).compute()
    assert got.index.tolist() == sorted(values)
    _check_against_brute_force(element)
