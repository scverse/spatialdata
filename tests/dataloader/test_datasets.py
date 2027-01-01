from __future__ import annotations

import numpy as np
import pytest
from geopandas import GeoDataFrame
from shapely import Point, box

from spatialdata import SpatialData, deepcopy
from spatialdata.dataloader import ImageTilesDataset
from spatialdata.datasets import blobs_annotating_element
from spatialdata.models import Image2DModel, ShapesModel
from spatialdata.testing import assert_spatial_data_objects_are_identical
from spatialdata.transformations import BaseTransformation, Identity, Scale, Sequence, Translation

IMAGE = np.arange(100 * 100).reshape(1, 100, 100)


def _image_and_regions(
    geometry: str, regions_transformation: BaseTransformation, image_transformation: BaseTransformation
) -> SpatialData:
    """Two regions centered in (10, 10) and (20, 20), either circles of radius 2 and 4 or squares with the same areas."""
    if geometry == "circle":
        regions = GeoDataFrame({"radius": [2.0, 4.0]}, geometry=[Point(10, 10), Point(20, 20)])
    else:
        halves = np.sqrt(np.pi) * np.array([1, 2])
        regions = GeoDataFrame(
            geometry=[box(c - half, c - half, c + half, c + half) for c, half in zip((10, 20), halves, strict=True)]
        )
    return SpatialData.init_from_elements(
        {
            "image": Image2DModel.parse(IMAGE, dims=("c", "y", "x"), transformations={"global": image_transformation}),
            "regions": ShapesModel.parse(regions, transformations={"global": regions_transformation}),
        }
    )


class TestImageTilesDataset:
    @pytest.mark.parametrize("image_element", ["blobs_image", "blobs_multiscale_image"])
    @pytest.mark.parametrize(
        "regions_element",
        ["blobs_labels", "blobs_multiscale_labels", "blobs_circles", "blobs_polygons", "blobs_multipolygons"],
    )
    @pytest.mark.parametrize("table", [True, False])
    def test_validation(self, sdata_blobs, image_element: str, regions_element: str, table: bool):
        if table:
            sdata = blobs_annotating_element(regions_element)
        else:
            sdata = sdata_blobs
            del sdata_blobs.tables["table"]
        _ = ImageTilesDataset(
            sdata=sdata,
            regions_to_images={regions_element: image_element},
            regions_to_coordinate_systems={regions_element: "global"},
            table_name="table" if table else None,
            return_annotations="instance_id" if table else None,
        )

    @pytest.mark.parametrize(
        "regions_element",
        ["blobs_circles", "blobs_polygons", "blobs_multipolygons", "blobs_labels", "blobs_multiscale_labels"],
    )
    @pytest.mark.parametrize("rasterize", [True, False])
    def test_default(self, sdata_blobs, regions_element, rasterize):
        rasterize_kwargs = {"target_unit_to_pixels": 2} if rasterize else {}

        sdata = blobs_annotating_element(regions_element)
        ds = ImageTilesDataset(
            sdata=sdata,
            rasterize=rasterize,
            regions_to_images={regions_element: "blobs_image"},
            regions_to_coordinate_systems={regions_element: "global"},
            rasterize_kwargs=rasterize_kwargs,
            table_name="table",
        )

        sdata_tile = ds[0]
        tile = sdata_tile.images.values().__iter__().__next__()

        if regions_element == "blobs_circles":
            if rasterize:
                assert tile.shape == (3, 20, 20)
            else:
                assert tile.shape == (3, 10, 10)
        elif regions_element == "blobs_polygons":
            if rasterize:
                assert tile.shape == (3, 6, 6)
            else:
                assert tile.shape == (3, 3, 3)
        elif regions_element == "blobs_multipolygons":
            if rasterize:
                assert tile.shape == (3, 9, 9)
            else:
                assert tile.shape == (3, 5, 4)
        elif regions_element == "blobs_labels" or regions_element == "blobs_multiscale_labels":
            if rasterize:
                assert tile.shape == (3, 16, 16)
            else:
                assert tile.shape == (3, 8, 8)
        else:
            raise ValueError(f"Unexpected regions_element: {regions_element}")

        # extent has units in pixel so should be the same as tile shape
        if rasterize:
            assert round(ds.tiles_coords.extent.unique()[0] * 2) == tile.shape[1]
        else:
            # here we have a tolerance of 1 pixel because the size of the tile depends on the values of the centroids
            # and of the extenta and here we keep the test simple.
            # For example, if the centroid is 0.5 and the extent is 0.1, the tile will be 1 pixel since the extent will
            # span 0.4 to 0.6; but if the centroid is 0.95 now the tile will be 2 pixels
            assert np.ceil(ds.tiles_coords.extent.unique()[0]) in [tile.shape[1], tile.shape[1] + 1]
        assert np.all(sdata_tile["table"].obs.columns == ds.sdata["table"].obs.columns)
        assert list(sdata_tile.images.keys())[0] == "blobs_image"

    @pytest.mark.parametrize(
        "regions_element",
        ["blobs_circles", "blobs_polygons", "blobs_multipolygons", "blobs_labels", "blobs_multiscale_labels"],
    )
    @pytest.mark.parametrize("return_annot", [None, "region", ["region", "instance_id"]])
    def test_return_annot(self, sdata_blobs, regions_element, return_annot):
        sdata = blobs_annotating_element(regions_element)
        ds = ImageTilesDataset(
            sdata=sdata,
            regions_to_images={regions_element: "blobs_image"},
            regions_to_coordinate_systems={regions_element: "global"},
            return_annotations=return_annot,
            table_name="table",
        )
        if return_annot is None:
            sdata_tile = ds[0]
            tile = sdata_tile["blobs_image"]
        else:
            tile, annot = ds[0]
        if regions_element == "blobs_circles":
            assert tile.shape == (3, 10, 10)
        elif regions_element == "blobs_polygons":
            assert tile.shape == (3, 3, 3)
        elif regions_element == "blobs_multipolygons":
            assert tile.shape == (3, 5, 4)
        elif regions_element == "blobs_labels" or regions_element == "blobs_multiscale_labels":
            assert tile.shape == (3, 8, 8)
        else:
            raise ValueError(f"Unexpected regions_element: {regions_element}")
        # extent has units in pixel so should be the same as tile shape
        # see comment in the test above explaining why we have a tolerance of 1 pixel
        assert np.ceil(ds.tiles_coords.extent.unique()[0]) in [tile.shape[1], tile.shape[1] + 1]
        if return_annot is not None:
            return_annot = [return_annot] if isinstance(return_annot, str) else return_annot
            assert annot.shape[1] == len(return_annot)

    @pytest.mark.parametrize("rasterize", [True, False])
    @pytest.mark.parametrize("return_annot", [None, "region"])
    def test_multiscale_images(self, sdata_blobs, rasterize: bool, return_annot):
        sdata = blobs_annotating_element("blobs_circles")
        ds = ImageTilesDataset(
            sdata=sdata,
            regions_to_images={"blobs_circles": "blobs_multiscale_image"},
            regions_to_coordinate_systems={"blobs_circles": "global"},
            rasterize=rasterize,
            return_annotations=return_annot,
            table_name="table" if return_annot is not None else None,
            rasterize_kwargs={"target_unit_to_pixels": 1} if rasterize else None,
        )
        if return_annot is None:
            sdata_tile = ds[0]
            tile = sdata_tile["blobs_multiscale_image"]
        else:
            tile, annot = ds[0]
        assert tile.shape == (3, 10, 10)

    @pytest.mark.parametrize("rasterize", [True, False])
    @pytest.mark.parametrize("geometry", ["circle", "square"])
    @pytest.mark.parametrize(
        ("transformation", "centers", "diameters"),
        [
            (Translation([5, 7], axes=("x", "y")), [(15, 17), (25, 27)], [4, 8]),
            (Scale([2, 2], axes=("x", "y")), [(20, 20), (40, 40)], [8, 16]),
            (
                Sequence([Scale([2, 2], axes=("x", "y")), Translation([5, 7], axes=("x", "y"))]),
                [(25, 27), (45, 47)],
                [8, 16],
            ),
            # the circles become ellipses; transform() scales the radius by the average of the two factors
            (Scale([2, 3], axes=("x", "y")), [(20, 30), (40, 60)], [10, 20]),
        ],
        ids=["translation", "scale", "scale_translation", "anisotropic_scale"],
    )
    @pytest.mark.parametrize(
        "tile_size", [{"tile_scale": 1}, {"tile_scale": 3}, {"tile_dim_in_units": 6}], ids=["1x", "3x", "units"]
    )
    def test_tile_size_is_in_target_units(self, rasterize, geometry, transformation, centers, diameters, tile_size):
        ds = ImageTilesDataset(
            sdata=_image_and_regions(geometry, transformation, Identity()),
            regions_to_images={"regions": "image"},
            regions_to_coordinate_systems={"regions": "global"},
            rasterize=rasterize,
            rasterize_kwargs={"target_unit_to_pixels": 1} if rasterize else {},
            **tile_size,
        )
        extents = [tile_size.get("tile_dim_in_units", d * tile_size.get("tile_scale", 1)) for d in diameters]
        np.testing.assert_allclose(
            ds.tiles_coords[["x", "y", "extent", "minx", "miny", "maxx", "maxy"]],
            [
                [x, y, extent, x - extent / 2, y - extent / 2, x + extent / 2, y + extent / 2]
                for (x, y), extent in zip(centers, extents, strict=True)
            ],
        )

        # one pixel is one target unit, so a tile is a plain crop of the image (pixel centers are at 0.5, 1.5, ...)
        pixel_centers = np.arange(100) + 0.5
        for i, ((x, y), extent) in enumerate(zip(centers, extents, strict=True)):
            rows, columns = (np.flatnonzero(np.abs(pixel_centers - c) <= extent / 2) for c in (y, x))
            np.testing.assert_array_equal(ds[i]["image"].to_numpy(), IMAGE[:, rows][:, :, columns])

    def test_tile_size_with_scaled_image(self):
        # both the regions and the image are scaled: the tiles span 16 to 24 and 32 to 48 target units, which are pixels
        # 32 to 48 and 64 to 96
        ds = ImageTilesDataset(
            sdata=_image_and_regions("circle", Scale([2, 2], axes=("x", "y")), Scale([0.5, 0.5], axes=("x", "y"))),
            regions_to_images={"regions": "image"},
            regions_to_coordinate_systems={"regions": "global"},
        )
        np.testing.assert_array_equal(ds[0]["image"].to_numpy(), IMAGE[:, 32:48, 32:48])
        np.testing.assert_array_equal(ds[1]["image"].to_numpy(), IMAGE[:, 64:96, 64:96])

    @pytest.mark.parametrize("rasterize", [True, False])
    @pytest.mark.parametrize("value", [0, -1])
    @pytest.mark.parametrize("parameter", ["tile_scale", "tile_dim_in_units"])
    def test_tile_size_must_be_positive(self, rasterize, value, parameter):
        with pytest.raises(ValueError, match="must be positive"):
            ImageTilesDataset(
                sdata=_image_and_regions("circle", Identity(), Identity()),
                regions_to_images={"regions": "image"},
                regions_to_coordinate_systems={"regions": "global"},
                rasterize=rasterize,
                **{parameter: value},
            )

    @pytest.mark.parametrize("rasterize", [True, False])
    @pytest.mark.parametrize("tile_size", [{"tile_scale": 3}, {"tile_dim_in_units": 6}], ids=["scale", "units"])
    def test_sdata_is_not_modified(self, rasterize, tile_size):
        sdata = blobs_annotating_element("blobs_circles")
        original = deepcopy(sdata)
        ImageTilesDataset(
            sdata=sdata,
            regions_to_images={"blobs_circles": "blobs_image"},
            regions_to_coordinate_systems={"blobs_circles": "global"},
            rasterize=rasterize,
            table_name="table",
            **tile_size,
        )
        assert_spatial_data_objects_are_identical(sdata, original)
