from __future__ import annotations
from collections.abc import Mapping
from dataclasses import dataclass
import itertools
import math
from typing import Any, Collection, Final, Literal, NewType, Sequence
from pandas.api.extensions import ExtensionDtype
import warnings

import xarray as xr
import xarray.indexes as xri
import numpy as np
import pandas as pd
from dask.dataframe import DataFrame as DaskDataFrame
from anndata import AnnData
from geopandas import GeoDataFrame

from spatialdata.models.models import validate_table_attr_keys
from spatialdata.models.types import ElementKey
from spatialdata.transformations._graph import (
    Axis,
    BaseTransformationEdge,
    CoordSystem,
    TransformationGraph,
)
from spatialdata.transformations._graph.edges.ngff_aligned_edges import PointArray
from spatialdata.transformations._graph.graph import AutoCreated, CsVert, Edge, Provenance

IndexOrCoord = xr.DataArray | xri.RangeIndex | xri.PandasIndex

def try_get_coords_or_index(array: xr.DataArray, axis: Axis) -> IndexOrCoord:
    coords_or_index =array.xindexes.get(axis.name) # pyright: ignore [reportUnknownMemberType, reportUnknownVariableType]
    if coords_or_index is None:
        coords_or_index = array.coords.get(axis.name) # pyright: ignore [reportUnknownMemberType, reportUnknownVariableType]
    if not isinstance(coords_or_index, IndexOrCoord):
        raise TypeError(f"Can't handle index for axis '{axis.name}' of type {type(coords_or_index)}") # pyright: ignore [reportUnknownArgumentType]
    return coords_or_index


class MultiscaleRaster:
    def __init__(
        self,
        original: xr.DataTree,
        scales: Sequence[xr.DataArray],
        intrinsic: CoordSystem,
        *,
        _private: Literal[True],
    ):
        self._original: Final[xr.DataTree] = original
        self._scales = scales
        self.intrinsic: Final[CoordSystem] = intrinsic
        super().__init__()

    def level_coords(self) -> Sequence[Mapping[Axis, IndexOrCoord]]:
        return [
            {ax: try_get_coords_or_index(img, ax) for ax in self.intrinsic.axes}
            for img in self._scales
        ]

    @property
    def dtype(self) -> np.dtype[Any]:
        return self._scales[0].dtype

    @classmethod
    def parse(cls, tree: xr.DataTree, intrinsic: CoordSystem) -> MultiscaleRaster:
        if len(tree.children) == 0:
            raise ValueError(f"No data in tree")
        scales: list[xr.DataArray] = []
        for scale_index, (scale_key, scale_tree) in enumerate(tree.children.items()):
            if scale_key != f"scale{scale_index}":
                raise ValueError(f"Expecting scales to bein order and named 'scaleN', found {scale_key} at index {scale_index}")
            image_key = "image"
            image = scale_tree.get(image_key)
            match image:
                case None | xr.DataTree():
                    raise ValueError(f"Expecting each scale to have a DataArray at 'image'")
                case xr.DataArray() as image:
                    pass
            for ax in intrinsic.axes:
                if ax.name not in image.dims:
                    raise ValueError(f"{scale_key}/{image_key} has no dimension named '{ax.name}'")
                coords_or_index = try_get_coords_or_index(image, ax)
                match coords_or_index:
                    case xr.DataArray():
                        coords_series = coords_or_index.to_series()
                    case xri.PandasIndex():
                        coords_series = coords_or_index.index
                    case xri.RangeIndex():
                        continue # always monotonic
                if not (coords_series.is_monotonic_increasing or coords_series.is_monotonic_decreasing):
                    raise ValueError(f"Coords for axis {ax.name} are not monotonic")
            scales.append(image)

        return MultiscaleRaster(original=tree, scales=scales, intrinsic=intrinsic, _private=True)

    def sel(self, axis: Axis, extent: Extent) -> MultiscaleRaster:
        """Crops every scale level to the pixels whose ``axis`` label lies in ``extent`` (bounds inclusive)."""
        assert axis in self.intrinsic.axes

        cropped_scales: list[xr.DataArray] = []
        for scale in self._scales:
            coords_or_index = try_get_coords_or_index(scale, axis)
            match coords_or_index:
                case xr.DataArray() as da:
                    increasing: bool = (da[0] < da[-1]).item()
                    start, stop = extent.to_start_stop(mode="increasing" if increasing else "decreasing")
                    cropped = scale.sel(indexers={axis.name: slice(start, stop)}) # pyright: ignore [reportUnknownMemberType]
                case xri.PandasIndex() as pd_idx:
                    increasing = pd_idx.index.is_monotonic_increasing
                    start, stop = extent.to_start_stop(mode="increasing" if increasing else "decreasing")
                    cropped = scale.sel(indexers={axis.name: slice(start, stop)}) # pyright: ignore [reportUnknownMemberType]
                case xri.RangeIndex() as range_index:
                    # RangeIndex needs `sel(..., method='nearest') which produces different results from DataArray and
                    # PandasIndex, so we have to derive the isel slice
                    isel_slice = extent.to_range_index_isel_slice(range_index)
                    cropped = scale.isel(indexers={axis.name: isel_slice})
            cropped_scales.append(cropped)

        return MultiscaleRaster(
            original=self._original,
            scales=cropped_scales,
            intrinsic=self.intrinsic,
            _private=True
        )

    def box_sel(self, box: AxisAlignedBoundingBox) -> MultiscaleRaster:
        raster = self
        for axis, extent in box.extents.items():
            raster = raster.sel(axis, extent)
        return raster

class Image:
    def __init__(self, raster: MultiscaleRaster) -> None:
        self._raster: Final[MultiscaleRaster] = raster
        super().__init__()

    @classmethod
    def parse(cls, img: xr.DataTree, intrinsic: CoordSystem) -> Image:
        return Image(MultiscaleRaster.parse(img, intrinsic))

    @property
    def intrinsic(self) -> CoordSystem:
        return self._raster.intrinsic

    @property
    def dtype(self) -> np.dtype[Any]:
        return self._raster.dtype

    def box_sel(self, box: AxisAlignedBoundingBox) -> Image:
        return Image(self._raster.box_sel(box))


class Label:
    def __init__(self, raster: MultiscaleRaster) -> None:
        self._raster: Final[MultiscaleRaster] = raster
        super().__init__()

    @classmethod
    def parse(cls, img: xr.DataTree, intrinsic: CoordSystem) -> Label:
        raster = MultiscaleRaster.parse(img, intrinsic)
        if raster.dtype not in [np.dtype("uint8"), np.dtype("uint16"), np.dtype("uint32"), np.dtype("uint64")]:
            raise TypeError("Expected labels to be integers")
        return Label(raster)

    @property
    def intrinsic(self) -> CoordSystem:
        return self._raster.intrinsic

    @property
    def dtype(self) -> np.dtype[Any]:
        return self._raster.dtype

    def box_sel(self, box: AxisAlignedBoundingBox) -> Label:
        return Label(self._raster.box_sel(box))


class Points:
    def __init__(
        self,
        points: DaskDataFrame,
        intrinisc: CoordSystem,
        feature_key: str | None,
        instance_key: str | None,
    ) -> None:
        self._points: Final[DaskDataFrame] = points
        self.intrinsic: Final[CoordSystem] = intrinisc
        self.feature_key: Final[str | None] = feature_key
        self.instance_key: Final[str | None] = instance_key
        super().__init__()

    @property
    def dtype(self) -> np.dtype[Any]:
        return self._points.index.dtype # pyright: ignore [reportUnknownMemberType, reportUnknownVariableType]

    @classmethod
    def parse(
        cls,
        data: DaskDataFrame,
        intrinsic: CoordSystem,
        *,
        feature_key: str | None,
        instance_key: str | None,
    ) -> Points:
        column_names = data.columns  # pyright: ignore [reportUnknownMemberType, reportUnknownVariableType]
        assert isinstance(column_names, Collection)
        for ax in intrinsic.axes_names:
            if ax not in column_names:
                raise ValueError(f"Axis {ax} is not in the data frame")
            # TODO: check why this can return int32 on windows.
            if data[ax].dtype not in [ # pyright: ignore [reportUnknownMemberType]
                np.int32,
                np.float32,
                np.float64,
                np.int64,
            ]:
                raise ValueError(f"Column `{ax}` must be of type `int` or `float`.")

        if feature_key is not None and feature_key not in column_names:
            raise ValueError(f"feature key '{feature_key}' is not a name of any column")
        if instance_key is not None and instance_key not in column_names:
            raise ValueError(f"instance key '{instance_key}' is not a name of any column")
        return Points(points=data, intrinisc=intrinsic, feature_key=feature_key, instance_key=instance_key)

    def box_sel(self, box: AxisAlignedBoundingBox) -> Points:
        raise NotImplementedError()


class Shape:
    def __init__(self, raw: GeoDataFrame, intrinsic: CoordSystem):
        self._shape = raw
        self.intrinsic: Final[CoordSystem] = intrinsic
        super().__init__()

    @property
    def dtype(self) -> np.dtype[Any] | ExtensionDtype:
        return self._shape.index.dtype

    @classmethod
    def parse(cls, raw: GeoDataFrame, csintrinsic: CoordSystem) -> Shape:
        # ShapesModel.validate(raw) # FIXME
        return Shape(raw, intrinsic=csintrinsic)

    def box_sel(self, box: AxisAlignedBoundingBox) -> Shape:
        raise NotImplementedError()


ObsColumnName = NewType("ObsColumnName", str)


class Table:
    def __init__(
        self,
        raw: AnnData,
        *,
        target_element_col_name: ObsColumnName,
        instance_id_col_name: ObsColumnName,
        all_referenced_elements: frozenset[ElementKey],
        _private: Literal[True],
    ):
        self._raw = raw
        self.target_element_col_name: Final[ObsColumnName] = target_element_col_name
        self.instance_id_col_name: Final[ObsColumnName] = instance_id_col_name
        self.all_referenced_elements: Final[frozenset[ElementKey]] = all_referenced_elements
        super().__init__()

    @property
    def instance_ids(self) -> pd.Series[Any] | xr.DataArray:
        return self._raw.obs[self.instance_id_col_name]

    @classmethod
    def parse(
        cls,
        *,
        adata: AnnData,
        target_element_col_name: ObsColumnName,
        instance_id_col_name: ObsColumnName,
    ) -> Table:
        if target_element_col_name not in adata.obs:
            raise ValueError(f"table obs does not contain column {target_element_col_name}")
        if instance_id_col_name not in adata.obs:
            raise ValueError(f"table obs does not contain column {instance_id_col_name}")
        if target_element_col_name == instance_id_col_name:
            raise ValueError(f"element_key_col_name and instance_id_col_name cannot be the same")

        if not isinstance(adata.obs, pd.DataFrame):
            raise TypeError(f"`adata.obs` must be a pandas DataFrame, got {type(adata.obs).__name__}.")
        validate_table_attr_keys(adata)

        grouped = adata.obs.groupby(target_element_col_name, observed=True)
        grouped_size = grouped.size()
        grouped_nunique = grouped.nunique()
        not_unique = grouped_size[grouped_size != grouped_nunique[instance_id_col_name]].index.tolist()
        if not_unique:
            raise ValueError(
                f"Instance ID column for element key(s) `{', '.join(not_unique)}` does not contain only unique values"
            )
        # Convert view to actual copy to avoid ImplicitModificationWarning when modifying .uns
        if adata.is_view:
            adata = adata.copy()
        if not isinstance(adata.obs[target_element_col_name].dtype, pd.CategoricalDtype):
            categorical_element_keys = pd.Categorical(adata.obs[target_element_col_name]) # type: ignore # FIXME?
            adata.obs[target_element_col_name] = categorical_element_keys

        all_referenced_elements = frozenset(ElementKey.from_str(raw_key) for raw_key in adata.obs[target_element_col_name])
        return Table(
            raw=adata,
            all_referenced_elements=all_referenced_elements,
            instance_id_col_name=instance_id_col_name,
            target_element_col_name=target_element_col_name,
            _private=True,
        )

    def box_sel(self, box: AxisAlignedBoundingBox) -> Table:
        raise NotImplementedError()


class Extent:
    start: float
    length: float

    def __init__(self, *, start: float, length: float):
        self.start = start
        self.length = length
        super().__init__()

    def __repr__(self) -> str:
        return f"<{self.__class__.__name__}(start={self.start}, length={self.length})>"

    @classmethod
    def from_min_max(cls, start: float, stop: float) -> Extent:
        minimum = min(start, stop)
        maximum = max(start,stop)
        return Extent(start=minimum, length=maximum-minimum)

    def to_start_stop(self, *, mode: Literal["increasing", "decreasing"]) -> tuple[float, float]:
        stop = self.start + self.length
        minimum = min(self.start, stop)
        maximum = max(self.start, stop)
        match mode:
            case "increasing":
                return minimum, maximum
            case "decreasing":
                return maximum, minimum

    @classmethod
    def from_range_index(cls, index: xri.RangeIndex) -> Extent:
        last_offset = max(0, index.size - 1)
        return Extent(
            start=index.start,
            length=last_offset * index.step,
        )

    def clamped(self, other: Extent) -> Extent | None:
        """Intersection of this extent with ``other`` (bounds inclusive), or ``None`` if they don't overlap."""
        self_start, self_stop = self.to_start_stop(mode="increasing")
        other_start, other_stop = other.to_start_stop(mode="increasing")

        left = max(self_start, other_start)
        right = min(self_stop, other_stop)
        if left > right:
            return None

        return Extent(start=left, length=right - left)

    def is_empty(self) -> bool:
        return self.length == 0

    def contains(self, point: float) -> bool:
        lo, hi = self.to_start_stop(mode="increasing")
        return lo <= point <= hi

    def contains_offset(self, offset: int, index: xri.RangeIndex) -> bool:
        index_value = index.start + offset * index.step
        return self.contains(index_value)

    def to_range_index_isel_slice(self, index: xri.RangeIndex) -> slice:
        clamped = self.clamped(Extent.from_range_index(index))
        if clamped is None:
            return slice(0, 0)
        left, right = clamped.to_start_stop(mode="increasing" if index.step > 0 else "decreasing")

        left_offset =  (left  - index.start).__truediv__(index.step).__floor__()
        right_offset = (right - index.start).__truediv__(index.step).__ceil__()

        def inside_clamped(offset: int) -> float:
            idx_value = index.start + offset * index.step
            return clamped.contains(idx_value)

        while left_offset <= right_offset and not inside_clamped(left_offset):
            left_offset += 1
        while right_offset >= left_offset and not inside_clamped(right_offset):
            right_offset -= 1

        return slice(left_offset, right_offset + 1)


@dataclass(frozen=True)
class AxisAlignedBoundingBox:
    extents: Mapping[Axis, Extent]

    def to_start_stop(self) -> tuple[Sequence[float], Sequence[float]]:
        start: list[float] = []
        stop: list[float] = []
        for _, ext in self.extents.items():
            sta, sto = ext.to_start_stop(mode="increasing")
            start.append(sta)
            stop.append(sto)
        return start, stop

    def box_corners(self) -> PointArray:
        minimum, maximum = self.to_start_stop()
        box_corners = list(itertools.product(*zip(minimum, maximum)))
        return PointArray(
            points_by_axes=np.asarray(box_corners),
            axes=list(self.extents.keys()),
        )

    def transformed(self, transf: BaseTransformationEdge) -> AxisAlignedBoundingBox:
        assert set(self.extents.keys()) == set(transf.input.axes)

        box_corners = self.box_corners()
        affine = transf.to_affine() # FIXME: just apply the transform directly
        transformed_corners = affine.transform_labeled_points(box_corners)
        transformed_corners_xa = transformed_corners.as_xarray(points_dim_name="points", axes_dim_name="axes")
        transformed_min: list[float] = transformed_corners_xa.min(dim="points").values.tolist()
        transformed_max: list[float] = transformed_corners_xa.max(dim="points").values.tolist()

        new_extents = {
            axis: Extent.from_min_max(tmin, tmax)
            for axis, tmin, tmax in zip(transformed_corners.axes, transformed_min, transformed_max)
        }
        return AxisAlignedBoundingBox(extents=new_extents)


class SpatialDataCore:
    _graph: TransformationGraph

    _images: dict[ElementKey, Image]
    _labels: dict[ElementKey, Label]
    _points: dict[ElementKey, Points]
    _shapes: dict[ElementKey, Shape]
    _tables: dict[ElementKey, Table]

    _intrinsics: dict[ElementKey, CsVert]

    def __init__(
        self,
        _private: Literal[True],
        graph: TransformationGraph,
        images: Mapping[ElementKey, Image],
        labels: Mapping[ElementKey, Label],
        points: Mapping[ElementKey, Points],
        shapes: Mapping[ElementKey, Shape],
        tables: Mapping[ElementKey, Table],
        intrinsics: Mapping[ElementKey, CsVert],
    ) -> None:
        self._graph = graph

        self._images = dict(images)
        self._labels = dict(labels)
        self._points = dict(points)
        self._shapes = dict(shapes)
        self._tables = dict(tables)

        self._intrinsics = dict(intrinsics)
        super().__init__()

    @classmethod
    def empty(cls) -> SpatialDataCore:
        return SpatialDataCore(
            graph=TransformationGraph(),
            images={}, intrinsics={}, labels={}, points={}, shapes={}, tables={},
            _private=True
        )

    @property
    def _registries(self) -> tuple[
        dict[ElementKey, Image],
        dict[ElementKey, Label],
        dict[ElementKey, Points],
        dict[ElementKey, Shape],
        dict[ElementKey, Table],
    ]:
        return (self._images, self._labels, self._points, self._shapes, self._tables)

    def add_spatial_element(
        self,
        key: ElementKey,
        element: Image | Label | Points | Shape,
    ) -> CsVert:
        if key in self._intrinsics:
            raise KeyError(f"key already used") # FIXME: custom exception
        cs_vert = self.add_cs(cs=element.intrinsic, provenance=AutoCreated(key))
        self._intrinsics[key] = cs_vert
        match element:
            case Image():
                self._images[key] = element
            case Label():
                self._labels[key] = element
            case Points():
                self._points[key] = element
            case Shape():
                self._shapes[key] = element
        return cs_vert

    def add_spatial_element_into(
        self,
        key: ElementKey,
        element: Image | Label | Points | Shape,
        *,
        cs_vert: CsVert,
    ):
        self._graph.assert_coordinate_system_exists(cs_vert)
        if element.intrinsic != cs_vert.coord_system:
            raise ValueError(f"Target coordinate system vert does not match element's intrinsic")
        if key in self._intrinsics:
            raise KeyError(f"key already used") # FIXME: custom exception
        self._intrinsics[key] = cs_vert
        match element:
            case Image():
                self._images[key] = element
            case Label():
                self._labels[key] = element
            case Points():
                self._points[key] = element
            case Shape():
                self._shapes[key] = element

    def add_table(self, key: ElementKey, table: Table):
        for element_key in table.all_referenced_elements:
            if img := self._images.get(element_key):
                dtype = img.dtype
            elif label := self._labels.get(element_key):
                dtype = label.dtype
            elif points := self._points.get(element_key):
                dtype = points.dtype
            elif shape := self._shapes.get(element_key):
                dtype = shape.dtype
            elif element_key in self._tables:
                raise TypeError(f"Can't annotate a table with another table. Target element: {element_key}")
            else:
                warnings.warn(
                    f"The table is annotating {element_key}, which is not present in the SpatialData object.",
                    UserWarning,
                    stacklevel=2,
                )
                continue
            if dtype != table.instance_ids.dtype:
                raise TypeError(f"dtype of instance ID column ('{table.instance_id_col_name}') doesn't match dtype of {element_key}")

        # FIXME: check for key existence in other registries, remove and fix as needed
        self._tables[key] = table

    def get_image(self, key: ElementKey) -> Image | None:
        return self._images[key]

    def get_label(self, key: ElementKey) -> Label | None:
        return self._labels[key]

    def add_cs(self, cs: CoordSystem, provenance: Provenance) -> CsVert:
        return self._graph.add_vert(cs=cs, provenance=provenance)

    def add_transformation(self, *, source: CsVert, target: CsVert, transf: BaseTransformationEdge, name: str | None):
        self._graph.add_edge(source=source, target=target, transformation=transf, name=name)

    def remove_element(self, key: ElementKey) -> None:
        """
        Removes an element. Also removes its intrinsic coordinate system if it's unsed and
        had been auto-created.
        """
        for elements_dict in self._registries:
            # FIXME: fix dangling references in talbes and such?
            if element := elements_dict.pop(key, None):
                break
        else:
            raise KeyError(f"Not found: {key}. This is a bug in SpatialData")

        if isinstance(element, Table):
            return

        intrinsic = self._intrinsics.pop(key)
        if not isinstance(intrinsic.provenance, AutoCreated):
            return
        if any(cs == intrinsic for cs in self._intrinsics.values()):
            return
        self._graph.remove_vert(intrinsic)

    def has_key(self, key: ElementKey) -> bool:
        return any(key in registry for registry in self._registries)

    def remove_transformation(self, transformation: Edge) -> None:
        self._graph.remove_transformation(transformation)
        self._graph.verts().auto_created().isolated().drop()

    def remove_all_outgoing_transformations(self, *, origin: CsVert) -> None:
        self._graph.assert_coordinate_system_exists(origin)
        for edge in self._graph.edges(fro=origin).collect(list):
            self._graph.remove_transformation(edge)
        self._graph.verts().auto_created().isolated().drop()

    def remove_all_incoming_transformations(self, target: CsVert) -> None:
        self._graph.assert_coordinate_system_exists(target)
        for edge in self._graph.edges(to=target).collect(list):
            self._graph.remove_transformation(edge)
        self._graph.verts().auto_created().isolated().drop()

    def bounding_box_query(self, target: CsVert, box: AxisAlignedBoundingBox) -> SpatialDataCore:
        self._graph.assert_coordinate_system_exists(target)
        # FIXME: could we tie bounding box directly with CsVert ?
        if set(box.extents.keys()) != set(target.coord_system.axes):
            raise ValueError(f"bounding box and target coordinate system don't have the same axes")

        images: dict[ElementKey, Image] = {}
        labels: dict[ElementKey, Label] = {}
        points: dict[ElementKey, Points] = {}
        shapes: dict[ElementKey, Shape] = {}
        tables: dict[ElementKey, Table] = {}

        for registry in self._registries:
            for element_key, element in registry.items():
                if isinstance(element, Table):
                    raise NotImplementedError()

                intrinsic = self._intrinsics[element_key]
                target_to_intrinsic = self._graph.shortest_paths(fro=target, to=intrinsic).first()
                if target_to_intrinsic is not None:
                    transform_to_intrinsic = target_to_intrinsic.to_transform()
                else:
                    intrinsic_to_target = self._graph.shortest_paths(fro=intrinsic, to=target).first()
                    if intrinsic_to_target is None:
                        raise ValueError(f"There is no transformation path between target and {element_key} intrinsic")
                    transform_to_intrinsic = intrinsic_to_target.to_transform().inverse()
                    if transform_to_intrinsic is None:
                        raise ValueError(f"Only path between target and {element_key} is reverse, but transformations are not invertible")

                intrinsic_box = box.transformed(transform_to_intrinsic)
                cropped = element.box_sel(intrinsic_box)
                match cropped:
                    case Image():
                        images[element_key] = cropped
                    case Label():
                        labels[element_key] = cropped
                    case Points():
                        points[element_key] = cropped
                    case Shape():
                        shapes[element_key] = cropped

        return SpatialDataCore(
            graph=self._graph.clone(),
            images=images, labels=labels, points=points, shapes=shapes, tables=tables,
            intrinsics=dict(self._intrinsics),
            _private=True
        )
