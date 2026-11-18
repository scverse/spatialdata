from __future__ import annotations

import hashlib
import json
import os
import warnings
from collections.abc import Generator, Iterable, Mapping
from itertools import chain
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, cast

import pandas as pd
import zarr
from anndata import AnnData
from annsel.core.typing import Predicates
from dask.dataframe import DataFrame as DaskDataFrame
from dask.dataframe import Scalar
from geopandas import GeoDataFrame
from shapely import MultiPolygon, Polygon
from upath import UPath
from xarray import DataArray, DataTree
from zarr.errors import GroupNotFoundError

from spatialdata._core._elements import Images, Labels, Points, Shapes, Tables
from spatialdata._core.transformation_manager import TransformationsFacade
from spatialdata._core.validation import (
    check_all_keys_case_insensitively_unique,
    check_target_region_column_symmetry,
    check_valid_name,
    raise_validation_errors,
    validate_table_attr_keys,
)
from spatialdata._logging import logger
from spatialdata._types import ArrayLike, JSONValue, Raster_T
from spatialdata._utils import _deprecation_alias
from spatialdata.models import (
    Image2DModel,
    Image3DModel,
    Labels2DModel,
    Labels3DModel,
    PointsModel,
    ShapesModel,
    SpatialElement,
    TableModel,
    convert_region_column_to_categorical,
    get_axes_names,
    get_model,
    get_table_keys,
    set_channel_names,
)
from spatialdata.transformations import BaseTransformation, get_transformation
from spatialdata.transformations._graph import infer_instrinsic_coordinate_system_from_attrs
from spatialdata.transformations._graph.graph import AutoCreated

if TYPE_CHECKING:
    from pandas._typing import DtypeObj

    from spatialdata._core.query.spatial_query import BaseSpatialRequest
    from spatialdata._io.format import (
        SpatialDataContainerFormatType,
        SpatialDataFormatType,
    )


class SpatialData:
    """
    The SpatialData object.

    The SpatialData object is a modular container for arbitrary combinations of SpatialElements and annotation tables.
    The elements can be accesses separately and are stored as standard types (:class:`anndata.AnnData`,
    :class:`geopandas.GeoDataFrame`, :class:`xarray.DataArray`).

    The elements need to pass a validation step. To construct valid elements you can use the parsers that we
    provide:

        - :class:`~spatialdata.Image2DModel`,
        - :class:`~spatialdata.Image3DModel`,
        - :class:`~spatialdata.Labels2DModel`,
        - :class:`~spatialdata.Labels3DModel`,
        - :class:`~spatialdata.PointsModel`,
        - :class:`~spatialdata.ShapesModel`,
        - :class:`~spatialdata.TableModel`

    Parameters
    ----------
    images
        Dict of 2D and 3D image elements. The following parsers are available: :class:`~spatialdata.Image2DModel`,
        :class:`~spatialdata.Image3DModel`.
    labels
        Dict of 2D and 3D labels elements. Labels are regions, they can't contain annotation, but they can be
        annotated by a table. The following parsers are available: :class:`~spatialdata.Labels2DModel`,
        :class:`~spatialdata.Labels3DModel`.
    points
        Dict of points elements. Points can contain annotations. The following parsers is available:
        :class:`~spatialdata.PointsModel`.
    shapes
        Dict of 2D shapes elements (circles, polygons, multipolygons).
        Shapes are regions, they can't contain annotation, but they can be annotated by a table.
        The following parsers are available: :class:`~spatialdata.ShapesModel`.
    table
        AnnData table containing annotations for regions (labels and shapes). The following parsers is
        available: :class:`~spatialdata.TableModel`.

    Notes
    -----
    The SpatialElements are stored with standard types:

        - images and labels are stored as :class:`xarray.DataArray` or :class:`datatree.DataTree` objects.
        - points are stored as :class:`dask.dataframe.DataFrame` objects.
        - shapes are stored as :class:`geopandas.GeoDataFrame`.
        - the table are stored as :class:`anndata.AnnData` objects,  with the spatial coordinates stored in the obsm
            slot.

    The table can annotate regions (shapes or labels) and can be used to store additional information.
    Points are not regions but 0-dimensional locations. They can't be annotated by a table, but they can store
    annotation directly.
    """

    def __init__(
        self,
        images: dict[str, Raster_T] | None = None,
        labels: dict[str, Raster_T] | None = None,
        points: dict[str, DaskDataFrame] | None = None,
        shapes: dict[str, GeoDataFrame] | None = None,
        tables: dict[str, AnnData] | Tables | None = None,
        attrs: Mapping[str, JSONValue] | None = None,
    ) -> None:
        self._path: Path | None = None

        self._shared_keys: set[str | None] = set()
        self._images: Images = Images(shared_keys=self._shared_keys)
        self._labels: Labels = Labels(shared_keys=self._shared_keys)
        self._points: Points = Points(shared_keys=self._shared_keys)
        self._shapes: Shapes = Shapes(shared_keys=self._shared_keys)
        self._tables: Tables = Tables(shared_keys=self._shared_keys)
        self.attrs = attrs if attrs else {}  # type: ignore[assignment]
        self.transformations = TransformationsFacade()

        element_names = list(chain.from_iterable([e.keys() for e in [images, labels, points, shapes] if e is not None]))

        if len(element_names) != len(set(element_names)):
            duplicates = {x for x in element_names if element_names.count(x) > 1}
            raise KeyError(
                f"Element names must be unique. The following element names are used multiple times: {duplicates}"
            )

        with raise_validation_errors(
            title="Cannot construct SpatialData object, input contains invalid elements.\n"
            "For renaming, please see the discussion here https://github.com/scverse/spatialdata/discussions/707 .",
            exc_type=(ValueError, KeyError),
        ) as collect_error:
            if images is not None:
                for k, image in images.items():
                    with collect_error(location=("images", k)):
                        self.images[k] = image

            if labels is not None:
                for k, labels_element in labels.items():
                    with collect_error(location=("labels", k)):
                        self.labels[k] = labels_element

            if shapes is not None:
                for k, shapes_element in shapes.items():
                    with collect_error(location=("shapes", k)):
                        self.shapes[k] = shapes_element

            if points is not None:
                for k, points_element in points.items():
                    with collect_error(location=("points", k)):
                        self.points[k] = points_element

            if tables is not None:
                for k, table in tables.items():
                    with collect_error(location=("tables", k)):
                        self.validate_table_in_spatialdata(table)
                        self.tables[k] = table

        # to be deleted later, when cleaning up parts that rely on transformation info in attrs
        for element_set in (images, labels, shapes, points):
            if element_set is not None:
                for element_key, element in element_set.items():
                    self.transformations._add_new_element_to_graph_creating_default_cs(
                        new_element=element, new_element_key=element_key
                    )

        all_element_dict = (images or {}) | (labels or {}) | (shapes or {}) | (points or {})
        elements_grouped_by_transformations = self.group_elements_by_target_cs(all_element_dict.keys())

        for target_cs_name, element_name_transformation_config in elements_grouped_by_transformations.items():
            self.transformations.set_transformations_from_elements_to_common_cs(
                target_cs_name=target_cs_name,
                element_name_transformation_config=element_name_transformation_config,
            )

    def group_elements_by_target_cs(
        self, spatial_element_names: Iterable[str]
    ) -> dict[str, dict[str, BaseTransformation]]:
        """
        Groups SpatialElement objects by target coordinate systems

        Based on the transformation information in their .attrs

        Parameters
        ----------
        spatial_element_names
            names of SpatialElement objects

        Returns
        -------
        dictionary with target coordinate systems as keys and element-wise transformation information as values.
        These values are themselves dictionaries with element_names as keys and transformation objects mapping
        element to the corresponding target coordinate system as values
        """
        spatial_elements_grouped_by_transformations: dict[str, dict[str, BaseTransformation]] = {}
        for element_name in spatial_element_names:
            element = self.get(element_name)
            if (element is not None) and isinstance(element, SpatialElement):
                transformations_config = get_transformation(element, get_all=True)
                for target_cs_name, transformation_object in transformations_config.items():
                    if target_cs_name in spatial_elements_grouped_by_transformations:
                        spatial_elements_grouped_by_transformations[target_cs_name][element_name] = (
                            transformation_object
                        )
                    else:
                        spatial_elements_grouped_by_transformations[target_cs_name] = {
                            element_name: transformation_object
                        }

        return spatial_elements_grouped_by_transformations

    def add_new_element_to_graph_creating_default_cs(self, key: str, element: SpatialElement) -> None:
        """
        Add a new element to the transformation graph with a default coordinate system.

        Parameters
        ----------
        element
            The spatial element to add to the graph.
        key
            The key/name to use for the new element in the graph.
        """
        element_cs = infer_instrinsic_coordinate_system_from_attrs(element)
        cs_name = f"{key}__inferred_intrinsic"
        cs_vert = self.transformations.add_cs(cs=element_cs, provenance=AutoCreated(name=cs_name))
        self[key] = element


    def validate_table_in_spatialdata(self, table: AnnData) -> None:
        """
        Validate the presence of the annotation target of a SpatialData table in the SpatialData object.

        This method validates a table in the SpatialData object to ensure that if annotation metadata is present, the
        annotation target (SpatialElement) is present in the SpatialData object, the dtypes of the instance key column
        in the table and the annotation target do not match. Otherwise, a warning is raised.

        Parameters
        ----------
        table
            The table potentially annotating a SpatialElement

        Raises
        ------
        UserWarning
            If the table is annotating elements not present in the SpatialData object.
        UserWarning
            The dtypes of the instance key column in the table and the annotation target do not match.
        """
        TableModel.validate(table)
        if TableModel.ATTRS_KEY in table.uns:
            region, _, instance_key = get_table_keys(table)
            region = region if isinstance(region, list) else [region]
            for r in region:
                element = self.get(r)
                if element is None:
                    warnings.warn(
                        f"The table is annotating {r!r}, which is not present in the SpatialData object.",
                        UserWarning,
                        stacklevel=2,
                    )
                elif isinstance(element, AnnData):
                    raise TypeError(f"The table is annotating {r!r}, which is itself a table.")
                else:
                    dtype: DtypeObj
                    if isinstance(element, DataArray):
                        dtype = element.dtype
                    elif isinstance(element, DataTree):
                        dtype = element.scale0.ds.dtypes["image"]
                    else:
                        dtype = element.index.dtype
                    instance_dtype = self.get_instance_key_column(table).dtype
                    # Only a string vs non-string mismatch is an error: string ids may be stored as `object` or
                    # as a pandas string dtype (the default with pandas>=3) depending on the reader.
                    if pd.api.types.is_string_dtype(dtype) != pd.api.types.is_string_dtype(instance_dtype):
                        raise TypeError(
                            f"Table instance_key column ({instance_key}) has a dtype "
                            f"({instance_dtype}) that does not match the dtype of the indices of "
                            f"the annotated element ({dtype})."
                        )

    @staticmethod
    def get_annotated_regions(table: AnnData) -> list[str]:
        """
        Get the regions annotated by a table.

        Parameters
        ----------
        table
            The AnnData table for which to retrieve annotated regions.

        Returns
        -------
        The annotated regions.
        """
        from spatialdata.models.models import (
            _get_region_metadata_from_region_key_column,
        )

        return _get_region_metadata_from_region_key_column(table)

    @staticmethod
    def get_region_key_column(table: AnnData) -> pd.Series:
        """Get the column of table.obs containing per row the region annotated by that row.

        Parameters
        ----------
        table
            The AnnData table.

        Returns
        -------
        The region key column.

        Raises
        ------
        KeyError
            If the region key column is not found in table.obs.
        """
        _, region_key, _ = get_table_keys(table)
        column = table.obs.get(region_key)
        if column is None:
            raise KeyError(f"{region_key} is set as region key column. However the column is not found in table.obs.")
        if not isinstance(column, pd.Series):
            raise TypeError(f"`table.obs[{region_key!r}]` must be a pandas Series, got {type(column).__name__}.")
        return column

    @staticmethod
    def get_instance_key_column(table: AnnData) -> pd.Series:
        """
        Return the instance key column in table.obs containing for each row the instance id of that row.

        Parameters
        ----------
        table
            The AnnData table.

        Returns
        -------
        The instance key column.

        Raises
        ------
        KeyError
            If the instance key column is not found in table.obs.

        """
        _, _, instance_key = get_table_keys(table)
        column = table.obs.get(instance_key)
        if column is None:
            raise KeyError(
                f"{instance_key} is set as instance key column. However the column is not found in table.obs."
            )
        if not isinstance(column, pd.Series):
            raise TypeError(f"`table.obs[{instance_key!r}]` must be a pandas Series, got {type(column).__name__}.")
        return column

    def set_channel_names(self, element_name: str, channel_names: str | list[str], write: bool = False) -> None:
        """Set the channel names for an image `SpatialElement` in the `SpatialData` object.

        This method will overwrite the element in memory with the same element, but with new channel names.
        If 'write` is 'True', this method assumes that the `SpatialData` object and the element are already stored on
        disk as it will also overwrite the channel names metadata on disk. If you do not want to overwrite the element
        on disk, or it is not stored, set `write` to False (default).

        Parameters
        ----------
        element_name
            Name of the image `SpatialElement`.
        channel_names
            The channel names to be assigned to the c dimension of the image `SpatialElement`.
        write
            Whether to overwrite the channel metadata on disk (lightweight operation). This will not rewrite the pixel
            data itself (heavy operation).
        """
        self.images[element_name] = set_channel_names(self.images[element_name], channel_names)
        if write:
            self.write_channel_names(element_name)

    @staticmethod
    def _set_table_annotation_target(
        table: AnnData,
        region: str | pd.Series | list[str],
        region_key: str,
        instance_key: str,
    ) -> None:
        """
        Set the SpatialElement annotation target of an AnnData table.

        This method sets the target annotation element of a table  based on the specified parameters. It creates the
        `attrs` dictionary for `table.uns` and only after validation that the regions are present in the region_key
        column of table.obs updates the annotation metadata of the table.

        Parameters
        ----------
        table
            The AnnData object containing the data table.
        region
            The name of the target element for the table annotation.
        region_key
            The key for the region annotation column in `table.obs`.
        instance_key
            The key for the instance annotation column in `table.obs`.

        Raises
        ------
        ValueError
            If `region_key` is not present in the `table.obs` columns.
        ValueError
            If `instance_key` is not present in the `table.obs` columns.
        """
        old_attrs = table.uns.get(TableModel.ATTRS_KEY)
        # _validate_set_region_key and _validate_set_instance_key will raise an error if table.uns[ATTRS_KEY] is None,
        # so let's initialize it here. Below it will be replaced with the actual metadata.
        if old_attrs is None:
            table.uns[TableModel.ATTRS_KEY] = {}
        TableModel._validate_set_region_key(table, region_key)
        TableModel._validate_set_instance_key(table, instance_key)
        attrs = {
            TableModel.REGION_KEY: region,
            TableModel.REGION_KEY_KEY: region_key,
            TableModel.INSTANCE_KEY: instance_key,
        }
        check_target_region_column_symmetry(table, region_key, region)
        table.uns[TableModel.ATTRS_KEY] = attrs

    @staticmethod
    def _change_table_annotation_target(
        table: AnnData,
        region: str | pd.Series | list[str],
        region_key: None | str = None,
        instance_key: None | str = None,
    ) -> None:
        """Change the annotation target of a table currently having annotation metadata already.

        Parameters
        ----------
        table
            The table already annotating a SpatialElement.
        region
            The name of the target SpatialElement for which the table annotation will be changed.
        region_key
            The name of the region key column in the table. If not provided, it will be extracted from the table's uns
            attribute. If present here but also given as argument, the value in the table's uns attribute will be
            overwritten.
        instance_key
            The name of the instance key column in the table. If not provided, it will be extracted from the table's uns
            attribute. If present here but also given as argument, the value in the table's uns attribute will be
            overwritten.

        Raises
        ------
        ValueError
            If no region_key is provided, and it is not present in both table.uns['spatialdata_attrs'] and table.obs.
        ValueError
            If provided region_key is not present in table.obs.
        """
        attrs = table.uns[TableModel.ATTRS_KEY]
        table_region_key = region_key if region_key else attrs.get(TableModel.REGION_KEY_KEY)

        TableModel._validate_set_region_key(table, region_key)
        TableModel._validate_set_instance_key(table, instance_key)
        check_target_region_column_symmetry(table, table_region_key, region)
        attrs[TableModel.REGION_KEY] = region

    @staticmethod
    def update_annotated_regions_metadata(table: AnnData, region_key: str | None = None) -> AnnData:
        """
        Update the annotation target of the table using the region_key column in table.obs.

        The table must already contain annotation metadata, e.g. the region, region_key and instance_key
        must already be specified for the table. If this is not the case please use TableModel.parse instead
        and specify the annotation metadata by passing the correct arguments to that function.

        Parameters
        ----------
        table
            The AnnData table for which to set the annotation target.
        region_key
            The column in table.obs containing the rows specifying the SpatialElements being annotated.
            If None the current value for region_key in the annotation metadata of the table is used. If
            specified but different from the current region_key, the current region_key is overwritten.

        Returns
        -------
        The table for which the annotation target has been set.
        """
        attrs = table.uns.get(TableModel.ATTRS_KEY)
        if attrs is None:
            raise ValueError("The table has no annotation metadata. Please parse the table using `TableModel.parse`.")
        region_key = region_key if region_key else attrs[TableModel.REGION_KEY_KEY]
        if attrs[TableModel.REGION_KEY_KEY] != region_key:
            attrs[TableModel.REGION_KEY_KEY] = region_key
        attrs[TableModel.REGION_KEY] = table.obs[region_key].unique().tolist()
        return table

    def set_table_annotates_spatialelement(
        self,
        table_name: str,
        region: str | pd.Series | list[str],
        region_key: None | str = None,
        instance_key: None | str = None,
    ) -> None:
        """
        Set the SpatialElement annotation target of a given AnnData table.

        Parameters
        ----------
        table_name
            The name of the table to set the annotation target for.
        region
            The name of the target element for the annotation. This can either be a string or a pandas Series object.
        region_key
            The region key for the annotation. If not specified, defaults to None which means the currently set region
            key is reused.
        instance_key
            The instance key for the annotation. If not specified, defaults to None which means the currently set
            instance key is reused.

        Raises
        ------
        ValueError
            If the annotation SpatialElement target is not present in the SpatialData object.
        TypeError
            If no current annotation metadata is found and both region_key and instance_key are not specified.

        Notes
        -----
        Before calling this function, you may need to replace the values of the `region_key` column, or add a new
        `region_key` column. For example, by calling: sdata["table"].obs["region"] = "my_new_instances".
        """
        table = self.tables[table_name]
        element_names = {element[1] for element in self._gen_elements()}
        if (isinstance(region, str) and region not in element_names) or (
            isinstance(region, list | pd.Series)
            and not all(region_element in element_names for region_element in region)
        ):
            raise ValueError(f"Annotation target '{region}' not present as SpatialElement in SpatialData object.")

        if table.uns.get(TableModel.ATTRS_KEY):
            self._change_table_annotation_target(table, region, region_key, instance_key)
        elif isinstance(region_key, str) and isinstance(instance_key, str):
            self._set_table_annotation_target(table, region, region_key, instance_key)
        else:
            raise TypeError("No current annotation metadata found. Please specify both region_key and instance_key.")
        convert_region_column_to_categorical(table)

    @property
    def query(self) -> QueryManager:
        """
        An accessor to the query operations.

        Examples
        --------
        >>> sdata.query.bounding_box_query(...)
        >>> sdata.query.polygon_query(...)

        See Also
        --------
        spatialdata.bounding_box_query
        spatialdata.polygon_query
        """
        return QueryManager(self)

    def aggregate(
        self,
        values_sdata: SpatialData | None = None,
        values: DaskDataFrame | GeoDataFrame | DataArray | DataTree | str | None = None,
        by_sdata: SpatialData | None = None,
        by: GeoDataFrame | DataArray | DataTree | str | None = None,
        value_key: list[str] | str | None = None,
        agg_func: str | list[str] = "sum",
        target_coordinate_system: str = "global",
        fractions: bool = False,
        region_key: str = "region",
        instance_key: str = "instance_id",
        deepcopy: bool = True,
        table_name: str = "table",
        **kwargs: Any,
    ) -> SpatialData:
        """
        Aggregate values by given region.

        Notes
        -----
        This function calls :func:`spatialdata.aggregate` with the convenience that `values` and `by` can be string
        without having to specify the `values_sdata` and `by_sdata`, which in that case will be replaced by `self`.

        Please see
        :func:`spatialdata.aggregate` for the complete docstring.
        """
        from spatialdata._core.operations.aggregate import aggregate

        if values is None:
            raise ValueError("`values` must be specified.")
        if by is None:
            raise ValueError("`by` must be specified.")
        if isinstance(values, str) and values_sdata is None:
            values_sdata = self
        if isinstance(by, str) and by_sdata is None:
            by_sdata = self

        return aggregate(
            values_sdata=values_sdata,
            values=values,
            by_sdata=by_sdata,
            by=by,
            value_key=value_key,
            agg_func=agg_func,
            target_coordinate_system=target_coordinate_system,
            fractions=fractions,
            region_key=region_key,
            instance_key=instance_key,
            deepcopy=deepcopy,
            table_name=table_name,
            **kwargs,
        )

    def is_backed(self) -> bool:
        """Check if the data is backed by a Zarr storage or if it is in-memory."""
        return self.path is not None

    @property
    def path(self) -> Path | None:
        """Path to the Zarr storage."""
        return self._path

    @path.setter
    def path(self, value: Path | None) -> None:
        if value is None or isinstance(value, str | Path):
            self._path = value
        else:
            raise TypeError("Path must be `None`, a `str` or a `Path` object.")

    def locate_element(self, element: SpatialElement | AnnData) -> list[str]:
        """
        Locate an element within the SpatialData object and returns its Zarr paths relative to the root.

        Parameters
        ----------
        element
            The queried SpatialElement or table

        Returns
        -------
        A list of Zarr paths of the element relative to the root (multiple copies of the same element are allowed).
        The list is empty if the element is not present.
        """
        found: list[SpatialElement | AnnData] = []
        found_element_type: list[str] = []
        found_element_name: list[str] = []
        for element_type in ["images", "labels", "points", "shapes", "tables"]:
            for element_name, element_value in getattr(self, element_type).items():
                if element_value is element:
                    found.append(element_value)
                    found_element_type.append(element_type)
                    found_element_name.append(element_name)
        if len(found) == 0:
            return []
        if any("/" in found_element_name[i] or "/" in found_element_type[i] for i in range(len(found))):
            raise ValueError("Found an element name with a '/' character. This is not allowed.")
        return [f"{found_element_type[i]}/{found_element_name[i]}" for i in range(len(found))]

    def filter_by_coordinate_system(
        self,
        coordinate_system: str | list[str],
        filter_tables: bool = True,
        include_orphan_tables: bool = False,
    ) -> SpatialData:
        """
        Filter the SpatialData by one (or a list of) coordinate system.

        This returns a SpatialData object with the elements containing a transformation mapping to the specified
        coordinate system(s).

        Parameters
        ----------
        coordinate_system
            The coordinate system(s) to filter by.
        filter_tables
            If True (default), the tables will be filtered to only contain regions
            of an element belonging to the specified coordinate system(s).
        include_orphan_tables
            If True (not default), include tables that do not annotate SpatialElement(s). Only has an effect if
            filter_tables is also set to True.

        Returns
        -------
        The filtered SpatialData.
        """
        # TODO: decide whether to add parameter to filter only specific table.

        from spatialdata.transformations.operations import get_transformation

        coordinate_systems = [coordinate_system] if isinstance(coordinate_system, str) else coordinate_system
        element_names_in_coordinate_system: list[str] = []

        def _is_in_coordinate_system(element_name: str, element: SpatialElement) -> bool:
            transformations = get_transformation(element, get_all=True)
            assert isinstance(transformations, dict)
            if any(cs in transformations for cs in coordinate_systems):
                element_names_in_coordinate_system.append(element_name)
                return True
            return False

        images = {k: v for k, v in self.images.items() if _is_in_coordinate_system(k, v)}
        labels = {k: v for k, v in self.labels.items() if _is_in_coordinate_system(k, v)}
        points = {k: v for k, v in self.points.items() if _is_in_coordinate_system(k, v)}
        shapes = {k: v for k, v in self.shapes.items() if _is_in_coordinate_system(k, v)}
        tables = self._filter_tables(
            set(),
            filter_tables,
            "cs",
            include_orphan_tables,
            element_names=element_names_in_coordinate_system,
        )

        return SpatialData(images=images, labels=labels, points=points, shapes=shapes, tables=tables, attrs=self.attrs)

    # TODO: move to relational query with refactor
    def _filter_tables(
        self,
        names_tables_to_keep: set[str],
        filter_tables: bool = True,
        by: Literal["cs", "elements"] | None = None,
        include_orphan_tables: bool = False,
        element_names: str | list[str] | None = None,
        elements_dict: dict[str, dict[str, Any]] | None = None,
    ) -> Tables | dict[str, AnnData]:
        """
        Filter tables by coordinate system or elements or return tables.

        Parameters
        ----------
        names_tables_to_keep
            The names of the tables to keep even when filter_tables is True.
        filter_tables
            If True (default), the tables will be filtered to only contain regions
            of an element belonging to the specified coordinate system(s) or including only rows annotating specified
            elements.
        by
            Filter mode. Valid values are "cs" or "elements". Default is None.
        include_orphan_tables
            Flag indicating whether to include orphan tables. Default is False.
        element_names
            Element names of elements present in specific coordinate system.
        elements_dict
            Dictionary of elements for filtering the tables. Default is None.

        Returns
        -------
        The filtered tables if filter_tables was True, otherwise tables of the SpatialData object.

        """
        if filter_tables:
            tables: dict[str, AnnData] | Tables = {}
            for table_name, table in self._tables.items():
                if include_orphan_tables and not table.uns.get(TableModel.ATTRS_KEY):
                    tables[table_name] = table
                    continue
                if not include_orphan_tables and not table.uns.get(TableModel.ATTRS_KEY):
                    continue
                if table_name in names_tables_to_keep:
                    tables[table_name] = table
                    continue
                # each mode here requires paths or elements, using assert here to avoid mypy errors.
                if by == "cs":
                    from spatialdata._core.query.relational_query import _filter_table_by_elements

                    assert element_names is not None
                    elements_dict = {}
                    for element_type in ["images", "labels", "shapes", "points"]:
                        elements = getattr(self, element_type)
                        if elements:  # Check if the dictionary is not empty
                            elements_dict[element_type] = {
                                name: elements[name] for name in element_names if name in elements
                            }
                    filtered_table = _filter_table_by_elements(table, elements_dict=elements_dict)
                    if filtered_table is not None and len(filtered_table) != 0:
                        tables[table_name] = filtered_table
                elif by == "elements":
                    from spatialdata._core.query.relational_query import (
                        _filter_table_by_elements,
                    )

                    assert elements_dict is not None
                    filtered_table = _filter_table_by_elements(table, elements_dict=elements_dict)
                    if filtered_table is not None and len(filtered_table) != 0:
                        tables[table_name] = filtered_table
        else:
            tables = self.tables

        return tables

    def rename_coordinate_systems(self, rename_dict: dict[str, str]) -> None:
        """
        Rename coordinate systems.

        Parameters
        ----------
        rename_dict
            A dictionary mapping old coordinate system names to new coordinate system names.

        Notes
        -----
        The method does not allow to rename a coordinate system into an existing one, unless the existing one is also
        renamed in the same call.
        """
        from spatialdata.transformations.operations import (
            get_transformation,
            set_transformation,
        )

        # check that the rename_dict is valid
        old_names = self.coordinate_systems
        new_names = list(set(old_names).difference(set(rename_dict.keys())))
        for old_cs, new_cs in rename_dict.items():
            if old_cs not in old_names:
                raise ValueError(f"Coordinate system {old_cs} does not exist.")
            if new_cs in new_names:
                raise ValueError(
                    "It is not allowed to rename a coordinate system if the new name already exists and "
                    "if it is not renamed in the same call."
                )
            new_names.append(new_cs)

        # rename the coordinate systems
        for element in self._gen_spatial_element_values():
            # get the transformations
            transformations = get_transformation(element, get_all=True)
            assert isinstance(transformations, dict)

            # appends a random suffix to the coordinate system name to avoid collisions
            suffixes_to_replace = set()
            for old_cs, new_cs in rename_dict.items():
                if old_cs in transformations:
                    random_suffix = hashlib.sha1(os.urandom(128)).hexdigest()[:8]
                    transformations[new_cs + random_suffix] = transformations.pop(old_cs)
                    suffixes_to_replace.add(new_cs + random_suffix)

            # remove the random suffixes
            new_transformations = {}
            for cs_with_suffix in transformations:
                if cs_with_suffix in suffixes_to_replace:
                    cs = cs_with_suffix[:-8]
                    new_transformations[cs] = transformations[cs_with_suffix]
                    suffixes_to_replace.remove(cs_with_suffix)
                else:
                    new_transformations[cs_with_suffix] = transformations[cs_with_suffix]

            # set the new transformations
            set_transformation(element=element, transformation=new_transformations, set_all=True)

    def transform_element_to_coordinate_system(
        self,
        element_name: str,
        target_coordinate_system: str,
        maintain_positioning: bool = False,
    ) -> SpatialElement:
        """
        Transform an element to a given coordinate system.

        Parameters
        ----------
        element_name:
            The name of the element to transform.
        target_coordinate_system
            The target coordinate system.
        maintain_positioning
            Default False (most common use case). If True, the data will be transformed but a transformation will be
            added so that the positioning of the data in the target coordinate system will not change. If you want to
            align datasets to a common coordinate system you should use the default value.

        Returns
        -------
        The transformed element.
        """
        from spatialdata import transform
        from spatialdata.transformations import Sequence
        from spatialdata.transformations.operations import (
            get_transformation,
            get_transformation_between_coordinate_systems,
            remove_transformation,
            set_transformation,
        )

        element = self.get(element_name)
        if element is None:
            raise KeyError(f"Element {element_name!r} not found in the SpatialData object.")
        if isinstance(element, AnnData):
            raise TypeError(f"Element {element_name!r} is a table, which has no coordinate system.")
        t = get_transformation_between_coordinate_systems(self, element, target_coordinate_system)
        if maintain_positioning:
            transformed = transform(element, transformation=t, maintain_positioning=maintain_positioning)
        else:
            d = get_transformation(element, get_all=True)
            assert isinstance(d, dict)
            to_remove = False
            if target_coordinate_system not in d:
                d[target_coordinate_system] = t
                to_remove = True
            transformed = transform(
                element,
                to_coordinate_system=target_coordinate_system,
                maintain_positioning=maintain_positioning,
            )
            if to_remove:
                del d[target_coordinate_system]
        if not maintain_positioning:
            d = get_transformation(transformed, get_all=True)
            assert isinstance(d, dict)
            assert len(d) == 1
            t = list(d.values())[0]
            remove_transformation(transformed, remove_all=True)
            set_transformation(transformed, t, target_coordinate_system)
        else:
            # When maintaining positioning is true, and if the element has a transformation to target_coordinate_system
            # (this may not be the case because it could be that the element is not directly mapped to that coordinate
            # system), then the transformation to the target coordinate system is not needed
            # because the data is now already transformed; here we remove such transformation.
            d = get_transformation(transformed, get_all=True)
            assert isinstance(d, dict)
            if target_coordinate_system in d:
                # Because of how spatialdata._core.operations.transform._adjust_transformations() is implemented, we
                # know that the transformation tt below is a sequence of transformations with two transformations,
                # with the second transformation equal to t.transformations[0]. Let's remove the second transformation.
                # since target_coordinate_system is in d, we have that t is a Sequence with only one transformation.
                assert isinstance(t, Sequence)
                assert len(t.transformations) == 1
                seq = get_transformation(transformed, to_coordinate_system=target_coordinate_system)
                assert isinstance(seq, Sequence)
                assert len(seq.transformations) == 2
                assert seq.transformations[1] is t.transformations[0]
                new_tt = seq.transformations[0]
                set_transformation(transformed, new_tt, target_coordinate_system)
        assert isinstance(transformed, DataArray | DataTree | GeoDataFrame | DaskDataFrame)
        return transformed

    def transform_to_coordinate_system(
        self,
        target_coordinate_system: str,
        maintain_positioning: bool = False,
    ) -> SpatialData:
        """
        Transform the SpatialData to a given coordinate system.

        Parameters
        ----------
        target_coordinate_system
            The target coordinate system.
        maintain_positioning
            Default False (most common use case). If True, the data will be transformed but a transformation will be
            added so that the positioning of the data in the target coordinate system will not change. If you want to
            align datasets to a common coordinate system you should use the default value.

        Returns
        -------
        The transformed SpatialData.
        """
        sdata = self.filter_by_coordinate_system(target_coordinate_system, filter_tables=False)
        images: dict[str, Raster_T] = {}
        labels: dict[str, Raster_T] = {}
        points: dict[str, DaskDataFrame] = {}
        shapes: dict[str, GeoDataFrame] = {}
        for element_type, element_name, _ in sdata.gen_spatial_elements():
            transformed = sdata.transform_element_to_coordinate_system(
                element_name,
                target_coordinate_system,
                maintain_positioning=maintain_positioning,
            )
            # Transforming an element does not change which kind of element it is.
            if element_type == "images":
                assert isinstance(transformed, DataArray | DataTree)
                images[element_name] = transformed
            elif element_type == "labels":
                assert isinstance(transformed, DataArray | DataTree)
                labels[element_name] = transformed
            elif element_type == "points":
                assert isinstance(transformed, DaskDataFrame)
                points[element_name] = transformed
            else:
                assert isinstance(transformed, GeoDataFrame)
                shapes[element_name] = transformed
        return SpatialData(
            images=images, labels=labels, points=points, shapes=shapes, tables=sdata.tables, attrs=self.attrs
        )

    def elements_are_self_contained(self) -> dict[str, bool]:
        """
        Describe if elements are self-contained as a dict of element_name to bool.

        Returns
        -------
        A dictionary of element_name to boolean values indicating whether the elements are self-contained.

        Notes
        -----
        Please see :func:`spatialdata.SpatialData.is_self_contained` for more information on the semantic of
        self-contained elements.
        """
        from spatialdata._io._utils import _is_element_self_contained

        if self.path is None:
            return {element_name: True for _, element_name, _ in self.gen_elements()}

        self._validate_element_names_are_unique()
        description = {}
        for element_type, element_name, element in self.gen_elements():
            element_path = self.path / element_type / element_name
            description[element_name] = _is_element_self_contained(element, element_path)
        return description

    def is_self_contained(self, element_name: str | None = None) -> bool:
        """
        Check if an object is self-contained; self-contained objects have a simpler disk storage layout.

        A SpatialData object is said to be self-contained if all its SpatialElements or AnnData tables are
        self-contained. A SpatialElement or AnnData table is said to be self-contained when it does not depend on a
        Dask computational graph (i.e. it is not "lazy") or when it is Dask-backed and each file that is read in the
        Dask computational graph is contained within the Zarr store associated with the SpatialElement.

        Currently, Points, Labels and Images are always represented lazily, while Shapes and Tables are always
        in-memory. Therefore, the latter are always self-contained.

        Printing a SpatialData object will show if any of its elements are not self-contained.

        Parameters
        ----------
        element_name
            The name of the element to check. If `None`, the SpatialData object is checked instead.

        Returns
        -------
        A boolean value indicating whether the SpatialData object is self-contained.

        Notes
        -----
        Generally, it is preferred to work with self-contained SpatialData objects; working with non-self-contained
        SpatialData objects is possible but requires more care when performing IO operations:

            1.  Non-self-contained elements depend on files outside the Zarr store associated with the SpatialData
                object. Therefore, changes on these external files (such as deletion), will be reflected in the
                SpatialData object.
            2.  When calling `write_element()` and `write_element()` metadata, the changes will be applied to the Zarr
                store associated with the SpatialData object, not on the external files.
        """
        if self.path is None:
            return True

        description = self.elements_are_self_contained()

        if element_name is not None:
            return description[element_name]

        return all(description.values())

    def elements_paths_in_memory(self) -> list[str]:
        """
        Get the paths of the elements in the SpatialData object.

        Returns
        -------
        A list of paths of the elements in the SpatialData object.

        Notes
        -----
        The paths are relative to the root of the SpatialData object and are in the format "element_type/element_name".
        """
        elements_in_sdata = []
        for element_type in ["images", "labels", "points", "shapes", "tables"]:
            for element_name in getattr(self, element_type):
                elements_in_sdata.append(f"{element_type}/{element_name}")
        return elements_in_sdata

    def elements_paths_on_disk(self) -> list[str]:
        """
        Get the paths of the elements saved in the Zarr store.

        Returns
        -------
        A list of paths of the elements saved in the Zarr store.
        """
        from spatialdata._io._utils import _resolve_zarr_store

        if self.path is None:
            raise ValueError("The SpatialData object is not backed by a Zarr store.")

        store = _resolve_zarr_store(self.path)
        root = zarr.open_group(store=store, mode="r")
        elements_in_zarr = []

        def find_groups(obj: zarr.Group, path: str) -> None:
            # with the current implementation, a path of a zarr group is the path for an element if and only if its
            # string representation contains exactly one "/"
            if isinstance(obj, zarr.Group) and path.count("/") == 1:
                elements_in_zarr.append(path)

        for element_type in root:
            if element_type in ["images", "labels", "points", "shapes", "tables"]:
                element_type_group = root[element_type]
                if not isinstance(element_type_group, zarr.Group):
                    raise TypeError(
                        f"Expected a zarr group holding the {element_type!r} elements, "
                        f"got {type(element_type_group).__name__}."
                    )
                for element_name in element_type_group:
                    path = f"{element_type}/{element_name}"
                    elements_in_zarr.append(path)
        # root.visit(lambda path: find_groups(root[path], path))
        store.close()
        return elements_in_zarr

    def _symmetric_difference_with_zarr_store(self) -> tuple[list[str], list[str]]:
        """
        Determine if elements in the SpatialData object are different from elements saved in the Zarr store.

        Returns
        -------
        A tuple of two lists:

            - The first list contains the paths of the elements that are in the SpatialData object but not in the Zarr
              store.
            - The second list contains the paths of the elements that are in the Zarr store but not in the SpatialData
              object.

        Notes
        -----
        The paths are relative to the root of the SpatialData object and are in the format "element_type/element_name".
        """
        elements_in_sdata = self.elements_paths_in_memory()
        elements_in_zarr = self.elements_paths_on_disk()

        elements_only_in_sdata = list(set(elements_in_sdata).difference(set(elements_in_zarr)))
        elements_only_in_zarr = list(set(elements_in_zarr).difference(set(elements_in_sdata)))
        return elements_only_in_sdata, elements_only_in_zarr

    def _validate_can_safely_write_to_path(
        self,
        file_path: str | Path,
        overwrite: bool = False,
        saving_an_element: bool = False,
    ) -> None:
        from spatialdata._io._utils import _backed_elements_contained_in_path, _is_subfolder, _resolve_zarr_store

        if isinstance(file_path, str):
            file_path = Path(file_path)

        if not isinstance(file_path, Path):
            raise ValueError(f"file_path must be a string or a Path object, type(file_path) = {type(file_path)}.")

        # TODO: add test for this
        if os.path.exists(file_path):
            store = _resolve_zarr_store(file_path)
            try:
                zarr.open(store, mode="r")
            except GroupNotFoundError as err:
                raise ValueError(
                    "The target file path specified already exists, and it has been detected to not be a Zarr store. "
                    "Overwriting non-Zarr stores is not supported to prevent accidental data loss."
                ) from err
            if not overwrite:
                raise ValueError(
                    "The Zarr store already exists. Use `overwrite=True` to try overwriting the store. "
                    "Please note that only Zarr stores not currently in use by the current SpatialData object can be "
                    "overwritten."
                )
            ERROR_MSG = (
                "Cannot overwrite. The target path of the write operation is in use. Please save the data to a "
                "different location. "
            )
            WORKAROUND = (
                "\nWorkaround: please see discussion here https://github.com/scverse/spatialdata/discussions/520 ."
            )
            if any(_backed_elements_contained_in_path(path=file_path, object=self)):
                raise ValueError(
                    ERROR_MSG + "\nDetails: the target path contains one or more files that Dask use for "
                    "backing elements in the SpatialData object." + WORKAROUND
                )
            if self.path is not None and (
                _is_subfolder(parent=self.path, child=file_path) or _is_subfolder(parent=file_path, child=self.path)
            ):
                if saving_an_element and _is_subfolder(parent=self.path, child=file_path):
                    raise ValueError(
                        ERROR_MSG + "\nDetails: the target path in which to save an element is a subfolder "
                        "of the current Zarr store." + WORKAROUND
                    )
                raise ValueError(
                    ERROR_MSG + "\nDetails: the target path either contains, coincides or is contained in"
                    " the current Zarr store." + WORKAROUND
                )

    def _validate_all_elements(self) -> None:
        with raise_validation_errors(
            title="SpatialData contains elements with invalid names.\n"
            "For renaming, please see the discussion here https://github.com/scverse/spatialdata/discussions/707 .",
            exc_type=ValueError,
        ) as collect_error:
            for element_type, element_name, element in self.gen_elements():
                element_path = (element_type, element_name)
                with collect_error(location=element_path):
                    check_valid_name(element_name)
                if element_type == "tables":
                    assert isinstance(element, AnnData)
                    with collect_error(location=element_path):
                        validate_table_attr_keys(element, location=element_path)

    @_deprecation_alias(format="sdata_formats", version="0.7.0")
    def write(
        self,
        file_path: str | Path,
        overwrite: bool = False,
        consolidate_metadata: bool = True,
        update_sdata_path: bool = True,
        sdata_formats: SpatialDataFormatType | list[SpatialDataFormatType] | None = None,
        shapes_geometry_encoding: Literal["WKB", "geoarrow"] | None = None,
        raster_compressor: dict[Literal["lz4", "zstd"], int] | None = None,
        convert_table_strings_to_categoricals: bool = False,
    ) -> None:
        """
        Write the `SpatialData` object to a Zarr store.

        Parameters
        ----------
        file_path
            The path to the Zarr store to write to.
        overwrite
            If `True`, overwrite the Zarr store if it already exists. If `False`, `write()` will fail if the Zarr store
            already exists.
        consolidate_metadata
            If `True`, triggers :func:`zarr.convenience.consolidate_metadata`, which writes all the metadata in a single
            file at the root directory of the store. This makes the data cloud accessible, which is required for certain
            cloud stores (such as S3).
        update_sdata_path
            Whether to update the `path` attribute of the `SpatialData` object to `file_path` after a successful write
            (default yes). Here are the implications.

                - If `True`, and if the `SpatialData` object has dask-backed elements, the object will become "not
                    self-contained" because the dask-backed element will have a path that is different from the new
                    `sdata.path` attribute (now equal to `file_path`). By re-reading the object from disk, the object
                    will become self-contained again.
                - If `False`, the `SpatialData` object will keep its current `path` attribute, meaning that calling
                    `sdata.write_element()`, `sdata.write_attrs()`, ... will write the data to the current `sdata.path`
                    location, not to the `file_path` location.

            Please consult :func:`spatialdata.SpatialData.is_self_contained` for more information on the implications of
            working with self-contained and non-self-contained SpatialData objects.
        sdata_formats
            The format to use for writing the elements of the `SpatialData` object. It is recommended to leave this
            parameter equal to `None` (default to latest format for all the elements). If not `None`, it must be
            either a format for an element, or a list of formats. For example it can be a subset of the following
            list `[RasterFormatVXX(), ShapesFormatVXX(), PointsFormatVXX(), TablesFormatVXX()]`. (XX denote the
            version number, and should be replaced with the respective format; the version numbers can differ across
            elements). By default, the latest format is used for all elements,
            i.e. :class:`~spatialdata._io.format.CurrentRasterFormat`,
            :class:`~spatialdata._io.format.CurrentShapesFormat`,
            :class:`~spatialdata._io.format.CurrentPointsFormat`,
            :class:`~spatialdata._io.format.CurrentTablesFormat`. Also, by default, if a format for the SpatialData
            "container" object (i.e. SpatialDataContainerFormatVXX) is specified, but the format for some elements is
            unspecified, the element formats will be set to the latest element format compatible with the specified
            SpatialData container format. All the formats and relationships between them are defined in
            `spatialdata._io.format.py`.
        shapes_geometry_encoding
            Whether to use the WKB or geoarrow encoding for GeoParquet. See :meth:`geopandas.GeoDataFrame.to_parquet`
            for details. If None, uses the value from :attr:`spatialdata.settings.shapes_geometry_encoding`.
        raster_compressor
            A lenght-1 dictionary with as key the type of compression to use for images and labels and as value the
            compression level which should be inclusive between 0 and 9. For compression, `lz4` and `zstd` are
            supported. If not specified, the compression will be `lz4` with compression level 5. Bytes are automatically
            ordered for more efficient compression.
        convert_table_strings_to_categoricals
            If True, convert string columns of all tables to categoricals before writing.
            Note that this will have a side effect of modifying string columns into categoricals in place.
        """
        from spatialdata._io._utils import _resolve_zarr_store, _validate_compressor_args
        from spatialdata._io.format import _parse_formats

        parsed = _parse_formats(sdata_formats)
        _validate_compressor_args(raster_compressor)

        if isinstance(file_path, str):
            file_path = Path(file_path)
        self._validate_can_safely_write_to_path(file_path, overwrite=overwrite)
        self._validate_all_elements()

        store = _resolve_zarr_store(file_path)
        container_zarr_format = parsed["SpatialData"].zarr_format
        zarr_format: Literal[2, 3]
        if container_zarr_format == 2:
            zarr_format = 2
        elif container_zarr_format == 3:
            zarr_format = 3
        else:
            raise ValueError(f"Unsupported zarr format {container_zarr_format}; expected 2 or 3.")
        zarr_group = zarr.create_group(store=store, overwrite=overwrite, zarr_format=zarr_format)
        self.write_attrs(zarr_group=zarr_group, sdata_format=parsed["SpatialData"])
        store.close()

        for element_type, element_name, element in self.gen_elements():
            self._write_element(
                element=element,
                zarr_container_path=file_path,
                element_type=element_type,
                element_name=element_name,
                overwrite=False,
                parsed_formats=parsed,
                shapes_geometry_encoding=shapes_geometry_encoding,
                raster_compressor=raster_compressor,
                convert_table_strings_to_categoricals=convert_table_strings_to_categoricals,
            )

        if self.path != file_path and update_sdata_path:
            self.path = file_path

        if consolidate_metadata:
            self.write_consolidated_metadata()

    def _write_element(
        self,
        element: SpatialElement | AnnData,
        zarr_container_path: Path,
        element_type: str,
        element_name: str,
        overwrite: bool,
        parsed_formats: dict[str, SpatialDataFormatType] | None = None,
        shapes_geometry_encoding: Literal["WKB", "geoarrow"] | None = None,
        raster_compressor: dict[Literal["lz4", "zstd"], int] | None = None,
        convert_table_strings_to_categoricals: bool = False,
    ) -> None:
        from spatialdata._io.io_zarr import _get_groups_for_element

        if not isinstance(zarr_container_path, Path):
            raise ValueError(
                f"zarr_container_path must be a Path object, type(zarr_container_path) = {type(zarr_container_path)}."
            )
        file_path_of_element = zarr_container_path / element_type / element_name
        self._validate_can_safely_write_to_path(
            file_path=file_path_of_element, overwrite=overwrite, saving_an_element=True
        )

        root_group, element_type_group, element_group = _get_groups_for_element(
            zarr_path=zarr_container_path, element_type=element_type, element_name=element_name, use_consolidated=False
        )
        from spatialdata._io import (
            write_image,
            write_labels,
            write_points,
            write_shapes,
            write_table,
        )
        from spatialdata._io.format import (
            PointsFormatV01,
            PointsFormatV02,
            RasterFormatV01,
            RasterFormatV02,
            RasterFormatV03,
            ShapesFormatV01,
            ShapesFormatV02,
            ShapesFormatV03,
            TablesFormatV01,
            TablesFormatV02,
            _parse_formats,
        )

        if parsed_formats is None:
            parsed_formats = _parse_formats(formats=parsed_formats)

        if element_type != "tables":
            from spatialdata.models import validate_element

            assert not isinstance(element, AnnData)
            validate_element(element)

        if element_type == "images":
            if not isinstance(element, DataArray | DataTree):
                raise TypeError(f"Element {element_name!r} of type {element_type!r} is not a raster element.")
            raster_format = parsed_formats["raster"]
            assert isinstance(raster_format, RasterFormatV01 | RasterFormatV02 | RasterFormatV03)
            write_image(
                image=element,
                group=element_group,
                name=element_name,
                element_format=raster_format,
                raster_compressor=raster_compressor,
            )
        elif element_type == "labels":
            if not isinstance(element, DataArray | DataTree):
                raise TypeError(f"Element {element_name!r} of type {element_type!r} is not a raster element.")
            raster_format = parsed_formats["raster"]
            assert isinstance(raster_format, RasterFormatV01 | RasterFormatV02 | RasterFormatV03)
            write_labels(
                labels=element,
                group=root_group,
                name=element_name,
                element_format=raster_format,
                raster_compressor=raster_compressor,
            )
        elif element_type == "points":
            if not isinstance(element, DaskDataFrame):
                raise TypeError(f"Element {element_name!r} of type {element_type!r} is not a points element.")
            points_format = parsed_formats["points"]
            assert isinstance(points_format, PointsFormatV01 | PointsFormatV02)
            write_points(
                points=element,
                group=element_group,
                element_format=points_format,
            )
        elif element_type == "shapes":
            if not isinstance(element, GeoDataFrame):
                raise TypeError(f"Element {element_name!r} of type {element_type!r} is not a shapes element.")
            shapes_format = parsed_formats["shapes"]
            assert isinstance(shapes_format, ShapesFormatV01 | ShapesFormatV02 | ShapesFormatV03)
            write_shapes(
                shapes=element,
                group=element_group,
                element_format=shapes_format,
                geometry_encoding=shapes_geometry_encoding,
            )
        elif element_type == "tables":
            if not isinstance(element, AnnData):
                raise TypeError(f"Element {element_name!r} of type {element_type!r} is not a table.")
            tables_format = parsed_formats["tables"]
            assert isinstance(tables_format, TablesFormatV01 | TablesFormatV02)
            write_table(
                table=element,
                group=element_type_group,
                name=element_name,
                element_format=tables_format,
                convert_strings_to_categoricals=convert_table_strings_to_categoricals,
            )
        else:
            raise ValueError(f"Unknown element type: {element_type}")

    def write_element(
        self,
        element_name: str | list[str],
        overwrite: bool = False,
        sdata_formats: SpatialDataFormatType | list[SpatialDataFormatType] | None = None,
        shapes_geometry_encoding: Literal["WKB", "geoarrow"] | None = None,
        raster_compressor: dict[Literal["lz4", "zstd"], int] | None = None,
        convert_table_strings_to_categoricals: bool = False,
    ) -> None:
        """
        Write a single element, or a list of elements, to the Zarr store used for backing.

        The element must already be present in the SpatialData object.

        Parameters
        ----------
        element_name
            The name(s) of the element(s) to write.
        overwrite
            If True, overwrite the element if it already exists.
        sdata_formats
            It is recommended to leave this parameter equal to `None`. See more details in the documentation of
             `SpatialData.write()`.
        shapes_geometry_encoding
            Whether to use the WKB or geoarrow encoding for GeoParquet. See :meth:`geopandas.GeoDataFrame.to_parquet`
            for details. If None, uses the value from :attr:`spatialdata.settings.shapes_geometry_encoding`.
        raster_compressor
            A lenght-1 dictionary with as key the type of compression to use for images and labels and as value the
            compression level which should be inclusive between 0 and 9. For compression, `lz4` and `zstd` are
            supported. If not specified, the compression will be `lz4` with compression level 5. Bytes are automatically
            ordered for more efficient compression.
        convert_table_strings_to_categoricals
            If True, and if element to be written is a table, convert string columns to categoricals before writing.
            Note that this will have a side effect of modifying string columns into categoricals in place.

        Notes
        -----
        If you pass a list of names, the elements will be written one by one. If an error occurs during the writing of
        an element, the writing of the remaining elements will not be attempted.
        """
        from spatialdata._io.format import _parse_formats

        parsed_formats = _parse_formats(formats=sdata_formats)

        if isinstance(element_name, list):
            for name in element_name:
                assert isinstance(name, str)
                self.write_element(
                    name,
                    overwrite=overwrite,
                    sdata_formats=sdata_formats,
                    shapes_geometry_encoding=shapes_geometry_encoding,
                    raster_compressor=raster_compressor,
                    convert_table_strings_to_categoricals=convert_table_strings_to_categoricals,
                )
            return

        check_valid_name(element_name)
        self._validate_element_names_are_unique()
        element = self.get(element_name)
        if element is None:
            raise ValueError(f"Element with name {element_name} not found in SpatialData object.")

        if self.path is None:
            raise ValueError(
                "The SpatialData object appears not to be backed by a Zarr storage, so elements cannot be written to "
                "disk."
            )

        element_type = None
        for _element_type, _element_name, _ in self.gen_elements():
            if _element_name == element_name:
                element_type = _element_type
                break
        if element_type is None:
            raise ValueError(f"Element with name {element_name} not found in SpatialData object.")
        if element_type == "tables":
            assert isinstance(element, AnnData)
            validate_table_attr_keys(element)

        self._check_element_not_on_disk_with_different_type(element_type=element_type, element_name=element_name)

        self._write_element(
            element=element,
            zarr_container_path=self.path,
            element_type=element_type,
            element_name=element_name,
            overwrite=overwrite,
            parsed_formats=parsed_formats,
            shapes_geometry_encoding=shapes_geometry_encoding,
            raster_compressor=raster_compressor,
            convert_table_strings_to_categoricals=convert_table_strings_to_categoricals,
        )
        # After every write, metadata should be consolidated, otherwise this can lead to IO problems like when deleting.
        if self.has_consolidated_metadata():
            self.write_consolidated_metadata()

    def delete_element_from_disk(self, element_name: str | list[str]) -> None:
        """
        Delete an element, or list of elements, from the Zarr store associated with the SpatialData object.

        The element must be available in-memory and will not be removed from the SpatialData object in-memory storage.

        Parameters
        ----------
        element_name
            The name(s) of the element(s) to delete.

        Notes
        -----
        If you pass a list of names, the elements will be deleted one by one. If an error occurs during the deletion of
        an element, the deletion of the remaining elements will not be attempted.

        Important note on overwriting elements saved on disk.
        In general, it is not recommended to delete an element from the Zarr store with the intention of saving an
        updated version of the element that is available only in-memory. This is because data loss may occur if the
        execution is interrupted during writing.

        Here are some recommendations:

            - the above scenario may be acceptable when the element to save can be easily recreated from the data;
            - if data recreation is not possible or computationally expensive, it is recommended to first save the
              element to a different location and then eventually copy it to the original desired location. Please
              note that this approach is not guaranteed to be always safe (e.g. if multiple processes are trying to
              write to the same Zarr store simultaneously, then the backup data may become corrupted).

        Ultimately, it is the responsibility of the user to consider the implications of the current computational
        environment (e.g. operating system, local vs network storage, file permissions, ...) and call this function
        appropriately (or implement a tailored solution), to prevent data loss.
        """
        from spatialdata._io._utils import _backed_elements_contained_in_path

        if isinstance(element_name, list):
            for name in element_name:
                assert isinstance(name, str)
                self.delete_element_from_disk(name)
            return

        if self.path is None:
            raise ValueError("The SpatialData object is not backed by a Zarr store.")

        on_disk = self.elements_paths_on_disk()
        one_disk_names = [self._element_type_and_name_from_element_path(path)[1] for path in on_disk]
        in_memory = self.elements_paths_in_memory()
        in_memory_names = [self._element_type_and_name_from_element_path(path)[1] for path in in_memory]
        only_in_memory_names = list(set(in_memory_names).difference(set(one_disk_names)))
        only_on_disk_names = list(set(one_disk_names).difference(set(in_memory_names)))

        ERROR_MESSAGE = f"Element {element_name} is not found in the Zarr store associated with the SpatialData object."
        if element_name in only_in_memory_names:
            raise ValueError(ERROR_MESSAGE)

        found = self.get(element_name) is not None
        if not found and element_name not in only_on_disk_names:
            raise ValueError(ERROR_MESSAGE)

        if found:
            _element_type = self._element_type_from_element_name(element_name)
            self._check_element_not_on_disk_with_different_type(element_type=_element_type, element_name=element_name)

        element_type = None
        on_disk = self.elements_paths_on_disk()
        for path in on_disk:
            _element_type, _element_name = self._element_type_and_name_from_element_path(path)
            if _element_name == element_name:
                element_type = _element_type
                break
        assert element_type is not None

        file_path_of_element = self.path / element_type / element_name
        if any(_backed_elements_contained_in_path(path=file_path_of_element, object=self)):
            raise ValueError(
                "The file path specified is a parent directory of one or more files used for backing for one or "
                "more elements in the SpatialData object. Deleting the data would corrupt the SpatialData object."
            )

        from spatialdata._io._utils import _resolve_zarr_store

        # delete the element
        store = _resolve_zarr_store(self.path)
        root = zarr.open_group(store=store, mode="r+", use_consolidated=False)
        element_type_group = root[element_type]
        if not isinstance(element_type_group, zarr.Group):
            raise TypeError(
                f"Expected a zarr group holding the {element_type!r} elements, got {type(element_type_group).__name__}."
            )
        del element_type_group[element_name]
        store.close()

        if self.has_consolidated_metadata():
            self.write_consolidated_metadata()

    def _check_element_not_on_disk_with_different_type(self, element_type: str, element_name: str) -> None:
        only_on_disk = self.elements_paths_on_disk()
        for disk_path in only_on_disk:
            disk_element_type, disk_element_name = self._element_type_and_name_from_element_path(disk_path)
            if disk_element_name == element_name and disk_element_type != element_type:
                raise ValueError(
                    f"Element {element_name} is found in the Zarr store as a {disk_element_type}, but it is found "
                    f"in-memory as a {element_type}. The in-memory object should have a different name. If you want to "
                    f"maintain both objects, please rename the in-memory object. Alternatively, you can rename the"
                    f" element on disk (manually)."
                )

    def write_consolidated_metadata(self) -> None:
        from spatialdata._io.io_zarr import _write_consolidated_metadata

        _write_consolidated_metadata(self.path)

    def has_consolidated_metadata(self) -> bool:
        from spatialdata._io._utils import _resolve_zarr_store

        return_value = False
        store = _resolve_zarr_store(self.path)
        group = zarr.open_group(store, mode="r")
        if getattr(group.metadata, "consolidated_metadata", None):
            return_value = True
        store.close()
        return return_value

    def _validate_can_write_metadata_on_element(self, element_name: str) -> tuple[str, SpatialElement | AnnData] | None:
        """Validate if metadata can be written on an element, returns None if it cannot be written."""
        from spatialdata._io._utils import _is_element_self_contained
        from spatialdata._io.io_zarr import _group_for_element_exists

        # check the element exists in the SpatialData object
        element = self.get(element_name)
        if element is None:
            raise ValueError(
                "Cannot save the metadata to the element as it has not been found in the SpatialData object."
            )

        # check there is a Zarr store for the SpatialData object
        if self.path is None:
            warnings.warn(
                "The SpatialData object appears not to be backed by a Zarr storage, so metadata cannot be written.",
                UserWarning,
                stacklevel=2,
            )
            return None

        element_type = self._element_type_from_element_name(element_name)

        self._check_element_not_on_disk_with_different_type(element_type=element_type, element_name=element_name)

        # check if the element exists in the Zarr storage
        if not _group_for_element_exists(
            zarr_path=Path(self.path),
            element_type=element_type,
            element_name=element_name,
        ):
            warnings.warn(
                f"Not saving the metadata to element {element_type}/{element_name} as it is"
                " not found in Zarr storage. You may choose to call write_element() first.",
                UserWarning,
                stacklevel=2,
            )
            return None

        # warn the users if the element is not self-contained, that is, it is Dask-backed by files outside the Zarr
        # group for the element
        element_zarr_path = Path(self.path) / element_type / element_name
        if not _is_element_self_contained(element=element, element_path=element_zarr_path):
            logger.info(
                f"Element {element_type}/{element_name} is not self-contained. The metadata will be"
                " saved to the Zarr group of the element in the SpatialData Zarr store. The data outside the element "
                "Zarr group will not be affected."
            )
        return element_type, element

    def write_channel_names(self, element_name: str | None = None) -> None:
        """
        Write channel names to disk for a single image element, or for all image elements, without rewriting the data.

        Parameters
        ----------
        element_name
            The name of the element to write the channel names of. If None, write the channel names of all image
            elements.
        """
        from spatialdata._io.io_zarr import _get_groups_for_element

        if element_name is not None:
            check_valid_name(element_name)
            if element_name not in self:
                raise ValueError(f"Element with name {element_name} not found in SpatialData object.")

        # recursively write the transformation for all the SpatialElement
        if element_name is None:
            for element_name in list(self.images.keys()):
                self.write_channel_names(element_name)
            return

        validation_result = self._validate_can_write_metadata_on_element(element_name)
        if validation_result is None:
            return

        element_type, element = validation_result

        # Mypy does not understand that path is not None so we have the check in the conditional
        if element_type == "images" and self.path is not None:
            _, _, element_group = _get_groups_for_element(
                zarr_path=Path(self.path), element_type=element_type, element_name=element_name, use_consolidated=False
            )

            from spatialdata._io._utils import overwrite_channel_names

            assert isinstance(element, DataArray | DataTree)
            overwrite_channel_names(element_group, element)
        else:
            raise ValueError(f"Can't set channel names for element of type '{element_type}'.")

    def write_transformations(self, element_name: str | None = None) -> None:
        """
        Write transformations to disk for a single element, or for all elements, without rewriting the data.

        Parameters
        ----------
        element_name
            The name of the element to write. If None, write the transformations of all elements.
        """
        from spatialdata._io.io_zarr import _get_groups_for_element

        if element_name is not None:
            check_valid_name(element_name)
            if element_name not in self:
                raise ValueError(f"Element with name {element_name} not found in SpatialData object.")

        # recursively write the transformation for all the SpatialElement
        if element_name is None:
            for _, element_name, _ in self._gen_elements():
                self.write_transformations(element_name)
            return

        validation_result = self._validate_can_write_metadata_on_element(element_name)
        if validation_result is None:
            return
        element_type, element = validation_result
        if isinstance(element, AnnData):
            raise TypeError(f"Element {element_name!r} is a table, which has no transformations.")

        from spatialdata.transformations.operations import get_transformation

        transformations = get_transformation(element, get_all=True)
        assert isinstance(transformations, dict)

        # Mypy does not understand that path is not None so we have a conditional
        assert self.path is not None
        _, _, element_group = _get_groups_for_element(
            zarr_path=Path(self.path),
            element_type=element_type,
            element_name=element_name,
            use_consolidated=False,
        )
        axes = get_axes_names(element)
        if isinstance(element, DataArray | DataTree):
            from spatialdata._io._utils import (
                overwrite_coordinate_transformations_raster,
            )
            from spatialdata._io.format import RasterFormats

            raster_format = RasterFormats[element_group.metadata.attributes["spatialdata_attrs"]["version"]]
            overwrite_coordinate_transformations_raster(
                group=element_group, axes=axes, transformations=transformations, raster_format=raster_format
            )
        elif isinstance(element, DaskDataFrame | GeoDataFrame | AnnData):
            from spatialdata._io._utils import (
                overwrite_coordinate_transformations_non_raster,
            )

            overwrite_coordinate_transformations_non_raster(
                group=element_group,
                axes=axes,
                transformations=transformations,
            )
        else:
            raise ValueError(f"Unknown element type {type(element)}")

    def _element_type_from_element_name(self, element_name: str) -> str:
        self._validate_element_names_are_unique()
        element = self.get(element_name)
        if element is None:
            raise ValueError(f"Element with name {element_name} not found in SpatialData object.")

        located = self.locate_element(element)
        element_type = None
        for path in located:
            found_element_type, found_element_name = path.split("/")
            if element_name == found_element_name:
                element_type = found_element_type
                break
        assert element_type is not None
        return element_type

    def _element_type_and_name_from_element_path(self, element_path: str) -> tuple[str, str]:
        element_type, element_name = element_path.split("/")
        return element_type, element_name

    @_deprecation_alias(format="sdata_format", version="0.7.0")
    def write_attrs(
        self,
        sdata_format: SpatialDataContainerFormatType | None = None,
        zarr_group: zarr.Group | None = None,
    ) -> None:
        from spatialdata._io._utils import _resolve_zarr_store
        from spatialdata._io.format import CurrentSpatialDataContainerFormat, SpatialDataContainerFormatType

        sdata_format = sdata_format if sdata_format is not None else CurrentSpatialDataContainerFormat()
        assert isinstance(sdata_format, SpatialDataContainerFormatType)

        store = None

        if zarr_group is None:
            assert self.is_backed(), "The SpatialData object must be backed by a Zarr store to write attrs."
            store = _resolve_zarr_store(self.path)
            zarr_group = zarr.open_group(store=store, mode="r+")

        version = sdata_format.spatialdata_format_version
        version_specific_attrs = sdata_format.attrs_to_dict()
        attrs_to_write = {"spatialdata_attrs": {"version": version} | version_specific_attrs} | self.attrs

        try:
            # `JSONValue` is a stricter version of the `JSON` type that zarr uses to annotate the attributes, so the
            # cast is safe; it is needed because `dict` is invariant in its value type
            zarr_group.attrs.put(cast("dict[str, Any]", attrs_to_write))
        except TypeError as e:
            raise TypeError("Invalid attribute in SpatialData.attrs") from e

        if store is not None:
            store.close()

    def write_metadata(
        self,
        element_name: str | None = None,
        consolidate_metadata: bool | None = None,
        write_attrs: bool = True,
        sdata_format: SpatialDataContainerFormatType | None = None,
    ) -> None:
        """
        Write the metadata of a single element, or of all elements, to the Zarr store, without rewriting the data.

        Currently only the transformations and the consolidated metadata can be re-written without re-writing the data.

        Future versions of SpatialData will support writing the following metadata without requiring a rewrite of the
        data:

            - .uns['spatialdata_attrs'] metadata for AnnData;
            - .attrs['spatialdata_attrs'] metadata for DaskDataFrame;
            - OMERO metadata for the channel name of images.

        Parameters
        ----------
        element_name
            The name of the element to write. If None, write the metadata of all elements.
        consolidate_metadata
            If True, consolidate the metadata to more easily support remote reading. By default write the metadata
            only if the metadata was already consolidated.
        write_attrs
            If True, write the SpatialData.attrs metadata to the root of the Zarr store.
        sdata_format
            The format to use for writing the metadata of the `SpatialData` object. See more details in the
            documentation of `SpatialData.write()`.

        Notes
        -----
        When using the methods `write()` and `write_element()`, the metadata is written automatically.
        """
        if element_name is not None:
            check_valid_name(element_name)
            if element_name not in self:
                raise ValueError(f"Element with name {element_name} not found in SpatialData object.")
        if write_attrs:
            self.write_attrs(sdata_format=sdata_format)

        self.write_transformations(element_name)
        self.write_channel_names(element_name)
        # TODO: write .uns['spatialdata_attrs'] metadata for AnnData.
        # TODO: write .attrs['spatialdata_attrs'] metadata for DaskDataFrame.

        if self.has_consolidated_metadata():
            consolidate_metadata = True
        if consolidate_metadata:
            self.write_consolidated_metadata()

    def get_attrs(
        self,
        key: str,
        return_as: Literal["dict", "json", "df"] | None = None,
        sep: str = "_",
        flatten: bool = True,
    ) -> JSONValue | pd.DataFrame:
        """
        Retrieve a specific key from sdata.attrs and return it in the specified format.

        Parameters
        ----------
        key
            The key to retrieve from the attrs.
        return_as
            The format in which to return the data. Options are 'dict', 'json', 'df'.
            If None, the function returns the data in its original format.
        sep
            Separator for nested keys in flattened data. Defaults to "_".
        flatten
            If True, flatten the data if it is a mapping. Defaults to True.

        Returns
        -------
        The data associated with the specified key, returned in the specified format.
        The format can be a dictionary, JSON string, or Pandas DataFrame, depending on
        the value of `return_as`.
        """

        def _flatten_mapping(m: Mapping[str, JSONValue], parent_key: str = "", sep: str = "_") -> dict[str, JSONValue]:
            items: list[tuple[str, JSONValue]] = []
            for k, v in m.items():
                new_key = f"{parent_key}{sep}{k}" if parent_key else k
                if isinstance(v, Mapping):
                    items.extend(_flatten_mapping(v, new_key, sep=sep).items())
                else:
                    items.append((new_key, v))
            return dict(items)

        if not isinstance(key, str):
            raise TypeError("The key must be a string.")

        if not isinstance(sep, str):
            raise TypeError("Parameter 'sep_for_nested_keys' must be a string.")

        if key not in self.attrs:
            raise KeyError(f"The key '{key}' was not found in sdata.attrs.")

        data: JSONValue = self.attrs[key]

        # If the data is a mapping, flatten it
        if flatten and isinstance(data, Mapping):
            data = _flatten_mapping(data, sep=sep)

        if return_as is None:
            return data

        if return_as == "dict":
            if not isinstance(data, dict):
                raise TypeError("Cannot convert non-dictionary data to a dictionary.")
            return data

        if return_as == "json":
            try:
                return json.dumps(data)
            except (TypeError, ValueError) as e:
                raise ValueError(f"Failed to convert data to JSON: {e}") from e

        if return_as == "df":
            try:
                return pd.DataFrame([data])
            except Exception as e:
                raise ValueError(f"Failed to convert data to DataFrame: {e}") from e

        raise ValueError(f"Invalid 'return_as' value: {return_as}. Expected 'dict', 'json', 'df', or None.")

    @property
    def tables(self) -> Tables:
        """
        Return tables dictionary.

        Returns
        -------
        dict[str, AnnData]
            Either the empty dictionary or a dictionary with as values the strings representing the table names and
            as values the AnnData tables themselves.
        """
        return self._tables

    @tables.setter
    def tables(self, tables: dict[str, AnnData]) -> None:
        """Set tables."""
        self._shared_keys = self._shared_keys - set(self._tables.keys())
        self._tables = Tables(shared_keys=self._shared_keys)
        for k, v in tables.items():
            TableModel.validate(v)
            self._tables[k] = v

    @staticmethod
    def read(
        file_path: str | Path | UPath,
        selection: tuple[str] | None = None,
        reconsolidate_metadata: bool = False,
    ) -> SpatialData:
        """
        Read a SpatialData object from a Zarr storage (on-disk or remote).

        This is a convenience wrapper around :func:`spatialdata.read_zarr` that reads from a path or URL and can
        additionally repair the consolidated metadata of the store before reading it (see ``reconsolidate_metadata``).
        Compared to :func:`spatialdata.read_zarr`, it does not accept an already-open :class:`zarr.Group` and does not
        expose the ``on_bad_files`` option: corrupted or invalid elements always raise an error.

        Parameters
        ----------
        file_path
            The path or URL to the Zarr storage. To read from an already-open :class:`zarr.Group`, use
            :func:`spatialdata.read_zarr` instead.
        selection
            The elements to read (images, labels, points, shapes, table). If None, all elements are read.
        reconsolidate_metadata
            If `True`, rewrite the consolidated metadata of the store before reading it. Use this when the consolidated
            metadata is corrupted or out of date, which otherwise leads to errors when reading the data. This requires
            write access to the store.

        Returns
        -------
        The SpatialData object.

        See Also
        --------
        spatialdata.read_zarr : The underlying reader; also accepts an open :class:`zarr.Group` and can skip bad files.
        """
        from spatialdata import read_zarr

        if isinstance(file_path, zarr.Group):
            raise TypeError(
                "SpatialData.read() requires a path or URL, not an already-open zarr.Group; "
                "use spatialdata.read_zarr() to read from a zarr.Group."
            )

        if reconsolidate_metadata:
            from spatialdata._io.io_zarr import _write_consolidated_metadata

            _write_consolidated_metadata(str(file_path))

        return read_zarr(file_path, selection=selection)

    @property
    def images(self) -> Images:
        """Return images as a Dict of name to image data."""
        return self._images

    @images.setter
    def images(self, images: dict[str, Raster_T]) -> None:
        """Set images."""
        self._shared_keys = self._shared_keys - set(self._images.keys())
        self._images = Images(shared_keys=self._shared_keys)
        for k, v in images.items():
            self._images[k] = v

    @property
    def labels(self) -> Labels:
        """Return labels as a Dict of name to label data."""
        return self._labels

    @labels.setter
    def labels(self, labels: dict[str, Raster_T]) -> None:
        """Set labels."""
        self._shared_keys = self._shared_keys - set(self._labels.keys())
        self._labels = Labels(shared_keys=self._shared_keys)
        for k, v in labels.items():
            self._labels[k] = v

    @property
    def points(self) -> Points:
        """Return points as a Dict of name to point data."""
        return self._points

    @points.setter
    def points(self, points: dict[str, DaskDataFrame]) -> None:
        """Set points."""
        self._shared_keys = self._shared_keys - set(self._points.keys())
        self._points = Points(shared_keys=self._shared_keys)
        for k, v in points.items():
            self._points[k] = v

    @property
    def shapes(self) -> Shapes:
        """Return shapes as a Dict of name to shape data."""
        return self._shapes

    @shapes.setter
    def shapes(self, shapes: dict[str, GeoDataFrame]) -> None:
        """Set shapes."""
        self._shared_keys = self._shared_keys - set(self._shapes.keys())
        self._shapes = Shapes(shared_keys=self._shared_keys)
        for k, v in shapes.items():
            self._shapes[k] = v

    @property
    def coordinate_systems(self) -> list[str]:
        from spatialdata.transformations.operations import get_transformation

        all_cs = set()
        gen = self._gen_spatial_element_values()
        for obj in gen:
            transformations = get_transformation(obj, get_all=True)
            assert isinstance(transformations, dict)
            for cs in transformations:
                all_cs.add(cs)
        return list(all_cs)

    def _non_empty_elements(self) -> list[str]:
        """Get the names of the elements that are not empty.

        Returns
        -------
        non_empty_elements
            The names of the elements that are not empty.
        """
        all_elements = ["images", "labels", "points", "shapes", "tables"]
        return [
            element
            for element in all_elements
            if (getattr(self, element) is not None) and (len(getattr(self, element)) > 0)
        ]

    def __repr__(self) -> str:
        return self._gen_repr()

    def _gen_repr(
        self,
    ) -> str:
        """
        Generate a string representation of the SpatialData object.

        Returns
        -------
            The string representation of the SpatialData object.
        """
        from spatialdata._utils import _natural_keys

        def rreplace(s: str, old: str, new: str, occurrence: int) -> str:
            li = s.rsplit(old, occurrence)
            return new.join(li)

        def h(s: str) -> str:
            return hashlib.md5(repr(s).encode()).hexdigest()

        descr = "SpatialData object"
        if self.path is not None:
            descr += f", with associated Zarr store: {self.path.resolve()}"

        non_empty_elements = self._non_empty_elements()
        last_element_index = len(non_empty_elements) - 1
        for attr_index, attr in enumerate(non_empty_elements):
            last_attr = attr_index == last_element_index
            attribute = getattr(self, attr)

            descr += f"\n{h('level0')}{attr.capitalize()}"

            unsorted_elements = attribute.items()
            sorted_elements = sorted(unsorted_elements, key=lambda x: _natural_keys(x[0]))
            for k, v in sorted_elements:
                descr += f"{h('empty_line')}"
                descr_class = v.__class__.__name__
                if attr == "shapes":
                    descr += f"{h(attr + 'level1.1')}{k!r}: {descr_class} shape: {v.shape} (2D shapes)"
                elif attr == "points":
                    import pyarrow.parquet as pq

                    from spatialdata._io._utils import get_dask_backing_files

                    length: int | None = None
                    backing_files = get_dask_backing_files(v)
                    if backing_files:
                        length = sum(pq.read_metadata(f).num_rows for f in backing_files)

                    n = len(get_axes_names(v))
                    dim_string = f"({n}D points)"

                    assert len(v.shape) == 2
                    if length is not None:
                        shape_str = f"({length}, {v.shape[1]})"
                    else:
                        shape_str = (
                            "("
                            + ", ".join([(str(dim) if not isinstance(dim, Scalar) else "<Delayed>") for dim in v.shape])
                            + ")"
                        )
                    descr += f"{h(attr + 'level1.1')}{k!r}: {descr_class} with shape: {shape_str} {dim_string}"
                elif attr == "tables":
                    descr += f"{h(attr + 'level1.1')}{k!r}: {descr_class} {v.shape}"
                else:
                    if isinstance(v, DataArray):
                        dim_names = "".join(str(dim) for dim in v.dims)
                        descr += f"{h(attr + 'level1.1')}{k!r}: {descr_class}[{dim_names}] {v.shape}"
                    elif isinstance(v, DataTree):
                        shapes = []
                        dims: str | None = None
                        for pyramid_level in v:
                            dataset_names = list(v[pyramid_level].keys())
                            assert len(dataset_names) == 1
                            dataset_name = dataset_names[0]
                            vv = v[pyramid_level][dataset_name]
                            shape = vv.shape
                            if dims is None:
                                dims = "".join(str(dim) for dim in vv.dims)
                            shapes.append(shape)
                        descr += f"{h(attr + 'level1.1')}{k!r}: {descr_class}[{dims}] {', '.join(map(str, shapes))}"
                    else:
                        raise TypeError(f"Unknown type {type(v)}")
            if last_attr is True:
                descr = descr.replace(h("empty_line"), "\n  ")
            else:
                descr = descr.replace(h("empty_line"), "\n│ ")

        descr = rreplace(descr, h("level0"), "└── ", 1)
        descr = descr.replace(h("level0"), "├── ")

        for attr in ["images", "labels", "points", "tables", "shapes"]:
            descr = rreplace(descr, h(attr + "level1.1"), "    └── ", 1)
            descr = descr.replace(h(attr + "level1.1"), "    ├── ")

        from spatialdata.transformations.operations import get_transformation

        descr += "\nwith coordinate systems:\n"
        coordinate_systems = self.coordinate_systems.copy()
        coordinate_systems.sort(key=_natural_keys)
        for i, cs in enumerate(coordinate_systems):
            descr += f"    ▸ {cs!r}"
            gen = self._gen_elements()
            elements_in_cs: dict[str, list[str]] = {}
            for k, name, obj in gen:
                if not isinstance(obj, AnnData):
                    transformations = get_transformation(obj, get_all=True)
                    assert isinstance(transformations, dict)
                    target_css = transformations.keys()
                    if cs in target_css:
                        if k not in elements_in_cs:
                            elements_in_cs[k] = []
                        elements_in_cs[k].append(name)
            for element_names in elements_in_cs.values():
                element_names.sort(key=_natural_keys)
            if len(elements_in_cs) > 0:
                elements = ", ".join(
                    [
                        f"{element_name} ({element_type.capitalize()})"
                        for element_type, element_names in elements_in_cs.items()
                        for element_name in element_names
                    ]
                )
                descr += f", with elements:\n        {elements}"
            if i < len(coordinate_systems) - 1:
                descr += "\n"

        from spatialdata._io._utils import get_dask_backing_files

        def _element_path_to_element_name_with_type(element_path: str) -> str:
            element_type, element_name = element_path.split("/")
            return f"{element_name} ({element_type.capitalize()})"

        if not self.is_self_contained():
            assert self.path is not None
            descr += "\nwith the following Dask-backed elements not being self-contained:"
            description = self.elements_are_self_contained()
            for _, element_name, element in self.gen_elements():
                if not description[element_name]:
                    backing_files_str = ", ".join(get_dask_backing_files(element))
                    descr += f"\n    ▸ {element_name}: {backing_files_str}"

        if self.path is not None:
            elements_only_in_sdata, elements_only_in_zarr = self._symmetric_difference_with_zarr_store()
            if len(elements_only_in_sdata) > 0:
                descr += "\nwith the following elements not in the Zarr store:"
                for element_path in elements_only_in_sdata:
                    descr += f"\n    ▸ {_element_path_to_element_name_with_type(element_path)}"
            if len(elements_only_in_zarr) > 0:
                descr += "\nwith the following elements in the Zarr store but not in the SpatialData object:"
                for element_path in elements_only_in_zarr:
                    descr += f"\n    ▸ {_element_path_to_element_name_with_type(element_path)}"
        return descr

    def _gen_spatial_element_values(self) -> Generator[SpatialElement, None, None]:
        """
        Generate spatial element objects contained in the SpatialData instance.

        Returns
        -------
        Generator[SpatialElement, None, None]
            A generator that yields spatial element objects contained in the SpatialData instance.

        """
        for _, _, element in self._gen_spatial_elements():
            yield element

    def _gen_spatial_elements(self) -> Generator[tuple[str, str, SpatialElement], None, None]:
        """
        Generate the images, labels, points and shapes contained in the SpatialData instance.

        Returns
        -------
        A generator object that returns a tuple containing the type of the element, its name, and the element itself.
        """
        for element_type, elements in (
            ("images", self.images),
            ("labels", self.labels),
            ("points", self.points),
            ("shapes", self.shapes),
        ):
            for name, element in elements.items():
                yield element_type, name, element

    def _gen_elements(
        self, include_tables: bool = False
    ) -> Generator[tuple[str, str, SpatialElement | AnnData], None, None]:
        """
        Generate elements contained in the SpatialData instance.

        Parameters
        ----------
        include_tables
            Whether to also generate table elements.

        Returns
        -------
        A generator object that returns a tuple containing the type of the element, its name, and the element
        itself.
        """
        yield from self._gen_spatial_elements()
        if include_tables:
            for name, table in self.tables.items():
                yield "tables", name, table

    def gen_spatial_elements(
        self,
    ) -> Generator[tuple[str, str, SpatialElement], None, None]:
        """
        Generate spatial elements within the SpatialData object.

        This method generates spatial elements (images, labels, points and shapes).

        Returns
        -------
        A generator that yields tuples containing the element_type (string), name, and SpatialElement objects
        themselves.
        """
        return self._gen_spatial_elements()

    def gen_elements(
        self,
    ) -> Generator[tuple[str, str, SpatialElement | AnnData], None, None]:
        """
        Generate elements within the SpatialData object.

        This method generates elements in the SpatialData object (images, labels, points, shapes and tables)

        Returns
        -------
        A generator that yields tuples containing the name, description, and element objects themselves.
        """
        return self._gen_elements(include_tables=True)

    def _validate_element_names_are_unique(self) -> None:
        """
        Validate that the element names are unique.

        Raises
        ------
        ValueError
            If the element names are not unique.
        """
        check_all_keys_case_insensitively_unique([name for _, name, _ in self.gen_elements()], location=())

    def _find_element(self, element_name: str) -> tuple[str, str, SpatialElement | AnnData]:
        """
        Retrieve SpatialElement or Table from the SpatialData instance matching element_name.

        Parameters
        ----------
        element_name
            The name of the element to find.

        Returns
        -------
        A tuple containing the element type, element name, and the retrieved element itself.

        Notes
        -----
        Valid types are "images", "labels", "points", "shapes", and "tables".

        Raises
        ------
        KeyError
            If the element with the given name cannot be found.
        """
        found = []
        for element_type, element_name_, element in self.gen_elements():
            if element_name_ == element_name:
                found.append((element_type, element_name_, element))

        if len(found) == 0:
            raise KeyError(f"Could not find element with name {element_name!r}")

        if len(found) > 1:
            raise ValueError(f"Found multiple elements with name {element_name!r}")

        return found[0]

    def assert_element_does_not_exist(self, element_name: str) -> None:
        """Raises a key error if an element with name `element_name` already exists."""
        existing_element_names = [x[1] for x in self.gen_elements()]
        if element_name in existing_element_names:
            raise KeyError(f"Element with name '{element_name}' already exists")

    @classmethod
    def init_from_elements(
        cls,
        elements: dict[str, SpatialElement | AnnData],
        attrs: Mapping[str, JSONValue] | None = None,
    ) -> SpatialData:
        """
        Create a SpatialData object from a dict of named elements and an optional table.

        Parameters
        ----------
        elements
            A dict of named elements, e.g. SpatialElements like images and labels and AnnData tables.
        attrs
            Additional attributes to store in the SpatialData object.

        Returns
        -------
        The SpatialData object.
        """
        images: dict[str, Raster_T] = {}
        labels: dict[str, Raster_T] = {}
        points: dict[str, DaskDataFrame] = {}
        shapes: dict[str, GeoDataFrame] = {}
        tables: dict[str, AnnData] = {}
        for name, element in elements.items():
            # get_model() returns a schema only for the element type it matched, so the element has that type.
            model = get_model(element)
            if model in [Image2DModel, Image3DModel]:
                assert isinstance(element, DataArray | DataTree)
                images[name] = element
            elif model in [Labels2DModel, Labels3DModel]:
                assert isinstance(element, DataArray | DataTree)
                labels[name] = element
            elif model == PointsModel:
                assert isinstance(element, DaskDataFrame)
                points[name] = element
            elif model == TableModel:
                assert isinstance(element, AnnData)
                tables[name] = element
            else:
                assert model == ShapesModel
                assert isinstance(element, GeoDataFrame)
                shapes[name] = element
        return cls(images=images, labels=labels, points=points, shapes=shapes, tables=tables, attrs=attrs)

    def subset(
        self,
        element_names: list[str],
        filter_tables: bool = True,
        include_orphan_tables: bool = False,
    ) -> SpatialData:
        """
        Subset the SpatialData object.

        Parameters
        ----------
        element_names
            The names of the element_names to subset. If the element_name is the name of a table, this table would be
            completely included in the subset even if `filter_tables` is True.
        filter_tables
            If True (default), the table is filtered to only contain rows that are annotating regions
            contained within the element_names.
        include_orphan_tables
            If True (not default), include tables that do not annotate SpatialElement(s). Only has an effect if
            filter_tables is also set to True.

        Returns
        -------
        The subsetted SpatialData object.
        """
        elements_dict: dict[str, dict[str, SpatialElement]] = {}
        images: dict[str, Raster_T] = {}
        labels: dict[str, Raster_T] = {}
        points: dict[str, DaskDataFrame] = {}
        shapes: dict[str, GeoDataFrame] = {}
        names_tables_to_keep: set[str] = set()
        for name, image in self.images.items():
            if name in element_names:
                images[name] = image
        for name, labels_element in self.labels.items():
            if name in element_names:
                labels[name] = labels_element
        for name, points_element in self.points.items():
            if name in element_names:
                points[name] = points_element
        for name, shapes_element in self.shapes.items():
            if name in element_names:
                shapes[name] = shapes_element
        for name in self.tables:
            if name in element_names:
                names_tables_to_keep.add(name)
        for element_type, kept in (
            ("images", images),
            ("labels", labels),
            ("points", points),
            ("shapes", shapes),
        ):
            if kept:
                elements_dict[element_type] = dict(kept)
        tables = self._filter_tables(
            names_tables_to_keep,
            filter_tables,
            "elements",
            include_orphan_tables,
            elements_dict=elements_dict,
        )
        return SpatialData(images=images, labels=labels, points=points, shapes=shapes, tables=tables, attrs=self.attrs)

    def __getitem__(self, item: str) -> SpatialElement | AnnData:
        """
        Return the element with the given name.

        Parameters
        ----------
        item
            The name of the element to return.

        Returns
        -------
        The element.
        """
        _, _, element = self._find_element(item)
        return element

    def __contains__(self, key: str) -> bool:
        element_dict = {
            element_name: element_value for _, element_name, element_value in self._gen_elements(include_tables=True)
        }
        return key in element_dict

    def get(self, key: str, default_value: SpatialElement | AnnData | None = None) -> SpatialElement | AnnData | None:
        """
        Get element from SpatialData object based on corresponding name.

        Parameters
        ----------
        key
            The key to lookup in the spatial elements.
        default_value
            The default value (a SpatialElement or a table) to return if the key is not found. Default is None.

        Returns
        -------
        The SpatialData element associated with the given key, if found. Otherwise, the default value is returned.
        """
        for _, element_name_, element in self.gen_elements():
            if element_name_ == key:
                return element
        else:
            return default_value

    def __setitem__(self, key: str, value: SpatialElement | AnnData) -> None:
        """
        Add the element to the SpatialData object.

        Also create a "default" coordinate system for the element and link the element to it.

        Parameters
        ----------
        key
            The name of the element.
        value
            The element.
        """
        # get_model() returns a schema only for the element type it matched, so the value has that type.
        schema = get_model(value)
        if schema in (Image2DModel, Image3DModel):
            assert isinstance(value, DataArray | DataTree)

            self.images[key] = value
            # this will throw KeyError if we try to assign an element of different type, but with the same name as an
            # existing spatial element; will overwrite if it is the same type
            self.transformations._remove_element_from_graph_if_exists(key)
            self.transformations._add_new_element_to_graph_creating_default_cs(new_element=value, new_element_key=key)
            # TODO add transformations from element attrs to graph

        elif schema in (Labels2DModel, Labels3DModel):
            assert isinstance(value, DataArray | DataTree)

            self.labels[key] = value
            # this will throw KeyError if we try to assign an element of different type, but with the same name as an
            # existing spatial element; will overwrite if it is the same type
            self.transformations._remove_element_from_graph_if_exists(key)
            self.transformations._add_new_element_to_graph_creating_default_cs(new_element=value, new_element_key=key)
            # TODO add transformations from element attrs to graph

        elif schema == PointsModel:
            assert isinstance(value, DaskDataFrame)

            self.points[key] = value
            # this will throw KeyError if we try to assign an element of different type, but with the same name as an
            # existing spatial element; will overwrite if it is the same type
            self.transformations._remove_element_from_graph_if_exists(key)
            self.transformations._add_new_element_to_graph_creating_default_cs(new_element=value, new_element_key=key)
            # TODO add transformations from element attrs to graph

        elif schema == ShapesModel:
            assert isinstance(value, GeoDataFrame)

            self.shapes[key] = value
            # this will throw KeyError if we try to assign an element of different type, but with the same name as an
            # existing spatial element; will overwrite if it is the same type
            self.transformations._remove_element_from_graph_if_exists(key)
            self.transformations._add_new_element_to_graph_creating_default_cs(new_element=value, new_element_key=key)
            # TODO add transformations from element attrs to graph

        elif schema == TableModel:
            assert isinstance(value, AnnData)
            self.validate_table_in_spatialdata(value)
            self.tables[key] = value
            # transformation data is not stored in AnnData.attrs
        else:
            raise TypeError(f"Unknown element type with schema: {schema!r}.")

    def __delitem__(self, key: str) -> None:
        """
        Delete the element from the SpatialData object.

        Parameters
        ----------
        key
            The name of the element to delete.
        """
        element_type, _, _ = self._find_element(key)
        getattr(self, element_type).__delitem__(key)
        self.transformations._remove_element_from_graph_if_exists(key)

    @property
    def attrs(self) -> dict[str, JSONValue]:
        """
        Dictionary of global attributes on this SpatialData object.

        Notes
        -----
        The attrs must be JSON-serializable, since they are stored as Zarr attributes; writing a SpatialData
        object whose attrs contain a non-JSON-serializable value (e.g. a numpy array, a set, a DataFrame) raises
        a `TypeError`.

        Operations on SpatialData objects such as `subset()`, `query()`, ..., will pass the `.attrs` by
        reference. If you want to modify the `.attrs` without affecting the original object, you should
        either use `copy.deepcopy(sdata.attrs)` or eventually copy the SpatialData object using
        `spatialdata.deepcopy()`.
        """
        return self._attrs

    @attrs.setter
    def attrs(self, value: Mapping[str, JSONValue]) -> None:
        """
        Set the global attributes on this SpatialData object.

        Parameters
        ----------
        value
            The new attributes to set.

        Notes
        -----
        If a dict is passed, the attrs will be passed by reference, else if a mapping is passed,
        the mapping will be casted to a dict (shallow copy), i.e. if the mapping contains a dict inside,
        that dict will be passed by reference.
        """
        if isinstance(value, dict):
            # even if we call dict(value), we still get a shallow copy. For example, dict({'a': {'b': 1}}) will return
            # a new dict, {'b': 1} is passed by reference. For this reason, we just pass .attrs by reference, which is
            # more performant. The user can always use copy.deepcopy(sdata.attrs), or spatialdata.deepcopy(sdata), to
            # get the attrs deepcopied.
            self._attrs = value
        else:
            self._attrs = dict(value)

    def filter_by_table_query(
        self,
        table_name: str,
        filter_tables: bool = True,
        element_names: list[str] | None = None,
        obs_expr: Predicates | None = None,
        var_expr: Predicates | None = None,
        x_expr: Predicates | None = None,
        obs_names_expr: Predicates | None = None,
        var_names_expr: Predicates | None = None,
        layer: str | None = None,
        how: Literal["left", "left_exclusive", "inner", "right", "right_exclusive"] = "right",
    ) -> SpatialData:
        """
        Filter the SpatialData object based on a set of table queries.

        Please see
        :func:`query.relational_query.filter_by_table_query` for the complete docstring.
        """
        from spatialdata._core.query.relational_query import filter_by_table_query

        return filter_by_table_query(
            self,
            table_name=table_name,
            filter_tables=filter_tables,
            element_names=element_names,
            obs_expr=obs_expr,
            var_expr=var_expr,
            x_expr=x_expr,
            obs_names_expr=obs_names_expr,
            var_names_expr=var_names_expr,
            layer=layer,
            how=how,
        )


class QueryManager:
    """Perform queries on SpatialData objects."""

    def __init__(self, sdata: SpatialData):
        self._sdata = sdata

    def bounding_box(
        self,
        axes: tuple[str, ...],
        min_coordinate: ArrayLike,
        max_coordinate: ArrayLike,
        target_coordinate_system: str,
        filter_table: bool = True,
    ) -> SpatialData:
        """
        Perform a bounding box query on the SpatialData object.

        Please see
        :func:`spatialdata.bounding_box_query` for the complete docstring.
        """
        from spatialdata._core.query.spatial_query import bounding_box_query

        return bounding_box_query(  # type: ignore[return-value]
            self._sdata,
            axes=axes,
            min_coordinate=min_coordinate,
            max_coordinate=max_coordinate,
            target_coordinate_system=target_coordinate_system,
            filter_table=filter_table,
        )

    def polygon(
        self,
        polygon: Polygon | MultiPolygon,
        target_coordinate_system: str,
        filter_table: bool = True,
        clip: bool = False,
    ) -> SpatialData:
        """
        Perform a polygon query on the SpatialData object.

        Please see
        :func:`spatialdata.polygon_query` for the complete docstring.
        """
        from spatialdata._core.query.spatial_query import polygon_query

        return polygon_query(  # type: ignore[return-value]
            self._sdata,
            polygon=polygon,
            target_coordinate_system=target_coordinate_system,
            filter_table=filter_table,
            clip=clip,
        )

    def __call__(self, request: BaseSpatialRequest, **kwargs) -> SpatialData:  # type: ignore[no-untyped-def]
        from spatialdata._core.query.spatial_query import BoundingBoxRequest

        if not isinstance(request, BoundingBoxRequest):
            raise TypeError("unknown request type")
        # TODO: request doesn't contain filter_table. If the user doesn't specify this in kwargs, it will be set
        #  to it's default value. This could be a bit unintuitive and
        #  we may want to change make things more explicit.
        return self.bounding_box(**request.to_dict(), **kwargs)
