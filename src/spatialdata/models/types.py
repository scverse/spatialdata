from __future__ import annotations
from dataclasses import dataclass
from pathlib import PurePosixPath
from typing import Final

from dask.dataframe import DataFrame as DaskDataFrame
from geopandas import GeoDataFrame
from xarray import DataArray, DataTree

SpatialElement = DataArray | DataTree | GeoDataFrame | DaskDataFrame

@dataclass(frozen=True, eq=True)
class ElementKey:
    namespace: Final[PurePosixPath]
    name: Final[str]

    def __post_init__(self):
        assert not self.namespace.is_absolute()

    @classmethod
    def plain(cls, name: str) -> ElementKey:
        return ElementKey(namespace=PurePosixPath(""), name=name)

    @classmethod
    def from_path(cls, path: PurePosixPath) -> ElementKey:
        return ElementKey(namespace=path.parent, name=path.name)

    @classmethod
    def from_str(cls, raw: str) -> ElementKey:
        return ElementKey.from_path(PurePosixPath(raw))

    def to_path(self) -> PurePosixPath:
        return self.namespace / self.name

    def is_sibling_of(self, other: ElementKey) -> bool:
        return self.namespace == other.namespace

    def is_relative_to(self, other: ElementKey) -> bool:
        return self.namespace.is_relative_to(other.namespace)

