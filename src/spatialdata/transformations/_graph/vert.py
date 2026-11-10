# pyright: strict

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final

import ome_zarr_models.v06.coordinate_transforms as ozm06ct

from spatialdata.literals import NgffAxisType, axis_type_mapping_ngff
from spatialdata.transformations._graph.exceptions import AxisParsingException


@dataclass(frozen=True)
class Axis:
    """Representation of a coordinate system axis"""

    name: Final[str]
    type: Final[NgffAxisType]
    discrete: bool | None
    "this ios just for round-tripping NGFF for now and maybe should be moved out of here"
    unit: Final[str | None] = None
    "unit of the axis. For a set of valid options see https://ngff.openmicroscopy.org/"
    long_name: Final[str | None] = None
    "a longer, human-friendly name for this axis"

    def cloned_with(self, *, unit: str | None) -> Axis:
        return Axis(
            name=self.name,
            type=self.type,
            discrete=self.discrete,
            unit=unit or self.unit,
            long_name=self.long_name,
        )

    def __hash__(self) -> int:
        return hash((self.name, self.type, self.unit, self.long_name))

    def __repr__(self) -> str:
        return f"Axis(name={self.name}, type={self.type})"

    def __eq__(self, value: object, /) -> bool:
        if not isinstance(value, Axis):
            return False
        return (
            self.name == value.name
            and self.type == value.type
            and self.unit == value.unit
            and self.long_name == value.long_name
        )

    @classmethod
    def try_from_model(cls, model: ozm06ct.Axis) -> Axis:
        """
        Parse an `Axis` from an ome-zarr-models axis model.

        Raises
        ------
        AxisParsingException
            if `model` doesn't have a name, has a type other than "channel" or "space", or has a unit
            that isn't a string or None
        """

        name = model.name
        if name is None:
            raise AxisParsingException("Axis doesn't have a name")
        if model.type is None:
            raise AxisParsingException("Axis doesn't have a type")
        try:
            axis_type = NgffAxisType(model.type)
        except ValueError as ve:
            raise AxisParsingException(f"Can't handle axis of type {model.type}") from ve
        if not isinstance(model.unit, (str, type(None))):
            raise AxisParsingException("Can't handle axis unit")
        return Axis(
            name=name,
            type=axis_type,
            unit=model.unit,
            long_name=model.longName,
            discrete=model.discrete,
        )

    def to_model(self) -> ozm06ct.Axis:
        return ozm06ct.Axis(
            discrete=self.discrete,
            longName=self.long_name,
            name=self.name,
            type=self.type,
            unit=self.unit,
        )

    @classmethod
    def from_spatialdata_axis_name(cls, axis_name: str, unit: None = None) -> Axis:
        """
        Create an Axis from a spatialdata axis name.

        Parameters
        ----------
        axis_name
            The name of the axis (e.g., 'x', 'y', 'z', 'c').
        unit
            Optional unit for the axis.

        Returns
        -------
        An Axis object with the specified name and corresponding type.
        """
        return cls(name=axis_name, type=axis_type_mapping_ngff[axis_name], unit=unit, discrete=None)


class CoordSystemParsingException(Exception):
    pass


class DuplicateAxisNameError(Exception):
    def __init__(self, *, axis_name: str) -> None:
        self.axis_name = axis_name
        super().__init__(f"Axis name '{axis_name}' is used more than once")


@dataclass(frozen=True)
class CoordSystem:
    """
    Representation of a coordinate system.
    """

    axes: Final[tuple[Axis, ...]]
    """A virtual coordinate system exists as an intermediate step between
    non-virtual coordinate systems and is usually ignored during serialization"""

    def __post_init__(self) -> None:
        """
        Raises
        ------
        DuplicateAxisNameError
            if `axes` contains axes with duplicate names
        """
        seen_names: set[str] = set()
        for axis in self.axes:
            if axis.name in seen_names:
                raise DuplicateAxisNameError(axis_name=axis.name)
            seen_names.add(axis.name)

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(axes={self.axes})"

    def __hash__(self) -> int:
        return hash(self.axes)

    @classmethod
    def try_from_model(cls, model: ozm06ct.CoordinateSystem) -> CoordSystem:
        """
        Parse a `CoordSystem` from an ome-zarr-models coordinate system model.

        Raises
        ------
        AxisParsingException
            if any axis in `model.axes` fails to parse
        DuplicateAxisNameError
            if `model.axes` contains axes with duplicate names
        """
        return CoordSystem(
            axes=tuple(Axis.try_from_model(axis) for axis in model.axes),
        )

    def to_model(self, name: str) -> ozm06ct.CoordinateSystem:
        return ozm06ct.CoordinateSystem(
            name=name,
            axes=tuple(ax.to_model() for ax in self.axes),
        )

    @property
    def num_axes(self) -> int:
        return len(self.axes)

    @property
    def axes_names(self) -> tuple[str, ...]:
        """Get axes' names"""
        return tuple([ax.name for ax in self.axes])

    @property
    def axes_types(self) -> tuple[str, ...]:
        """Get axes' types"""
        return tuple([ax.type for ax in self.axes])

    def has_axis(self, name: str) -> bool:
        """
        Check the coordinate system has an axis of the given name.

        Parameters
        ----------
        name
            name of the axis.
        """
        return any(axis.name == name for axis in self.axes)

    def get_axis(self, name: str) -> Axis | None:
        """Get the axis by name"""
        for axis in self.axes:
            if axis.name == name:
                return axis
        return None

    def get_spatial_axes(self) -> Sequence[Axis]:
        return [axis for axis in self.axes if axis.type == "space"]

    @classmethod
    def create_dummy(cls, *, axes: int | Sequence[Axis]) -> CoordSystem:
        if isinstance(axes, int):
            axes = tuple(
                Axis(
                    name=f"axis_{ax_idx}",
                    type=NgffAxisType.SPACE,
                    discrete=None,
                )
                for ax_idx in range(axes)
            )
        else:
            axes = tuple(axes)

        return CoordSystem(
            axes=axes,
        )
