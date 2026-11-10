from __future__ import annotations

import numpy as np

from spatialdata._types import ArrayLike
from spatialdata.transformations._graph import vert



class IncompatibleCoordSystemsError(Exception):
    def __init__(self, input: vert.CoordSystem, output: vert.CoordSystem, message: str | None = None) -> None:
        self.input = input
        self.output = output
        super().__init__(message or "Output axes can't be mapped to input axes")

class MissingAxisError(Exception):
    def __init__(self, axis: vert.Axis, cs: vert.CoordSystem) -> None:
        self.axis = axis
        self.cs = cs
        super().__init__(f"Axis {axis.name} is not in coordinate system {cs}")

class UnexpectedShapeError(Exception):
    def __init__(
        self,
        *,
        array_shape: tuple[int, ...],
        expected_shape: tuple[int, ...] | str | None = None,
        array_name: str | None = None,
    ) -> None:
        self.array_shape = array_shape
        self.expected_shape = expected_shape
        message = "Unexpected array shape"
        if array_name is not None:
            message += f"for '{array_name}'"
        message += f": {array_shape}"
        if expected_shape is not None:
            message += f" instead of {expected_shape}"
        super().__init__(message)


class DeterminantDifferentFromOne(Exception):
    def __init__(self, matrix: ArrayLike) -> None:
        self.matrix = matrix
        super().__init__("Matrix does not have det(M) == 1")


class NotOrthonormalError(Exception):
    def __init__(self, matrix: ArrayLike) -> None:
        self.matrix = matrix
        super().__init__("Matrix is not orthonormal")


class EmptyTransformSequenceError(Exception):
    def __init__(self) -> None:
        super().__init__("Empty sequence of transformations")


class AxisRedefinitionError(Exception):
    def __init__(self, axis: vert.Axis) -> None:
        self.axis = axis
        super().__init__(f"Axis {axis.name} is defined multiple times")


class UnmappedAxisError(Exception):
    def __init__(self, axis: vert.Axis, cs: vert.CoordSystem) -> None:
        self.axis = axis
        self.cs = cs
        super().__init__(f"Axis {axis.name} from coordinate system {cs} is not mapped to anything")


class NonZeroDroppedAxisError(ValueError):
    """
    Raised by :class:`DynamicDropAxisEdge` when a column that is supposed to be
    dropped does not contain only zeros.

    Parameters
    ----------
    axis_name : str
        Name of the axis whose column violated the zero‑only requirement.
    expected : float
        The constant value that was expected (always ``0`` in the current
        implementation).
    observed : numpy.ndarray
        The full column extracted from the input points that contains the
        offending values.
    """

    def __init__(self, axis_name: str, expected: float, observed: np.ndarray) -> None:
        self.axis_name = axis_name
        self.expected = expected
        self.observed = observed
        super().__init__(
            f"Axis '{axis_name}' contains non‑zero values; "
            f"expected all entries to be {expected}, but observed {observed}"
        )
