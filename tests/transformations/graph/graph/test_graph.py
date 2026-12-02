#!/usr/bin/env python3
from __future__ import annotations

import numpy as np
import pytest

from spatialdata.literals import NgffAxisType
from spatialdata.transformations._graph import (
    AffineEdge,
    Axis,
    BaseTransformationEdge,
    CoordinateSystemNotFoundError,
    CoordSystem,
    ScaleEdge,
    SequenceEdge,
    TransformationGraph,
    TransformationNotFoundError,
    TransformationPathAmbiguousError,
    TransformationPathAmbiguousMultipleEdgeExpectedError,
    TransformationPathAmbiguousNoEdgeExpectedError,
    TransformationPathNotFoundError,
    TranslationEdge,
)
from spatialdata.transformations._graph.exceptions import CoordinateSystemHasTransformationsError
from spatialdata.transformations._graph.graph import CsVert, Edge, EdgeAttrs, EdgeKey, UserCreated

CS_XY = CoordSystem(
    axes=(
        Axis(name="x", type=NgffAxisType.SPACE, unit="micrometer", discrete=None),
        Axis(name="y", type=NgffAxisType.SPACE, unit="micrometer", discrete=None),
    ),
)


def test_add_coordinate_system():
    """Test adding a coordinate system."""
    tm = TransformationGraph()

    v1 = tm.add_vert(cs=CS_XY, provenance=UserCreated("cs1"))
    assert v1 in tm.verts().collect(list)
    assert v1.coord_system == CS_XY
    assert v1.name == "cs1"


def test_add_coordinate_system_duplicate():
    """Test adding a user-created coordinate system with an already existing name"""
    tm = TransformationGraph()

    tm.add_vert(cs=CS_XY, provenance=UserCreated("cs1"))
    with pytest.raises(ValueError, match="There is another node with the same name"):
        tm.add_vert(cs=CS_XY, provenance=UserCreated("cs1"))


def test_remove_coordinate_system():
    """Test removing a coordinate system."""
    tm = TransformationGraph()

    v1 = tm.add_vert(cs=CS_XY, provenance=UserCreated("cs1"))
    tm.remove_vert(v1)

    assert v1 not in tm.verts().collect(list)


def test_remove_coordinate_system_nonexistent():
    """Test that removing a non-existent coordinate system raises CoordinateSystemNotFoundError."""
    tm = TransformationGraph()

    # Add the coordinate system first
    v1 = tm.add_vert(cs=CS_XY, provenance=UserCreated("cs1"))

    # Remove it
    tm.remove_vert(v1)

    # Try to remove it again - should raise CoordinateSystemNotFoundError
    with pytest.raises(CoordinateSystemNotFoundError):
        tm.remove_vert(v1)


def test_coordinate_system_with_associated_transformations():
    """
    Test that asserting that a coordinate system with associated transformations has no transformations raises
    CoordinateSystemHasTransformationsError.
    """
    tm = TransformationGraph()
    v1 = tm.add_vert(cs=CS_XY, provenance=UserCreated("cs1"))
    v2 = tm.add_vert(cs=CS_XY, provenance=UserCreated("cs2"))
    tm.add_edge(v1, v2, TranslationEdge(translation=np.array([-1.0, -2.0]), input=CS_XY, output=CS_XY), name=None)

    with pytest.raises(CoordinateSystemHasTransformationsError, match="has transformations"):
        tm.assert_coordinate_system_has_no_transformations(v1)

    with pytest.raises(CoordinateSystemHasTransformationsError, match="has transformations"):
        tm.assert_coordinate_system_has_no_transformations(v2)


def test_list_coordinate_systems():
    """Test listing all coordinate systems."""
    tm = TransformationGraph()
    v1 = tm.add_vert(cs=CS_XY, provenance=UserCreated("cs1"))
    v2 = tm.add_vert(cs=CS_XY, provenance=UserCreated("cs2"))

    systems = tm.verts().collect(list)
    assert len(systems) == 2
    assert v1 in systems
    assert v2 in systems


def test_add_transformation():
    """Test adding a transformation between coordinate systems."""
    tm = TransformationGraph()
    v1 = tm.add_vert(cs=CS_XY, provenance=UserCreated("cs1"))
    v2 = tm.add_vert(cs=CS_XY, provenance=UserCreated("cs2"))
    transform_edge = TranslationEdge(translation=np.array([-1.0, -2.0]), input=CS_XY, output=CS_XY)

    edge_key = tm.add_edge(v1, v2, transform_edge, name=None)

    [edge] = tm.edges(fro=v1, to=v2).collect(list)
    assert edge.key == edge_key
    assert edge.attrs["transform"] is transform_edge


def test_add_transformation_existing_edge():
    """Test adding a transformation between coordinate systems that already have an edge."""
    tm = TransformationGraph()
    v1 = tm.add_vert(cs=CS_XY, provenance=UserCreated("cs1"))
    v2 = tm.add_vert(cs=CS_XY, provenance=UserCreated("cs2"))
    transform_edge = TranslationEdge(translation=np.array([-1.0, -2.0]), input=CS_XY, output=CS_XY)

    tm.add_edge(v1, v2, transform_edge, name=None)
    assert len(tm.edges(fro=v1, to=v2).collect(list)) == 1

    # Add same transformation again between the same coordinate systems
    tm.add_edge(v1, v2, transform_edge, name=None)

    assert len(tm.edges(fro=v1, to=v2).collect(list)) == 2


def test_add_transformation_nonexistent_cs():
    """Test that adding a transformation with non-existent coordinate systems raises CoordinateSystemNotFoundError."""
    tm = TransformationGraph()
    transform_edge = TranslationEdge(translation=np.array([-1.0, -2.0]), input=CS_XY, output=CS_XY)

    # verts that were never added to `tm`
    v1 = CsVert(CS_XY, UserCreated("cs1"))
    v2 = CsVert(CS_XY, UserCreated("cs2"))

    expected_msg = "Coordinate system .* not found in the transformation manager."
    with pytest.raises(CoordinateSystemNotFoundError, match=expected_msg):
        tm.add_edge(v1, v2, transform_edge, name=None)

    # Add one coordinate system
    v1 = tm.add_vert(cs=CS_XY, provenance=UserCreated("cs1"))

    with pytest.raises(CoordinateSystemNotFoundError, match=expected_msg):
        tm.add_edge(v1, v2, transform_edge, name=None)


def test_get_direct_transformations():
    """Test getting an existing transformation."""
    tm = TransformationGraph()
    v1 = tm.add_vert(cs=CS_XY, provenance=UserCreated("cs1"))
    v2 = tm.add_vert(cs=CS_XY, provenance=UserCreated("cs2"))
    transform_edge = TranslationEdge(translation=np.array([-1.0, -2.0]), input=CS_XY, output=CS_XY)

    tm.add_edge(v1, v2, transform_edge, name=None)

    retrieved = tm.edges(fro=v1, to=v2).collect(list)
    assert len(retrieved) == 1
    assert retrieved[0].attrs["transform"] is transform_edge


def test_get_direct_transformations_nonexistent():
    """Test getting a non-existent transformation."""
    tm = TransformationGraph()
    v1 = tm.add_vert(cs=CS_XY, provenance=UserCreated("cs1"))
    v2 = tm.add_vert(cs=CS_XY, provenance=UserCreated("cs2"))

    retrieved = tm.edges(fro=v1, to=v2).collect(list)
    assert retrieved == []


def test_remove_all_transformations_between_coordinate_systems():
    """Test removing all transformations  between coordinate systems."""
    tm = TransformationGraph()
    v1 = tm.add_vert(cs=CS_XY, provenance=UserCreated("cs1"))
    v2 = tm.add_vert(cs=CS_XY, provenance=UserCreated("cs2"))

    tm.add_edge(v1, v2, TranslationEdge(translation=np.array([-1.0, -2.0]), input=CS_XY, output=CS_XY), name=None)
    assert tm.edges_between(v1, v2).any()

    tm.remove_all_transformations_between_coordinate_systems(v1, v2)
    assert not tm.edges_between(v1, v2).any()


def test_remove_all_transformation_nonexistent():
    """Test that removing non-existent transformations between coordinate systems removes nothing."""
    tm = TransformationGraph()
    v1 = tm.add_vert(cs=CS_XY, provenance=UserCreated("cs1"))
    v2 = tm.add_vert(cs=CS_XY, provenance=UserCreated("cs2"))

    tm.remove_all_transformations_between_coordinate_systems(v1, v2)
    assert not tm.edges_between(v1, v2).any()
    assert tm.verts().collect(list) == [v1, v2]


def test_remove_specific_transformation_between_coordinate_systems():
    """Test removing specific transformation between coordinate systems."""
    tm = TransformationGraph()
    v3 = tm.add_vert(cs=CS_XY, provenance=UserCreated("cs3"))
    v5 = tm.add_vert(cs=CS_XY, provenance=UserCreated("cs5"))

    edge_key6 = tm.add_edge(v3, v5, ScaleEdge(scale=np.array([2, 2]), input=CS_XY, output=CS_XY), name=None)
    edge_key7 = tm.add_edge(
        v3,
        v5,
        AffineEdge(linear=np.identity(2), translation=np.array([0, 0]), input=CS_XY, output=CS_XY),
        name=None,
    )

    edge7 = next(tm.edges(fro=v3, to=v5).filter(lambda e, _: e.key == edge_key7))
    tm.remove_transformation(edge7)

    remaining_keys = [e.key for e in tm.edges(fro=v3, to=v5)]
    assert remaining_keys == [edge_key6]


def test_remove_specific_transformation_between_coordinate_systems_non_existent():
    """
    Test that removing non-existent specific transformation between coordinate systems raises
    TransformationNotFoundError.
    """
    tm = TransformationGraph()
    v3 = tm.add_vert(cs=CS_XY, provenance=UserCreated("cs3"))
    v5 = tm.add_vert(cs=CS_XY, provenance=UserCreated("cs5"))

    edge = Edge(
        origin=v3,
        target=v5,
        attrs=EdgeAttrs(
            name=None,
            transform=AffineEdge(linear=np.identity(2), translation=np.array([0, 0]), input=CS_XY, output=CS_XY),
        ),
        key=EdgeKey.create(),
    )
    with pytest.raises(TransformationNotFoundError, match="Transformation from 'cs3' to 'cs5' not found"):
        tm.remove_transformation(edge)


def assert_sequences_equivalent(
    result_sequences: list[SequenceEdge], expected_transform_lists: list[list[BaseTransformationEdge]]
):

    assert len(result_sequences) == len(expected_transform_lists)
    assert all(isinstance(x, SequenceEdge) for x in result_sequences)
    transformation_sequences_found = [x.transformations for x in result_sequences]
    assert set(map(tuple, expected_transform_lists)) == set(map(tuple, transformation_sequences_found))


def test_get_all_shortest_transformation_sequences_direct():
    """Test getting all shortest transformation sequences for a direct transformation path."""
    tm = TransformationGraph()
    v1 = tm.add_vert(cs=CS_XY, provenance=UserCreated("cs1"))
    v2 = tm.add_vert(cs=CS_XY, provenance=UserCreated("cs2"))
    v3 = tm.add_vert(cs=CS_XY, provenance=UserCreated("cs3"))
    tm.add_vert(cs=CS_XY, provenance=UserCreated("cs4"))
    cs1_to_cs2 = TranslationEdge(translation=np.array([1.0, 2.0]), input=CS_XY, output=CS_XY)
    cs2_to_cs3 = TranslationEdge(translation=np.array([3.0, 4.0]), input=CS_XY, output=CS_XY)
    cs1_to_cs3 = TranslationEdge(translation=np.array([4.0, 6.0]), input=CS_XY, output=CS_XY)

    tm.add_edge(v1, v2, cs1_to_cs2, name=None)
    tm.add_edge(v2, v3, cs2_to_cs3, name=None)
    tm.add_edge(v1, v3, cs1_to_cs3, name=None)

    sequences = tm.get_all_shortest_transformation_sequences(v1, v3)
    assert_sequences_equivalent(sequences, [[cs1_to_cs3]])


def test_get_all_shortest_transformation_sequences_indirect_one_path():
    """Test getting all shortest transformation sequences for one indirect transformation path."""
    tm = TransformationGraph()
    v1 = tm.add_vert(cs=CS_XY, provenance=UserCreated("cs1"))
    v2 = tm.add_vert(cs=CS_XY, provenance=UserCreated("cs2"))
    v3 = tm.add_vert(cs=CS_XY, provenance=UserCreated("cs3"))
    cs1_to_cs2 = TranslationEdge(translation=np.array([1.0, 2.0]), input=CS_XY, output=CS_XY)
    cs2_to_cs3 = TranslationEdge(translation=np.array([3.0, 4.0]), input=CS_XY, output=CS_XY)

    tm.add_edge(v1, v2, cs1_to_cs2, name=None)
    tm.add_edge(v2, v3, cs2_to_cs3, name=None)

    sequences = tm.get_all_shortest_transformation_sequences(v1, v3)
    assert_sequences_equivalent(sequences, [[cs1_to_cs2, cs2_to_cs3]])


def test_get_all_shortest_transformation_sequences_indirect_two_paths():
    """Test getting all shortest transformation sequences for two indirect transformation paths."""
    tm = TransformationGraph()
    v1 = tm.add_vert(cs=CS_XY, provenance=UserCreated("cs1"))
    v2 = tm.add_vert(cs=CS_XY, provenance=UserCreated("cs2"))
    v3 = tm.add_vert(cs=CS_XY, provenance=UserCreated("cs3"))
    v4 = tm.add_vert(cs=CS_XY, provenance=UserCreated("cs4"))
    cs1_to_cs2 = TranslationEdge(translation=np.array([1.0, 2.0]), input=CS_XY, output=CS_XY)
    cs2_to_cs3 = TranslationEdge(translation=np.array([3.0, 4.0]), input=CS_XY, output=CS_XY)
    cs1_to_cs4 = TranslationEdge(translation=np.array([3.0, 4.0]), input=CS_XY, output=CS_XY)
    cs4_to_cs3 = TranslationEdge(translation=np.array([1.0, 2.0]), input=CS_XY, output=CS_XY)

    tm.add_edge(v1, v2, cs1_to_cs2, name=None)
    tm.add_edge(v2, v3, cs2_to_cs3, name=None)
    tm.add_edge(v1, v4, cs1_to_cs4, name=None)
    tm.add_edge(v4, v3, cs4_to_cs3, name=None)

    sequences = tm.get_all_shortest_transformation_sequences(v1, v3)
    assert_sequences_equivalent(sequences, [[cs1_to_cs4, cs4_to_cs3], [cs1_to_cs2, cs2_to_cs3]])


def test_get_all_shortest_transformation_sequences_no_path():
    """Test that getting all shortest transformation sequences with no path raises TransformationPathNotFoundError."""
    tm = TransformationGraph()
    v1 = tm.add_vert(cs=CS_XY, provenance=UserCreated("cs1"))
    v2 = tm.add_vert(cs=CS_XY, provenance=UserCreated("cs2"))
    v3 = tm.add_vert(cs=CS_XY, provenance=UserCreated("cs3"))
    v4 = tm.add_vert(cs=CS_XY, provenance=UserCreated("cs4"))

    tm.add_edge(v1, v2, TranslationEdge(translation=np.array([1.0, 2.0]), input=CS_XY, output=CS_XY), name=None)
    tm.add_edge(v2, v3, TranslationEdge(translation=np.array([3.0, 4.0]), input=CS_XY, output=CS_XY), name=None)

    with pytest.raises(TransformationPathNotFoundError, match="No transformation path found from cs1 to cs4"):
        tm.get_all_shortest_transformation_sequences(v1, v4)


def test_get_all_shortest_transformation_sequences_multiple_paths_multiple_edges_success():
    """Test getting all shortest transformation sequences, with multiple path and multiple edges between nodes."""
    tm = TransformationGraph()
    v1 = tm.add_vert(cs=CS_XY, provenance=UserCreated("cs1"))
    v2 = tm.add_vert(cs=CS_XY, provenance=UserCreated("cs2"))
    v3 = tm.add_vert(cs=CS_XY, provenance=UserCreated("cs3"))
    v4 = tm.add_vert(cs=CS_XY, provenance=UserCreated("cs4"))
    v5 = tm.add_vert(cs=CS_XY, provenance=UserCreated("cs5"))
    cs1_to_cs2 = TranslationEdge(translation=np.array([1.0, 2.0]), input=CS_XY, output=CS_XY)
    cs2_to_cs3 = TranslationEdge(translation=np.array([3.0, 4.0]), input=CS_XY, output=CS_XY)
    cs1_to_cs4 = TranslationEdge(translation=np.array([3.0, 4.0]), input=CS_XY, output=CS_XY)
    cs4_to_cs3 = TranslationEdge(translation=np.array([1.0, 2.0]), input=CS_XY, output=CS_XY)
    cs3_to_cs5_scale = ScaleEdge(scale=np.array([2, 2]), input=CS_XY, output=CS_XY)
    cs3_to_cs5_affine = AffineEdge(linear=np.identity(2), translation=np.array([0, 0]), input=CS_XY, output=CS_XY)

    tm.add_edge(v1, v2, cs1_to_cs2, name=None)
    tm.add_edge(v2, v3, cs2_to_cs3, name=None)
    tm.add_edge(v1, v4, cs1_to_cs4, name=None)
    tm.add_edge(v4, v3, cs4_to_cs3, name=None)
    scale_key = tm.add_edge(v3, v5, cs3_to_cs5_scale, name=None)
    tm.add_edge(v3, v5, cs3_to_cs5_affine, name=None)

    sequences = tm.get_all_shortest_transformation_sequences(v1, v5, expected_intermediate_edge_keys=[scale_key])
    assert_sequences_equivalent(
        sequences,
        [[cs1_to_cs2, cs2_to_cs3, cs3_to_cs5_scale], [cs1_to_cs4, cs4_to_cs3, cs3_to_cs5_scale]],
    )


def test_get_all_shortest_transformation_sequences_multiple_paths_multiple_edges_failure():
    """Test getting all shortest transformation sequences, with multiple path and multiple edges between nodes."""
    tm = TransformationGraph()
    v1 = tm.add_vert(cs=CS_XY, provenance=UserCreated("cs1"))
    v2 = tm.add_vert(cs=CS_XY, provenance=UserCreated("cs2"))
    v3 = tm.add_vert(cs=CS_XY, provenance=UserCreated("cs3"))
    v4 = tm.add_vert(cs=CS_XY, provenance=UserCreated("cs4"))
    v5 = tm.add_vert(cs=CS_XY, provenance=UserCreated("cs5"))

    tm.add_edge(v1, v2, TranslationEdge(translation=np.array([1.0, 2.0]), input=CS_XY, output=CS_XY), name=None)
    tm.add_edge(v2, v3, TranslationEdge(translation=np.array([3.0, 4.0]), input=CS_XY, output=CS_XY), name=None)
    tm.add_edge(v1, v4, TranslationEdge(translation=np.array([3.0, 4.0]), input=CS_XY, output=CS_XY), name=None)
    tm.add_edge(v4, v3, TranslationEdge(translation=np.array([1.0, 2.0]), input=CS_XY, output=CS_XY), name=None)
    tm.add_edge(v3, v5, ScaleEdge(scale=np.array([2, 2]), input=CS_XY, output=CS_XY), name=None)
    tm.add_edge(
        v3,
        v5,
        AffineEdge(linear=np.identity(2), translation=np.array([0, 0]), input=CS_XY, output=CS_XY),
        name=None,
    )

    with pytest.raises(TransformationPathAmbiguousError, match="Transformation Path ambiguous from cs1 to cs5."):
        tm.get_all_shortest_transformation_sequences(v1, v5)


def test_get_all_transformation_sequences():
    """Test getting all transformation sequences."""
    tm = TransformationGraph()
    v1 = tm.add_vert(cs=CS_XY, provenance=UserCreated("cs1"))
    v2 = tm.add_vert(cs=CS_XY, provenance=UserCreated("cs2"))
    v3 = tm.add_vert(cs=CS_XY, provenance=UserCreated("cs3"))
    v4 = tm.add_vert(cs=CS_XY, provenance=UserCreated("cs4"))
    cs1_to_cs2 = TranslationEdge(translation=np.array([1.0, 2.0]), input=CS_XY, output=CS_XY)
    cs2_to_cs3 = TranslationEdge(translation=np.array([3.0, 4.0]), input=CS_XY, output=CS_XY)
    cs3_to_cs4 = ScaleEdge(scale=np.array([2, 2]), input=CS_XY, output=CS_XY)
    cs1_to_cs3 = TranslationEdge(translation=np.array([4.0, 6.0]), input=CS_XY, output=CS_XY)

    tm.add_edge(v1, v2, cs1_to_cs2, name=None)
    tm.add_edge(v2, v3, cs2_to_cs3, name=None)
    tm.add_edge(v3, v4, cs3_to_cs4, name=None)
    tm.add_edge(v1, v3, cs1_to_cs3, name=None)

    sequences = tm.get_all_transformation_sequences(v1, v4)
    assert_sequences_equivalent(sequences, [[cs1_to_cs2, cs2_to_cs3, cs3_to_cs4], [cs1_to_cs3, cs3_to_cs4]])


def test_get_all_transformation_sequences_multiple_paths():
    """Test getting all transformation sequences, with multiple path and multiple edges between nodes."""
    tm = TransformationGraph()
    v1 = tm.add_vert(cs=CS_XY, provenance=UserCreated("cs1"))
    v2 = tm.add_vert(cs=CS_XY, provenance=UserCreated("cs2"))
    v3 = tm.add_vert(cs=CS_XY, provenance=UserCreated("cs3"))
    v4 = tm.add_vert(cs=CS_XY, provenance=UserCreated("cs4"))
    cs1_to_cs2 = TranslationEdge(translation=np.array([1.0, 2.0]), input=CS_XY, output=CS_XY)
    cs2_to_cs3 = TranslationEdge(translation=np.array([3.0, 4.0]), input=CS_XY, output=CS_XY)
    cs1_to_cs4 = TranslationEdge(translation=np.array([3.0, 4.0]), input=CS_XY, output=CS_XY)
    cs4_to_cs3 = TranslationEdge(translation=np.array([1.0, 2.0]), input=CS_XY, output=CS_XY)
    cs1_to_cs3 = TranslationEdge(translation=np.array([4.0, 6.0]), input=CS_XY, output=CS_XY)

    tm.add_edge(v1, v2, cs1_to_cs2, name=None)
    tm.add_edge(v2, v3, cs2_to_cs3, name=None)
    tm.add_edge(v1, v4, cs1_to_cs4, name=None)
    tm.add_edge(v4, v3, cs4_to_cs3, name=None)
    tm.add_edge(v1, v3, cs1_to_cs3, name=None)

    sequences = tm.get_all_transformation_sequences(v1, v3)
    assert_sequences_equivalent(sequences, [[cs1_to_cs2, cs2_to_cs3], [cs1_to_cs4, cs4_to_cs3], [cs1_to_cs3]])


def test_get_all_transformation_sequences_multiple_paths_multiple_edges_success():
    """Test getting all transformation sequences, with multiple paths and multiple edges between nodes."""
    tm = TransformationGraph()
    v1 = tm.add_vert(cs=CS_XY, provenance=UserCreated("cs1"))
    v2 = tm.add_vert(cs=CS_XY, provenance=UserCreated("cs2"))
    v3 = tm.add_vert(cs=CS_XY, provenance=UserCreated("cs3"))
    v4 = tm.add_vert(cs=CS_XY, provenance=UserCreated("cs4"))
    v5 = tm.add_vert(cs=CS_XY, provenance=UserCreated("cs5"))
    cs1_to_cs2 = TranslationEdge(translation=np.array([1.0, 2.0]), input=CS_XY, output=CS_XY)
    cs2_to_cs3 = TranslationEdge(translation=np.array([3.0, 4.0]), input=CS_XY, output=CS_XY)
    cs1_to_cs4 = TranslationEdge(translation=np.array([3.0, 4.0]), input=CS_XY, output=CS_XY)
    cs4_to_cs3 = TranslationEdge(translation=np.array([1.0, 2.0]), input=CS_XY, output=CS_XY)
    cs1_to_cs3 = TranslationEdge(translation=np.array([4.0, 6.0]), input=CS_XY, output=CS_XY)
    cs3_to_cs5_scale = ScaleEdge(scale=np.array([2, 2]), input=CS_XY, output=CS_XY)
    cs3_to_cs5_affine = AffineEdge(linear=np.identity(2), translation=np.array([0, 0]), input=CS_XY, output=CS_XY)

    tm.add_edge(v1, v2, cs1_to_cs2, name=None)
    tm.add_edge(v2, v3, cs2_to_cs3, name=None)
    tm.add_edge(v1, v4, cs1_to_cs4, name=None)
    tm.add_edge(v4, v3, cs4_to_cs3, name=None)
    tm.add_edge(v1, v3, cs1_to_cs3, name=None)
    scale_key = tm.add_edge(v3, v5, cs3_to_cs5_scale, name=None)
    tm.add_edge(v3, v5, cs3_to_cs5_affine, name=None)

    sequences = tm.get_all_transformation_sequences(v1, v5, expected_intermediate_edge_keys=[scale_key])
    assert_sequences_equivalent(
        sequences,
        [
            [cs1_to_cs2, cs2_to_cs3, cs3_to_cs5_scale],
            [cs1_to_cs4, cs4_to_cs3, cs3_to_cs5_scale],
            [cs1_to_cs3, cs3_to_cs5_scale],
        ],
    )


def test_get_all_transformation_sequences_multiple_paths_multiple_edges_no_edge_expected():
    """Test getting all transformation sequences with multiple paths and multiple edges, no edge expected."""
    tm = TransformationGraph()
    v1 = tm.add_vert(cs=CS_XY, provenance=UserCreated("cs1"))
    v2 = tm.add_vert(cs=CS_XY, provenance=UserCreated("cs2"))
    v3 = tm.add_vert(cs=CS_XY, provenance=UserCreated("cs3"))
    v4 = tm.add_vert(cs=CS_XY, provenance=UserCreated("cs4"))
    v5 = tm.add_vert(cs=CS_XY, provenance=UserCreated("cs5"))

    tm.add_edge(v1, v2, TranslationEdge(translation=np.array([1.0, 2.0]), input=CS_XY, output=CS_XY), name=None)
    tm.add_edge(v2, v3, TranslationEdge(translation=np.array([3.0, 4.0]), input=CS_XY, output=CS_XY), name=None)
    tm.add_edge(v1, v4, TranslationEdge(translation=np.array([3.0, 4.0]), input=CS_XY, output=CS_XY), name=None)
    tm.add_edge(v4, v3, TranslationEdge(translation=np.array([1.0, 2.0]), input=CS_XY, output=CS_XY), name=None)
    tm.add_edge(v1, v3, TranslationEdge(translation=np.array([4.0, 6.0]), input=CS_XY, output=CS_XY), name=None)
    tm.add_edge(v3, v5, ScaleEdge(scale=np.array([2, 2]), input=CS_XY, output=CS_XY), name=None)
    tm.add_edge(
        v3,
        v5,
        AffineEdge(linear=np.identity(2), translation=np.array([0, 0]), input=CS_XY, output=CS_XY),
        name=None,
    )

    expected_msg = "Transformation Path ambiguous from cs3 to cs5."
    with pytest.raises(TransformationPathAmbiguousNoEdgeExpectedError, match=expected_msg):
        tm.get_all_transformation_sequences(v1, v5)


def test_get_all_transformation_sequences_multiple_paths_multiple_edges_multiple_expected():
    """Test getting all transformation sequences with multiple paths and multiple edges, multiple edges expected."""
    tm = TransformationGraph()
    v1 = tm.add_vert(cs=CS_XY, provenance=UserCreated("cs1"))
    v2 = tm.add_vert(cs=CS_XY, provenance=UserCreated("cs2"))
    v3 = tm.add_vert(cs=CS_XY, provenance=UserCreated("cs3"))
    v4 = tm.add_vert(cs=CS_XY, provenance=UserCreated("cs4"))
    v5 = tm.add_vert(cs=CS_XY, provenance=UserCreated("cs5"))

    tm.add_edge(v1, v2, TranslationEdge(translation=np.array([1.0, 2.0]), input=CS_XY, output=CS_XY), name=None)
    tm.add_edge(v2, v3, TranslationEdge(translation=np.array([3.0, 4.0]), input=CS_XY, output=CS_XY), name=None)
    tm.add_edge(v1, v4, TranslationEdge(translation=np.array([3.0, 4.0]), input=CS_XY, output=CS_XY), name=None)
    tm.add_edge(v4, v3, TranslationEdge(translation=np.array([1.0, 2.0]), input=CS_XY, output=CS_XY), name=None)
    tm.add_edge(v1, v3, TranslationEdge(translation=np.array([4.0, 6.0]), input=CS_XY, output=CS_XY), name=None)
    scale_key = tm.add_edge(v3, v5, ScaleEdge(scale=np.array([2, 2]), input=CS_XY, output=CS_XY), name=None)
    affine_key = tm.add_edge(
        v3,
        v5,
        AffineEdge(linear=np.identity(2), translation=np.array([0, 0]), input=CS_XY, output=CS_XY),
        name=None,
    )

    expected_msg = "Transformation Path ambiguous from cs3 to cs5."
    with pytest.raises(TransformationPathAmbiguousMultipleEdgeExpectedError, match=expected_msg):
        tm.get_all_transformation_sequences(v1, v5, expected_intermediate_edge_keys=[scale_key, affine_key])


def test_get_all_transformation_sequences_no_path():
    """Test getting all transformation sequences."""
    tm = TransformationGraph()
    v1 = tm.add_vert(cs=CS_XY, provenance=UserCreated("cs1"))
    tm.add_vert(cs=CS_XY, provenance=UserCreated("cs2"))
    tm.add_vert(cs=CS_XY, provenance=UserCreated("cs3"))
    v4 = tm.add_vert(cs=CS_XY, provenance=UserCreated("cs4"))

    with pytest.raises(TransformationPathNotFoundError, match="No transformation path found from cs1 to cs4"):
        tm.get_all_shortest_transformation_sequences(v1, v4)
