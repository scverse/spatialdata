# pyright: strict

from __future__ import annotations

from dataclasses import dataclass
from pathlib import PurePosixPath
import uuid
from collections.abc import Sequence
from typing import Any, Callable, Final, Iterator, NamedTuple, Type, TypedDict, override, cast
import itertools

import networkx as nx
import ome_zarr_models.v06.coordinate_transforms as ozm06ct

from spatialdata.literals import TRANSFORM_KEY
from spatialdata.models.types import ElementKey
from spatialdata.transformations._graph.edges.ngff_aligned_edges import BaseTransformationEdge, IdentityEdge, SequenceEdge
from spatialdata.transformations._graph.exceptions import (
    CoordinateSystemHasTransformationsError,
    CoordinateSystemNotFoundError,
    InvalidPathError,
    TransformationNotFoundError,
    TransformationPathAmbiguousError,
    TransformationPathAmbiguousMultipleEdgeExpectedError,
    TransformationPathAmbiguousNoEdgeExpectedError,
    TransformationPathNotFoundError,
    TransformationPathNotSimple,
)
from spatialdata.transformations._graph.vert import CoordSystem


@dataclass(frozen=True)
class NgffCsPath:
    group_path: Final[PurePosixPath]
    name: Final[str]

    def __post_init__(self) -> None:
        assert not self.group_path.is_absolute()

    def __str__(self) -> str:
        return f"{self.__class__.__name__}(path={self.group_path}, name={self.name})"

    def lives_under(self, other: NgffCsPath) -> bool:
        if not self.group_path.is_relative_to(other.group_path):
            return False
        if self.group_path == other.group_path:
            return False
        return True

    def lives_over(self, other: NgffCsPath) -> bool:
        return other.lives_under(self)

    def lives_in_same_level_as(self, other: NgffCsPath) -> bool:
        return self.group_path == other.group_path


@dataclass
class UserCreated:
    name: str

@dataclass(frozen=True)
class AutoCreated:
    key: Final[ElementKey]

    @property
    def name(self) -> str:
        return self.key.name # FIXME?

type Provenance = NgffCsPath | UserCreated | AutoCreated


class CsVert:
    id: Final[uuid.UUID]
    coord_system: CoordSystem
    provenance: Provenance

    def __init__(self, cs: CoordSystem, provenance: Provenance) -> None:
        self.id = uuid.uuid4()
        self.coord_system = cs
        self.provenance = provenance
        super().__init__()

    def __hash__(self) -> int:
        return hash(self.id)

    def __eq__(self, value: CsVert, /) -> bool: # pyright: ignore [reportIncompatibleMethodOverride]
        if not isinstance(value, CsVert): # pyright: ignore [reportUnnecessaryIsInstance]
            return False
        return self.id == value.id

    def __str__(self) -> str:
        return f"CsVert(id={self.id}, coord_system={self.coord_system}, provenance={self.provenance})"

    def to_ngff_cs(self) -> ozm06ct.CoordinateSystem:
        return self.coord_system.to_model(name=self.name)

    @property
    def name(self) -> str:
        return self.provenance.name

    @property
    def namespace(self) -> PurePosixPath:
        match self.provenance:
            case(NgffCsPath()):
                return self.provenance.group_path
            case(UserCreated()):
                return PurePosixPath("")
            case(AutoCreated()):
                return PurePosixPath("") # FIXME: double check this

    def to_ngff_cs_id(self, relative_to: PurePosixPath) -> ozm06ct.CoordinateSystemIdentifier:
        ns = self.namespace.relative_to(relative_to)
        return ozm06ct.CoordinateSystemIdentifier(
            name=self.provenance.name,
            path=None if ns == PurePosixPath("") else str(ns),
        )

@dataclass(frozen=True)
class EdgeKey:
    id: uuid.UUID

    @classmethod
    def create(cls) -> EdgeKey:
        return EdgeKey(id=uuid.uuid4())

class EdgeAttrs(TypedDict): # NOTE: TypedDict because networkx uses dicts
    name: str | None
    transform: BaseTransformationEdge

class Edge(NamedTuple):
    origin: CsVert
    target: CsVert
    attrs: EdgeAttrs
    key: EdgeKey

    def __hash__(self) -> int:
        return hash((self.origin, self.target))

    def points_down_ngff_hierarchy(self) -> bool:
        if not isinstance(self.origin.provenance, NgffCsPath):
            return False
        if not isinstance(self.target.provenance, NgffCsPath):
            return False
        return self.origin.provenance.lives_over(self.target.provenance)

    def points_up_ngff_hierarchy(self) -> bool:
        if not isinstance(self.origin.provenance, NgffCsPath):
            return False
        if not isinstance(self.target.provenance, NgffCsPath):
            return False
        return self.target.provenance.lives_over(self.origin.provenance)

    def is_horizontal_in_ngff(self) -> bool:
        "Returns true is edge is from an NGFF hierachy and doesn't point up or down the tree"
        if not isinstance(self.origin.provenance, NgffCsPath):
            return False
        if not isinstance(self.target.provenance, NgffCsPath):
            return False
        return self.origin.provenance.lives_in_same_level_as(self.target.provenance)

    def to_model(self, relative_to: PurePosixPath) -> ozm06ct.AnyTransform:
        input = self.origin.to_ngff_cs_id(relative_to)
        output = self.target.to_ngff_cs_id(relative_to)
        return self.attrs["transform"].to_ngff_transform(
            name=self.attrs["name"],
            input=input,
            output=output,
        )

    def vert_that_isnt(self, vert: CsVert) -> CsVert:
        if self.origin == vert:
            return self.target
        if self.target == vert:
            return self.origin
        raise ValueError(f"Edge does not contain {vert}")

type VertFilter = Callable[[CsVert, TransformationGraph], bool]

class Verts:
    def __init__(self, verts: Iterator[CsVert], graph: TransformationGraph, filters: Sequence[VertFilter]) -> None:
        self.verts = verts
        self.graph = graph
        self.filters: Sequence[VertFilter] = filters
        super().__init__()

    def __iter__(self) -> Verts:
        return self

    def __next__(self) -> CsVert:
        for vert in self.verts:
            if all(f(vert, self.graph) for f in self.filters):
                return vert
        raise StopIteration()

    def filter(self, filter: Callable[[CsVert, TransformationGraph], bool]) -> Verts:
        return Verts(verts=self.verts, graph=self.graph, filters=[*self.filters, filter])

    def named(self, name: str) -> Verts:
        return self.filter(lambda v, _: v.name == name)

    def first(self) -> CsVert | None:
        for vert in self:
            return vert
        return None

    def created_by_user(self) -> Verts:
        def filter(vert: CsVert, graph: TransformationGraph) -> bool:
            return isinstance(vert.provenance, UserCreated)

        return self.filter(filter)

    def ngff_siblings(self, *, group_path: PurePosixPath) -> Verts:
        def filter(vert: CsVert, graph: TransformationGraph) -> bool:
            if not isinstance(vert.provenance, NgffCsPath):
                return False
            return vert.provenance.group_path == group_path

        return self.filter(filter)

    def connected_to(self, other: CsVert) -> Verts:
        def filter(vert: CsVert, graph: TransformationGraph) -> bool:
            for _ in graph.edges_between(vert, other):
                return True
            return False
        return self.filter(filter)

    def has_single_neighbor(self) -> Verts:
        def filter(v: CsVert, g: TransformationGraph) -> bool:
            return len(g.all_neighbors(v).collect(list)) == 1

        return self.filter(filter)

    def isolated(self) -> Verts:
        def filter(v: CsVert, g: TransformationGraph) -> bool:
            has_neighbors = g.all_neighbors(v).any()
            return not has_neighbors

        return self.filter(filter)

    def auto_created(self) -> Verts:
        def filter(v: CsVert, _: TransformationGraph) -> bool:
            return isinstance(v.provenance, AutoCreated)

        return self.filter(filter)

    def collect[T](self, f: Callable[[Iterator[CsVert]], T]) -> T:
        return f(self)

    def any(self) -> bool:
        for _ in self:
            return True
        return False

    def drop(self) -> None:
        for vert in self.collect(list):
            self.graph.remove_vert(vert)

type EdgeFilter = Callable[[Edge, TransformationGraph], bool]

class Edges:
    def __init__(
        self, edges: Iterator[Edge], graph: TransformationGraph, filters: Sequence[EdgeFilter]
    ) -> None:
        self.edges = edges
        self.graph = graph
        self.filters = filters
        super().__init__()

    def __iter__(self) -> Edges:
        return self

    def __next__(self) -> Edge:
        for e in self.edges:
            if all(f(e, self.graph) for f  in self.filters):
                return e
        raise StopIteration()

    def filter(self, filter: Callable[[Edge, TransformationGraph], bool]) -> Edges:
        return Edges(edges=self.edges, graph=self.graph, filters=[*self.filters, filter])

    def directed(self, *, fro: CsVert, to: CsVert) -> Edges:
        def filter(edge: Edge, _g: TransformationGraph) -> bool:
            return edge.origin == fro and edge.target == to
        return self.filter(filter)

    def transf_is(self, classes: tuple[Type[BaseTransformationEdge], ...]) -> Edges:
        def filter(edge: Edge, _g: TransformationGraph) -> bool:
            return isinstance(edge.attrs["transform"], classes)
        return self.filter(filter)

    def containing(self, cs: CsVert) -> Edges:
        def filter(edge: Edge, _g: TransformationGraph) -> bool:
            return edge.origin == cs or edge.target == cs
        return self.filter(filter)

    def between(self, cs1: CsVert, cs2: CsVert) -> Edges:
        def filter(edge: Edge, _g: TransformationGraph) -> bool:
            if (edge.origin, edge.target) == (cs1, cs2):
                return True
            if (edge.origin, edge.target) == (cs2, cs1):
                return True
            return False
        return self.filter(filter)

    def ngff_siblings(self) -> Edges:
        def filter(edge: Edge, _graph: TransformationGraph) -> bool:
            return edge.is_horizontal_in_ngff()
        return self.filter(filter=filter)

    def map[T](self, f: Callable[[Edge], T]) -> Iterator[T]:
        return map(f, self.edges)

    def collect[T](self, f: Callable[[Iterator[Edge]], T]) -> T:
        return f(self)

    def any(self) -> bool:
        for _ in self:
            return True
        return False

    def drop(self) -> None:
        for edge in self.collect(list):
            self.graph.remove_transformation(edge)

@dataclass(frozen=True)
class EdgePath:
    origin: CsVert
    target: CsVert
    edges: Sequence[Edge]

    def to_transform(self) -> BaseTransformationEdge:
        if len(self.edges) == 0:
            return IdentityEdge(input=self.origin.coord_system, output=self.target.coord_system, name=None)
        return SequenceEdge(
            transformations=[e.attrs["transform"] for e in self.edges]
        )

type PathFilter = Callable[[EdgePath, TransformationGraph], bool]

class EdgePaths:
    def __init__(
        self, paths: Iterator[EdgePath], graph: TransformationGraph, filters: Sequence[PathFilter]
    ) -> None:
        self.paths = paths
        self.graph = graph
        self.filters = filters
        super().__init__()

    def __iter__(self) -> EdgePaths:
        return self

    def __next__(self) -> EdgePath:
        for p in self.paths:
            if all(f(p, self.graph) for f  in self.filters):
                return p
        raise StopIteration()

    def filter(self, filter: Callable[[EdgePath, TransformationGraph], bool]) -> EdgePaths:
        return EdgePaths(paths=self.paths, graph=self.graph, filters=[*self.filters, filter])

    def map[T](self, f: Callable[[EdgePath], T]) -> Iterator[T]:
        return map(f, self.paths)

    def first(self) -> EdgePath | None:
        try:
            return next(self)
        except StopIteration:
            return None


class TransformationGraph:
    def __init__(self, inner: nx.MultiDiGraph[CsVert, dict[str, None], EdgeAttrs] | None = None) -> None:
        """
        Initialize a TransformationManager with empty graph and mappings.

        The TransformationManager maintains a graph of coordinate systems and transformations between them,
        as well as a mapping of element names to their respective coordinate systems.
        """
        # self._graph: nx.MultiDiGraph[CoordSystem, dict[str, Any], dict[str, BaseTransformationEdge]] = nx.MultiDiGraph()
        self._graph: nx.MultiDiGraph[CsVert, dict[str, None], EdgeAttrs] = (
            nx.MultiDiGraph() if inner is None else inner
        )
        # MultiDiGraph with CoordSystem objects as nodes and BaseTransformationEdge as edge attributes
        super().__init__()

    def clone(self) -> TransformationGraph:
        return TransformationGraph(
            nx.MultiDiGraph(self._graph) # FIXME: double check mutability
        )

    def verts(self) -> Verts:
        return Verts(filters=[], graph=self, verts=iter(self._graph.nodes))

    def all_neighbors(self, vert: CsVert) -> Verts:
        import itertools
        neighbors = itertools.chain(self._graph.successors(vert), self._graph.predecessors(vert))
        return Verts(verts=neighbors, filters=[], graph=self)

    def edges(self, fro: CsVert | None = None, to: CsVert | None = None) -> Edges:
        match (fro, to):
            case(None, None):
                def edges():
                    for src_node, tgt_node, edge_key, edge_attrs in self._graph.edges(keys=True, data=True):
                        assert isinstance(edge_key, EdgeKey)
                        yield Edge(origin=src_node, target=tgt_node, attrs=edge_attrs, key=edge_key)
                return Edges(edges=edges(), filters=[], graph=self)

            case(CsVert(), CsVert()):
                self.assert_coordinate_system_exists(fro)
                self.assert_coordinate_system_exists(to)
                def edges():
                    for edge_key, edge_attrs in (self._graph.get_edge_data(fro, to) or {}).items():
                        assert isinstance(edge_key, EdgeKey)
                        yield Edge(origin=fro, target=to, attrs=edge_attrs, key=edge_key)
                return Edges(edges=edges(), filters=[], graph=self)

            case(CsVert(), None):
                self.assert_coordinate_system_exists(fro)
                def edges():
                    for src_node, tgt_node, edge_key, edge_attrs in self._graph.edges(fro, keys=True, data=True):
                        assert isinstance(edge_key, EdgeKey)
                        yield Edge(origin=src_node, target=tgt_node, attrs=edge_attrs, key=edge_key)
                return Edges(edges=edges(), filters=[], graph=self)

            case(None, CsVert()):
                self.assert_coordinate_system_exists(to)
                def edges():
                    for src_node, tgt_node, edge_key, edge_attrs in self._graph.in_edges(to, keys=True, data=True):
                        assert isinstance(edge_key, EdgeKey)
                        yield Edge(origin=src_node, target=tgt_node, attrs=edge_attrs, key=edge_key)
                return Edges(edges=edges(), filters=[], graph=self)

    def edges_between(self, a: CsVert, b: CsVert) -> Edges:
        import itertools
        return Edges(
            edges=itertools.chain(self.edges(fro=a, to=b), self.edges(fro=b, to=a)),
            filters=[],
            graph=self,
        )

    def remove_vert(self, vert: CsVert):
        self.assert_coordinate_system_exists(vert)
        self._graph.remove_node(vert)

    def _shortest_paths(self, fro: CsVert, to: CsVert) -> Iterator[EdgePath]:
        g = cast("nx.MultiDiGraph[CsVert, Any, Any]", self._graph) #FIXME: can we not cast?
        if not nx.has_path(g, fro, to):
            return
        for verts_along_path in nx.all_shortest_paths(g, fro, to):
            # verts_along_path looks like this [V1, V2, V3]
            edge_bundles_between_verts = [ # e.g. [(V1_to_V2, some_other_V1_to_V2), (V2_to_v3)]
                self.edges(fro=src, to=tgt).collect(tuple)
                for src, tgt in itertools.pairwise(verts_along_path)
            ]
            for raw_edge_path in itertools.product(*edge_bundles_between_verts):
                yield EdgePath(fro, to, raw_edge_path)

    def shortest_paths(self, fro: CsVert, to: CsVert) -> EdgePaths:
        return EdgePaths(self._shortest_paths(fro, to), graph=self, filters=[])

    def assert_coordinate_system_exists(self, cs: CsVert) -> None:
        """
        Assert that coordinate system exists in the graph.

        Parameters
        ----------
        cs
            The coordinate system to check.

        Raises
        ------
        CoordinateSystemNotFoundError
            If the coordinate system does not exist.
        """
        if cs not in self._graph:
            raise CoordinateSystemNotFoundError(cs.name)

    def assert_an_edge_exists_between_coordinate_systems(
        self, source: CsVert, target: CsVert, edge_key: EdgeKey | None
    ) -> None:
        """
        Assert that an edge exists between coordinate systems.

        Parameters
        ----------
        source
            The input coordinate system.
        target
            The output coordinate system.

        Raises
        ------
        CoordinateSystemNotFoundError
            If either coordinate system does not exist.
        TransformationNotFoundError
            If the edge does not exist.
        """
        self.assert_coordinate_system_exists(source)
        self.assert_coordinate_system_exists(target)
        if not self._graph.has_edge(source, target, key=edge_key):
            raise TransformationNotFoundError(source.name, target.name)

    def assert_coordinate_system_has_no_transformations(self, cs: CsVert) -> None:
        """
        Assert that coordinate system has no associated transformations.

        Parameters
        ----------
        cs
            The coordinate system to check.

        Raises
        ------
        CoordinateSystemNotFoundError
            If either coordinate system does not exist.
        CoordinateSystemHasTransformationsError
            If the coordinate system has associated transformations.

        """
        self.assert_coordinate_system_exists(cs)
        has_successors = next(self._graph.successors(cs), None) is not None
        has_predecessors = next(self._graph.predecessors(cs), None) is not None

        if has_successors or has_predecessors:
            raise CoordinateSystemHasTransformationsError(cs.name)

    def add_vert(self, *, cs: CoordSystem, provenance: Provenance) -> CsVert:
        """
        Add a coordinate system to the transformation manager.

        Parameters
        ----------
        cs
            The coordinate system to add.

        Raises
        ------
        CoordinateSystemAlreadyExistsError
            If the coordinate system already exists.
        """
        if isinstance(provenance, UserCreated):
            conflict = (self.verts()
                .created_by_user()
                .filter(lambda v, _: v.name == provenance.name)
                .first()
            )
            if conflict:
                # FIXME: custom exception
                raise ValueError(f"There is another node with the same name: {conflict}")

        node = CsVert(cs, provenance)
        self._graph.add_node(node)
        return node

    def add_edge(
        self,
        source: CsVert,
        target: CsVert,
        transformation: BaseTransformationEdge,
        name: str | None,
    ) -> EdgeKey:
        """
        Add an edge representing a transformation between coordinate systems.

        Parameters
        ----------
        transformation_edge
            The transformation edge to add.

        Returns
        -------
        edge_key
            str, the encoded edge identifier.

        Raises
        ------
        CoordinateSystemNotFoundError
            If either coordinate system does not exist.
        """
        self.assert_coordinate_system_exists(source)
        self.assert_coordinate_system_exists(target)

        assert source.coord_system == transformation.input
        assert target.coord_system == transformation.output

        edge_key = EdgeKey.create()
        edge_attributes = EdgeAttrs(name=name, transform=transformation)
        self._graph.add_edge(source, target, key=edge_key, **edge_attributes)

        return edge_key

    def remove_transformation(self, edge: Edge) -> None:
        """
        Remove a specific transformation between coordinate systems.

        Parameters
        ----------
        edge_key
            unique id of the edge
        transformation_edge
            The transformation edge to remove.

        Raises
        ------
        CoordinateSystemNotFoundError
            If either coordinate system does not exist.
        TransformationNotFoundError
            If the transformation does not exist.
        """
        self.assert_an_edge_exists_between_coordinate_systems(edge.origin, edge.target, edge_key=edge.key)
        # also checks if source_cs and target_cs exist
        self._graph.remove_edge(edge.origin, edge.target, key=edge.key)

    def remove_all_transformations_between_coordinate_systems(
        self,
        a: CsVert,
        b: CsVert,
    ) -> None:
        """
        Remove all transformation between coordinate systems.

        Parameters
        ----------
        source_cs
            The input coordinate system.
        target_cs
            The output coordinate system.

        Raises
        ------
        CoordinateSystemNotFoundError
            If either coordinate system does not exist.
        TransformationNotFoundError
            If no transformation exists between the coordinate systems.
        """
        self.assert_coordinate_system_exists(a)
        self.assert_coordinate_system_exists(b)
        for edge in self.edges_between(a, b).collect(list):
            self._graph.remove_edge(edge.origin, edge.target, key=edge.key)

    def _get_transformation_sequences_from_simple_paths_after_disambiguation(
        self,
        paths: list[list[CsVert]],
        expected_intermediate_edge_keys: Sequence[EdgeKey] | None,
    ) -> list[SequenceEdge]:
        """
        Traverses paths to form sequence of Transformations.

        In case of ambiguity looks into `expected_intermediate_transformations` to disambiguate.

        Parameters
        ----------
        paths
            Sequence of list of nodes.
        expected_intermediate_edge_keys
            List of edges, for use when multiple edges are found between two coordinate systems in a path.

        Returns
        -------
        List of transformation edges, each an instance of the transformation class Sequence.

        Raises
        ------
        TransformationPathNotSimple
            If any path in `paths` is not simple, i.e., has recurring coordinate systems.
        """
        for path in paths:
            if len(set(path)) != len(path):
                raise TransformationPathNotSimple([x.name for x in path])

        expected_intermediate_transformation_edge_keys = set(expected_intermediate_edge_keys or ())

        all_sequences: list[SequenceEdge] = []
        deduplicated_paths = list({repr(x): x for x in paths}.values())
        for path in deduplicated_paths:
            if len(path) <= 1:
                raise InvalidPathError([x.name for x in path])

            transformation_list: list[BaseTransformationEdge] = []
            for i in range(len(path) - 1):
                source_cs_here, target_cs_here = path[i], path[i + 1]
                edge_data  = self._graph.get_edge_data(source_cs_here, target_cs_here)
                if len(edge_data) > 1:
                    # when there are multiple edges between a pair of coordinate systems in the path
                    # find the expected edge based on key
                    expected_intermediate_transformation_key_here = (
                        expected_intermediate_transformation_edge_keys & set(edge_data.keys())
                    )
                    if len(expected_intermediate_transformation_key_here) == 0:
                        # transformation was not specified in `expected_intermediate_transformations` for disambiguation
                        raise TransformationPathAmbiguousNoEdgeExpectedError(source_cs_here.name, target_cs_here.name)
                    if len(expected_intermediate_transformation_key_here) > 1:
                        # multiple transformations were specified in `expected_intermediate_transformations`
                        # for disambiguation
                        raise TransformationPathAmbiguousMultipleEdgeExpectedError(
                            source_cs_here.name, target_cs_here.name, len(expected_intermediate_transformation_key_here)
                        )
                    edge_key_to_use = list(expected_intermediate_transformation_key_here)[0]
                    transformation_list.append(edge_data[edge_key_to_use][TRANSFORM_KEY])
                else:
                    # Only one edge, no ambiguity
                    edge_key = next(iter(edge_data.keys()))
                    transformation_list.append(edge_data[edge_key][TRANSFORM_KEY])
            all_sequences.append(SequenceEdge(transformations=transformation_list))
        return all_sequences

    def get_all_shortest_transformation_sequences(
        self,
        source: CsVert,
        target: CsVert,
        expected_intermediate_edge_keys: Sequence[EdgeKey] = (),
    ) -> list[SequenceEdge]:
        """
        Get all shortest sequences of transformations between two coordinate systems.

        Parameters
        ----------
        source_cs
            The source coordinate system.
        target_cs
            The target coordinate system.
        expected_intermediate_edge_keys
            List of keys of intermediate edges.
            Used to choose an edge when multiple edges are found between the same coordinate systems.

        Returns
        -------
        list[Sequence]
            All shortest sequences of transformations from source_cs to target_cs.
            When multiple transformations are defined between the same coordinate systems, only those containing
            a transformation among intermediate transformations are included.

        Raises
        ------
        CoordinateSystemNotFoundError
            If either coordinate system does not exist.
        TransformationPathNotFoundError
            If no path exists between the source and target coordinate systems.
        TransformationPathAmbiguousError
            When multiple transformations are defined between the same coordinate systems and transformations
            are not specified in `expeceted_intermediate_transformations` for disambiguation.
        """
        try:
            g = cast("nx.MultiDiGraph[CsVert, dict[str, Any], dict[str, Any]]", self._graph) #FIXME: can we not cast?
            paths = list(nx.all_shortest_paths(g, source=source, target=target))
        except nx.NetworkXNoPath as nxe:
            raise TransformationPathNotFoundError(source.name, target.name) from nxe

        try:
            return self._get_transformation_sequences_from_simple_paths_after_disambiguation(
                paths, expected_intermediate_edge_keys
            )
        except TransformationPathAmbiguousError as tpae:
            raise TransformationPathAmbiguousError(source.name, target.name) from tpae

    def get_all_transformation_sequences(
        self,
        source_cs: CsVert,
        target_cs: CsVert,
        expected_intermediate_edge_keys: Sequence[EdgeKey] = (),
    ) -> list[SequenceEdge]:
        """
        Get all existing sequences of transformations between two coordinate systems.

        Parameters
        ----------
        source_cs
            The source coordinate system.
        target_cs
            The target coordinate system.
        expected_intermediate_edge_keys
            List of keys of intermediate edges expected.
            Used to choose an edge when multiple edges are found between the same coordinate systems.

        Returns
        -------
        list[Sequence]
            All existing sequences of transformations from source_cs to target_cs.
            When multiple transformations are defined between the same coordinate systems, only those containing
            a transformation among intermediate transformations are included.

        Raises
        ------
        CoordinateSystemNotFoundError
            If either coordinate system does not exist.
        TransformationPathNotFoundError
            If no path exists between the source and target coordinate systems.
        TransformationPathAmbiguousError
            When multiple transformations are defined between the same coordinate systems and transformations
            are not specified in `expected_intermediate_transformations` for disambiguation.
        """
        try:
            from typing import cast
            g = cast("nx.MultiDiGraph[CsVert, dict[str, Any], dict[str, Any]]", self._graph) #FIXME: can we not cast?
            paths = list(nx.all_simple_paths(g, source=source_cs, target=target_cs))
        except nx.NetworkXNoPath as nxe:
            raise TransformationPathNotFoundError(source_cs.name, target_cs.name) from nxe

        try:
            return self._get_transformation_sequences_from_simple_paths_after_disambiguation(
                paths, expected_intermediate_edge_keys
            )
        except TransformationPathAmbiguousError as tpae:
            raise tpae from TransformationPathAmbiguousError(source_cs.name, target_cs.name)

    @override
    def __repr__(self) -> str:
        """Return a string representation of the TransformationManager."""
        return (
            f"TransformationManager("
            f"  coordinate_systems={list(self._graph.nodes())}, "
            f"  coordinate_transforms={[x[TRANSFORM_KEY] for *_, x in self._graph.edges(data=True)]}, "
            f")"
        )
