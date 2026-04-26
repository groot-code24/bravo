from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Iterable, Mapping

from mip.core.types import CircuitEdge, UnitID


@dataclass(frozen=True)
class Circuit:
    nodes: frozenset[UnitID] = field(default_factory=frozenset)
    edges: frozenset[CircuitEdge] = field(default_factory=frozenset)
    metadata: tuple[tuple[str, str], ...] = field(default_factory=tuple)

    @classmethod
    def empty(cls) -> "Circuit":
        return cls()

    @classmethod
    def from_nodes(cls, nodes: Iterable[UnitID]) -> "Circuit":
        return cls(nodes=frozenset(nodes))

    def with_node(self, node: UnitID) -> "Circuit":
        return Circuit(self.nodes | {node}, self.edges, self.metadata)

    def without_node(self, node: UnitID) -> "Circuit":
        return Circuit(
            frozenset(n for n in self.nodes if n != node),
            frozenset(e for e in self.edges if e.source != node and e.target != node),
            self.metadata,
        )

    def with_edge(self, edge: CircuitEdge) -> "Circuit":
        return Circuit(self.nodes | {edge.source, edge.target}, self.edges | {edge}, self.metadata)

    def with_metadata(self, values: Mapping[str, object]) -> "Circuit":
        return Circuit(self.nodes, self.edges, tuple(sorted((str(k), repr(v)) for k, v in values.items())))

    def complexity(self, edge_weight: float = 0.5) -> float:
        return float(len(self.nodes)) + edge_weight * float(len(self.edges))

    def canonical_key(self) -> tuple[tuple[str, ...], tuple[tuple[str, str, str], ...]]:
        nodes = tuple(sorted(str(node) for node in self.nodes))
        edges = tuple(sorted((str(edge.source), str(edge.target), edge.relation) for edge in self.edges))
        return nodes, edges

    def project(self, predicate: Callable[[UnitID], bool]) -> "Circuit":
        kept = frozenset(node for node in self.nodes if predicate(node))
        return Circuit(kept, frozenset(edge for edge in self.edges if edge.source in kept and edge.target in kept), self.metadata)

    def to_dict(self) -> dict[str, object]:
        return {"nodes": [str(n) for n in sorted(self.nodes)], "edges": [e.as_tuple() for e in sorted(self.edges)], "metadata": dict(self.metadata)}
