from __future__ import annotations

from dataclasses import dataclass, field

from mip.core.circuit import Circuit


@dataclass(frozen=True)
class HierarchicalCircuitNode:
    name: str
    level: str
    circuit: Circuit
    children: tuple[str, ...] = tuple()


@dataclass
class CircuitHierarchy:
    nodes: dict[str, HierarchicalCircuitNode] = field(default_factory=dict)

    @classmethod
    def from_circuit(cls, circuit: Circuit, macro_name: str = "algorithm") -> "CircuitHierarchy":
        hierarchy = cls()
        meso: dict[tuple[str, int], list] = {}
        for unit in sorted(circuit.nodes):
            name = f"micro:{unit}"
            hierarchy.nodes[name] = HierarchicalCircuitNode(name, "micro", Circuit.from_nodes([unit]))
            meso.setdefault((unit.kind, unit.layer), []).append(unit)
        meso_names = []
        for (kind, layer), units in sorted(meso.items()):
            name = f"meso:{kind}:L{layer}"
            meso_names.append(name)
            hierarchy.nodes[name] = HierarchicalCircuitNode(name, "meso", circuit.project(lambda u, keep=set(units): u in keep), tuple(f"micro:{u}" for u in sorted(units)))
        hierarchy.nodes[macro_name] = HierarchicalCircuitNode(macro_name, "macro", circuit, tuple(meso_names))
        return hierarchy

    def layers(self) -> dict[str, tuple[HierarchicalCircuitNode, ...]]:
        return {level: tuple(node for node in self.nodes.values() if node.level == level) for level in ("micro", "meso", "macro")}
