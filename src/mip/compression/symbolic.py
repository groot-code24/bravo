from __future__ import annotations

from dataclasses import dataclass

from mip.core.circuit import Circuit


@dataclass(frozen=True)
class SimplifiedProgram:
    symbolic_rules: tuple[str, ...]
    readability_score: float


class SymbolicApproximator:
    def approximate(self, circuit: Circuit) -> SimplifiedProgram:
        rules = tuple(f"{edge.target} depends on {edge.source} via {edge.relation}" for edge in sorted(circuit.edges))
        if not rules:
            rules = tuple(f"retain {unit}" for unit in sorted(circuit.nodes))
        readability = 1.0 / (1.0 + 0.08 * max(0, len(circuit.nodes) + len(circuit.edges) - 3))
        return SimplifiedProgram(rules, readability)
