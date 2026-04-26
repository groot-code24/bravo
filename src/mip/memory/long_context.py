from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

from mip.core.circuit import Circuit


@dataclass(frozen=True)
class ContextInfluence:
    source_token: int
    target_token: int
    influence: float


@dataclass(frozen=True)
class MemoryCircuit:
    circuit: Circuit
    dependency_span: int
    context_influence_map: tuple[ContextInfluence, ...]


class LongContextAnalyzer:
    def analyze(self, circuit: Circuit, attention_or_influence: Mapping[tuple[int, int], float], threshold: float = 0.1) -> MemoryCircuit:
        influences = tuple(ContextInfluence(s, t, v) for (s, t), v in sorted(attention_or_influence.items()) if abs(v) >= threshold)
        span = max((abs(i.target_token - i.source_token) for i in influences), default=0)
        return MemoryCircuit(circuit, span, influences)
