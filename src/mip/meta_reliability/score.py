from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ReliabilityComponents:
    causal_validity: float
    completeness: float
    robustness: float
    uncertainty: float
    formal_guarantee: float


class ReliabilityScorer:
    def score(self, components: ReliabilityComponents) -> float:
        vals = [components.causal_validity, components.completeness, components.robustness, components.uncertainty, components.formal_guarantee]
        return sum(max(0.0, min(1.0, v)) for v in vals) / len(vals)
