from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from mip.core.circuit import Circuit
from mip.core.math import mse


@dataclass(frozen=True)
class ObjectiveResult:
    score: float
    divergence: float
    complexity: float
    information: float
    feasible: bool


@dataclass(frozen=True)
class MinimalCircuitObjective:
    lambda_information: float = 0.1
    epsilon: float = 1e-3
    complexity_edge_weight: float = 0.5

    def behavioral_divergence(self, reference: Sequence[float], candidate: Sequence[float]) -> float:
        return mse(reference, candidate)

    def score(self, circuit: Circuit, divergence: float, information: float = 0.0) -> ObjectiveResult:
        complexity = circuit.complexity(edge_weight=self.complexity_edge_weight)
        score = complexity + self.lambda_information * information
        feasible = divergence <= self.epsilon
        if not feasible:
            score += 1_000.0 * (divergence - self.epsilon)
        return ObjectiveResult(score, divergence, complexity, information, feasible)
