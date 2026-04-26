from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

from mip.core.circuit import Circuit
from mip.core.math import mse


@dataclass(frozen=True)
class ResidualStep:
    index: int
    circuit: Circuit
    residual_energy: float
    explained_increment: float


@dataclass(frozen=True)
class ResidualDecompositionResult:
    circuits: tuple[Circuit, ...]
    cumulative_prediction: tuple[float, ...]
    residual_signal: tuple[float, ...]
    convergence_curve: tuple[float, ...]
    steps: tuple[ResidualStep, ...]


class ResidualDecompositionEngine:
    def decompose(
        self,
        reference_behavior: Sequence[float],
        component_extractor: Callable[[Sequence[float]], Circuit],
        predictor: Callable[[Circuit], Sequence[float]],
        max_steps: int = 8,
        residual_tolerance: float = 1e-6,
    ) -> ResidualDecompositionResult:
        ref = tuple(float(v) for v in reference_behavior)
        cumulative = [0.0 for _ in ref]
        circuits: list[Circuit] = []
        steps: list[ResidualStep] = []
        curve = [mse(ref, cumulative)]
        for index in range(max_steps):
            residual = [r - c for r, c in zip(ref, cumulative)]
            if curve[-1] <= residual_tolerance:
                break
            circuit = component_extractor(tuple(residual))
            if circuit in circuits:
                break
            prediction = list(predictor(circuit))
            previous = curve[-1]
            cumulative = [c + p for c, p in zip(cumulative, prediction)]
            energy = mse(ref, cumulative)
            circuits.append(circuit)
            curve.append(energy)
            steps.append(ResidualStep(index, circuit, energy, max(0.0, previous - energy)))
        residual = tuple(r - c for r, c in zip(ref, cumulative))
        return ResidualDecompositionResult(tuple(circuits), tuple(cumulative), residual, tuple(curve), tuple(steps))
