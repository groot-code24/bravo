from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Mapping, Sequence

from mip.core.circuit import Circuit
from mip.core.math import clamp, sigmoid
from mip.core.objective import MinimalCircuitObjective
from mip.core.types import UnitID

MaskEvaluator = Callable[[Mapping[UnitID, float]], Sequence[float]]


@dataclass(frozen=True)
class SoftCircuitResult:
    masks: dict[UnitID, float]
    circuit: Circuit
    loss_history: list[float]
    divergence: float
    information: float


class DifferentiableCircuitOptimizer:

    def __init__(
        self,
        units: Sequence[UnitID],
        evaluator: MaskEvaluator,
        reference_behavior: Sequence[float],
        objective: MinimalCircuitObjective | None = None,
        learning_rate: float = 2.0,
        l1_weight: float = 0.03,
        entropy_weight: float = 0.01,
        finite_difference_eps: float = 1e-3,
    ) -> None:
        self.units = tuple(units)
        self.evaluator = evaluator
        self.reference_behavior = reference_behavior
        self.objective = objective or MinimalCircuitObjective()
        self.learning_rate = learning_rate
        self.l1_weight = l1_weight
        self.entropy_weight = entropy_weight
        self.finite_difference_eps = finite_difference_eps
        self._evaluator_is_ablation = False

    @classmethod
    def for_llm(
        cls,
        backend: object,
        task: object,
        ablation_mode: str = "mean",
        **solver_kwargs: object,
    ) -> "DifferentiableCircuitOptimizer":
        from mip.backend.ablation_evaluator import AblationEvaluator
        from mip.core.circuit import Circuit

        evaluator = AblationEvaluator(backend, task, ablation_mode)
        evaluator._ensure_mean_cache()

        all_units = backend.units

        def mask_evaluator(masks: Mapping[UnitID, float]) -> Sequence[float]:
            circuit_nodes = frozenset(u for u, v in masks.items() if v >= 0.5)
            circuit = Circuit(nodes=circuit_nodes)
            return evaluator(circuit)

        instance = cls(
            units=all_units,
            evaluator=mask_evaluator,
            reference_behavior=[1.0],
            **solver_kwargs,
        )
        instance._evaluator_is_ablation = True
        instance._ablation_evaluator = evaluator
        return instance

    def optimize(self, steps: int = 100, threshold: float = 0.5, initial_logit: float = 0.0) -> SoftCircuitResult:
        logits = {unit: initial_logit for unit in self.units}
        history: list[float] = []
        for _ in range(steps):
            history.append(self._loss(logits))
            gradients = self._finite_difference_gradient(logits)
            for unit, grad in gradients.items():
                logits[unit] = clamp(logits[unit] - self.learning_rate * grad, -12.0, 12.0)
        masks = {unit: sigmoid(value) for unit, value in logits.items()}
        outputs = self.evaluator(masks)
        divergence = self.objective.behavioral_divergence(self.reference_behavior, outputs)
        information = sum(-math.log2(max(1.0 - value, 1e-9)) for value in masks.values())
        circuit = Circuit.from_nodes(unit for unit, value in masks.items() if value >= threshold).with_metadata({"threshold": threshold})
        return SoftCircuitResult(dict(sorted(masks.items())), circuit, history, divergence, information)

    def _finite_difference_gradient(self, logits: Mapping[UnitID, float]) -> dict[UnitID, float]:
        gradients = {}
        for unit in self.units:
            plus, minus = dict(logits), dict(logits)
            plus[unit] += self.finite_difference_eps
            minus[unit] -= self.finite_difference_eps
            gradients[unit] = (self._loss(plus) - self._loss(minus)) / (2 * self.finite_difference_eps)
        return gradients

    def _loss(self, logits: Mapping[UnitID, float]) -> float:
        masks = {unit: sigmoid(value) for unit, value in logits.items()}
        divergence = self.objective.behavioral_divergence(self.reference_behavior, self.evaluator(masks))
        sparsity = self.l1_weight * sum(masks.values())
        discreteness = self.entropy_weight * sum(self._binary_entropy(v) for v in masks.values())
        return divergence + sparsity + discreteness

    def _binary_entropy(self, p: float) -> float:
        p = clamp(p, 1e-9, 1.0 - 1e-9)
        return -(p * math.log(p) + (1 - p) * math.log(1 - p))
