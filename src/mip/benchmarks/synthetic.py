from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping, Sequence

from mip.core.circuit import Circuit
from mip.core.types import CircuitEdge, UnitID
from mip.query.report import QueryReport


@dataclass
class SyntheticCircuitBenchmark:

    inputs: Sequence[tuple[float, float]] = field(default_factory=lambda: [(-2.0, -1.0), (-1.0, 0.5), (0.0, 0.0), (0.5, 1.5), (1.0, -1.0), (2.0, 2.0)])

    @property
    def feature_x0(self) -> UnitID:
        return UnitID("feature", 0, 0)

    @property
    def feature_x1(self) -> UnitID:
        return UnitID("feature", 0, 1)

    @property
    def output(self) -> UnitID:
        return UnitID("logit", 1, 0)

    @property
    def distractor_a(self) -> UnitID:
        return UnitID("distractor", 0, 0)

    @property
    def distractor_b(self) -> UnitID:
        return UnitID("distractor", 1, 0)

    @property
    def units(self) -> tuple[UnitID, ...]:
        return (self.feature_x0, self.feature_x1, self.output, self.distractor_a, self.distractor_b)

    def reference_behavior(self, inputs: Sequence[tuple[float, float]] | None = None) -> list[float]:
        return [x0 + 2.0 * x1 for x0, x1 in (inputs or self.inputs)]

    def mask_evaluator(self, masks: Mapping[UnitID, float], inputs: Sequence[tuple[float, float]] | None = None) -> list[float]:
        out = []
        for x0, x1 in (inputs or self.inputs):
            pre_logit = masks.get(self.feature_x0, 0.0) * x0 + masks.get(self.feature_x1, 0.0) * (2.0 * x1)
            out.append(masks.get(self.output, 0.0) * pre_logit)
        return out

    def circuit_evaluator(self, circuit: Circuit, inputs: Sequence[tuple[float, float]] | None = None) -> list[float]:
        return self.mask_evaluator({unit: 1.0 for unit in circuit.nodes}, inputs)

    def full_circuit(self) -> Circuit:
        circuit = Circuit.from_nodes(self.units)
        return circuit.with_edge(CircuitEdge(self.feature_x0, self.output)).with_edge(CircuitEdge(self.feature_x1, self.output))

    def ground_truth_circuit(self) -> Circuit:
        return Circuit.from_nodes([self.feature_x0, self.feature_x1, self.output]).with_edge(CircuitEdge(self.feature_x0, self.output)).with_edge(CircuitEdge(self.feature_x1, self.output))

    def report(self, circuit: Circuit, divergence: float, confidence: float) -> QueryReport:
        truth = {self.feature_x0, self.feature_x1, self.output}
        missing = sorted(str(unit) for unit in truth - set(circuit.nodes))
        extra = sorted(str(unit) for unit in set(circuit.nodes) - truth)
        return QueryReport(
            hypothesis="The model implements y = x0 + 2*x1 using two feature units and one output unit.",
            evidence=[f"Recovered nodes: {', '.join(sorted(str(unit) for unit in circuit.nodes))}", f"Behavioral divergence: {divergence:.6f}"],
            causal_validation=["Ablating either causal feature changes behavior.", "Distractor units have zero path-specific effect."],
            information_analysis=["The circuit is minimal under the benchmark basis.", "Distractors carry no target information."],
            confidence=confidence,
            limitations=["Synthetic benchmark validates mechanics, not a real transformer claim.", f"Missing nodes: {missing or 'none'}; extra nodes: {extra or 'none'}"],
            completeness_score=1.0 if not missing and not extra else max(0.0, 1.0 - divergence),
            robustness_worst_case_bound=divergence,
            formal_epsilon=divergence,
            formal_delta=0.01,
            residual_analysis=["Synthetic residual is zero for the recovered circuit."],
            unknown_detection=["No unexplained computation is present in the synthetic construction."],
            meta_reliability_score=confidence,
        )
