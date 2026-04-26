from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mip.benchmarks import SyntheticCircuitBenchmark
from mip.completeness import CompletenessMetric
from mip.core.objective import MinimalCircuitObjective
from mip.formal import GuaranteeEstimator
from mip.meta_reliability import ReliabilityComponents, ReliabilityScorer
from mip.robustness import RobustnessVerifier
from mip.solvers.differentiable import DifferentiableCircuitOptimizer
from mip.solvers.search import BeamSearch, GreedyPruner
from mip.unknowns import UnknownDetectionEngine


def main() -> None:
    benchmark = SyntheticCircuitBenchmark()
    objective = MinimalCircuitObjective(epsilon=1e-4)
    reference = benchmark.reference_behavior()

    soft = DifferentiableCircuitOptimizer(
        benchmark.units,
        benchmark.mask_evaluator,
        reference,
        objective,
        learning_rate=2.5,
        l1_weight=0.015,
    ).optimize(steps=80, threshold=0.55)
    pruned = GreedyPruner(benchmark.circuit_evaluator, reference, objective).run(benchmark.full_circuit())
    beam = BeamSearch(benchmark.units, benchmark.circuit_evaluator, reference, objective, beam_width=4).run(max_size=3)

    circuit_outputs = benchmark.circuit_evaluator(pruned.circuit)
    completeness = CompletenessMetric().compute(reference, circuit_outputs, coverage={"unit": 1.0})
    errors = [(a - b) ** 2 for a, b in zip(reference, circuit_outputs)]
    guarantee = GuaranteeEstimator().pac_bound(errors, delta=0.01, loss_range=(0.0, 1.0))
    verifier = RobustnessVerifier(
        reference=lambda item: [benchmark.reference_behavior([item])[0]],
        candidate=lambda circuit, item: [benchmark.circuit_evaluator(circuit, [item])[0]],
    )
    robustness = verifier.verify_finite_domain(pruned.circuit, benchmark.inputs, tolerance=1e-9)
    unknowns = UnknownDetectionEngine().detect_residual_anomalies(completeness.residual_signal, threshold=1e-9)
    reliability = ReliabilityScorer().score(
        ReliabilityComponents(1.0, completeness.explained_fraction, 1.0 if robustness.robust else 0.0, 0.99, guarantee.confidence)
    )

    print("Soft masks:")
    for unit, value in soft.masks.items():
        print(f"  {unit}: {value:.3f}")
    print("\nDifferentiable circuit:", sorted(str(unit) for unit in soft.circuit.nodes))
    print("Greedy pruned circuit:", sorted(str(unit) for unit in pruned.circuit.nodes))
    print("Beam circuit:", sorted(str(unit) for unit in beam.circuit.nodes))
    print(f"Completeness: {completeness.percent_explained:.1f}% explained")
    print(f"Formal guarantee: epsilon={guarantee.epsilon:.6f}, delta={guarantee.delta:.3f}")
    print(f"Robustness bound: {robustness.certified_bound:.6f}")
    print(f"Meta-reliability: {reliability:.3f}")
    print("Unknown regions:", [region.name for region in unknowns] or "none")
    print("\nStrict report:\n")
    print(benchmark.report(pruned.circuit, pruned.objective.divergence, confidence=0.99).to_markdown())


if __name__ == "__main__":
    main()
