from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mip.architectures import ArchitectureSpec, UniversalComputationGraph
from mip.benchmarks import SyntheticCircuitBenchmark
from mip.completeness import CompletenessMetric
from mip.compression import SymbolicApproximator
from mip.core.objective import MinimalCircuitObjective
from mip.formal import GuaranteeEstimator
from mip.hierarchy import CircuitHierarchy
from mip.memory import LongContextAnalyzer
from mip.meta_reliability import ReliabilityComponents, ReliabilityScorer
from mip.robustness import RobustnessVerifier
from mip.semantic import ConceptDetector, SemanticGrounder
from mip.solvers.differentiable import DifferentiableCircuitOptimizer
from mip.solvers.search import BeamSearch, GreedyPruner
from mip.trace_alignment import ReasoningAlignment
from mip.unknowns import UnknownDetectionEngine


class ProjectTest(unittest.TestCase):
    def setUp(self) -> None:
        self.benchmark = SyntheticCircuitBenchmark()
        self.reference = self.benchmark.reference_behavior()
        self.objective = MinimalCircuitObjective(epsilon=1e-4)

    def test_search_recovers_ground_truth(self) -> None:
        greedy = GreedyPruner(self.benchmark.circuit_evaluator, self.reference, self.objective).run(self.benchmark.full_circuit())
        beam = BeamSearch(self.benchmark.units, self.benchmark.circuit_evaluator, self.reference, self.objective).run(max_size=3)
        self.assertEqual(greedy.circuit.nodes, self.benchmark.ground_truth_circuit().nodes)
        self.assertEqual(beam.circuit.nodes, self.benchmark.ground_truth_circuit().nodes)

    def test_soft_masks_promote_causal_units(self) -> None:
        result = DifferentiableCircuitOptimizer(self.benchmark.units, self.benchmark.mask_evaluator, self.reference, self.objective, learning_rate=2.5, l1_weight=0.015).optimize(steps=80, threshold=0.55)
        self.assertIn(self.benchmark.feature_x0, result.circuit.nodes)
        self.assertIn(self.benchmark.feature_x1, result.circuit.nodes)
        self.assertIn(self.benchmark.output, result.circuit.nodes)

    def test_certification_and_completeness(self) -> None:
        circuit = self.benchmark.ground_truth_circuit()
        outputs = self.benchmark.circuit_evaluator(circuit)
        completeness = CompletenessMetric().compute(self.reference, outputs)
        self.assertEqual(completeness.explained_fraction, 1.0)
        guarantee = GuaranteeEstimator().pac_bound([0.0 for _ in self.reference], delta=0.05)
        self.assertLessEqual(guarantee.delta, 0.05)
        verifier = RobustnessVerifier(lambda item: [self.benchmark.reference_behavior([item])[0]], lambda c, item: [self.benchmark.circuit_evaluator(c, [item])[0]])
        self.assertTrue(verifier.verify_finite_domain(circuit, self.benchmark.inputs, tolerance=1e-9).robust)

    def test_supporting_layers_and_report(self) -> None:
        circuit = self.benchmark.ground_truth_circuit()
        self.assertIn("macro", CircuitHierarchy.from_circuit(circuit).layers())
        self.assertGreater(SymbolicApproximator().approximate(circuit).readability_score, 0)
        self.assertEqual(LongContextAnalyzer().analyze(circuit, {(0, 5): 0.8}).dependency_span, 5)
        graph = UniversalComputationGraph.from_spec(ArchitectureSpec.cnn(2))
        self.assertGreater(len(graph.units_by_architecture("cnn")), 0)
        detector = ConceptDetector().fit([[1, 0], [0.9, 0.1], [0, 1]], ["logic", "logic", "grammar"])
        self.assertEqual(SemanticGrounder().ground_features({"f": [1, 0]}, detector)[0].concept, "logic")
        self.assertEqual(ReasoningAlignment().align({0: [1, 0], 1: [0, 1]}, {"step": [1, 0]}).aligned_paths[0].token_index, 0)
        self.assertEqual(UnknownDetectionEngine().detect_residual_anomalies([0.0, 0.3], threshold=0.1)[0].name, "residual[1]")
        score = ReliabilityScorer().score(ReliabilityComponents(1.0, 1.0, 1.0, 0.9, 0.95))
        self.assertGreater(score, 0.95)
        self.assertIn("11. Unknown detection", self.benchmark.report(circuit, 0.0, 0.99).to_markdown())


if __name__ == "__main__":
    unittest.main()


import pytest


class TestTransformerBackend:

    @pytest.fixture(scope="class")
    def backend(self):
        transformer_lens = pytest.importorskip("transformer_lens")
        from mip.backend.model_backend import TransformerBackend
        return TransformerBackend.from_pretrained("gpt2")

    def test_run_returns_correct_logit_shape(self, backend):
        import torch
        out = backend.run("Hello world")
        assert out["logits"].shape[-1] == 50257

    def test_mask_reduces_component_contribution(self, backend):
        import torch
        from mip.core.types import UnitID
        full = backend.run("The cat sat on")
        all_units = backend.units
        head_unit = next(u for u in all_units if u.kind == "head" and u.layer == 0)
        masked = backend.run("The cat sat on", masks={head_unit: 0.0})
        assert not torch.allclose(full["logits"], masked["logits"], atol=1e-4)

    def test_logit_diff_sign_is_correct(self, backend):
        diff = backend.get_logit_diff("The Eiffel Tower is in", " Paris", " Berlin")
        assert diff > 0


class TestActivationPatching:

    def test_causal_trace_returns_results_for_all_components(self):
        pytest.importorskip("transformer_lens")
        from mip.backend.model_backend import TransformerBackend
        from mip.patching.activation_patch import ActivationPatcher
        from mip.tasks.task import Task
        backend = TransformerBackend.from_pretrained("gpt2")
        task = Task.from_ioi(n=3)
        patcher = ActivationPatcher(backend)
        results = patcher.patch_all_heads(task, batch_size=2)
        expected_n = backend.model.cfg.n_layers * backend.model.cfg.n_heads
        assert len(results.results) == expected_n

    def test_to_circuit_respects_threshold(self):
        from mip.patching.activation_patch import PatchingResults, PatchResult
        from mip.core.types import UnitID
        pr = PatchResult(
            unit=UnitID("head", 0, 0, architecture="transformer"),
            position=-1,
            logit_diff_clean=2.0,
            logit_diff_corrupted=0.5,
            logit_diff_patched=1.8,
            normalized_patch_score=0.87,
            layer=0,
            head=0,
        )
        results = PatchingResults([pr], "ioi", "gpt2", 3)
        circuit = results.to_circuit(threshold=0.5)
        assert len(circuit.nodes) == 1
        circuit_none = results.to_circuit(threshold=0.95)
        assert len(circuit_none.nodes) == 0


class TestMetrics:

    def test_kl_divergence_is_zero_for_identical_distributions(self):
        torch = pytest.importorskip("torch")
        from mip.metrics.llm_metrics import KLDivergenceMetric
        m = KLDivergenceMetric()
        logits = torch.randn(50257)
        assert abs(m.compute(logits, logits)) < 1e-5

    def test_faithfulness_recovery_is_one_for_identical_diffs(self):
        from mip.metrics.llm_metrics import LogitDiffFaithfulness
        f = LogitDiffFaithfulness()
        diffs = [1.5, 2.0, 1.8, 0.9, 2.3]
        result = f.compute(diffs, diffs)
        assert abs(result.mean_recovery - 1.0) < 1e-6

    def test_pac_bound_raises_for_small_n(self):
        from mip.formal.guarantees import GuaranteeEstimator
        g = GuaranteeEstimator()
        with pytest.raises(ValueError, match="50 examples"):
            g.pac_bound_llm([0.9] * 30, delta=0.05)


class TestPipeline:

    def test_pipeline_runs_on_gpt2(self):
        pytest.importorskip("transformer_lens")
        from mip.pipeline import InterpretabilityPipeline, PipelineConfig
        config = PipelineConfig(
            model_name="gpt2",
            task_name="ioi",
            n_examples=5,
            run_sae=False,
            run_logit_lens=True,
            run_dla=True,
            solver="greedy",
        )
        pipeline = InterpretabilityPipeline(config)
        result = pipeline.run()
        assert len(result.circuit.nodes) > 0
        assert 0.0 <= result.faithfulness.mean_recovery <= 1.0
        assert result.report is not None
