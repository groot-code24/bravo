from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

from mip.core.circuit import Circuit
from mip.query.report import QueryReport

if TYPE_CHECKING:
    from mip.backend.model_backend import TransformerBackend
    from mip.completeness.metrics import CompletenessResult
    from mip.features.direct_logit_attribution import DLAResult
    from mip.features.logit_lens import LogitLensAnalysis
    from mip.features.sparse_autoencoder import SAEAnalysisResult
    from mip.formal.guarantees import FormalGuarantee
    from mip.metrics.llm_metrics import FaithfulnessResult
    from mip.patching.activation_patch import PatchingResults
    from mip.robustness.certificates import RobustnessCertificate
    from mip.tasks.task import Task


@dataclass
class PipelineConfig:

    model_name: str
    task_name: str
    n_examples: int = 100
    ablation_mode: str = "mean"
    load_in_4bit: bool = False
    run_sae: bool = False
    run_logit_lens: bool = True
    run_dla: bool = True
    run_patching: bool = True
    solver: str = "beam"
    faithfulness_threshold: float = 0.90
    patching_threshold: float = 0.10
    output_dir: str = "mip_results"
    device: str = "auto"


@dataclass
class PipelineResult:

    model_name: str
    task: "Task"
    circuit: Circuit
    faithfulness: "FaithfulnessResult"
    patching_results: "PatchingResults"
    logit_lens: "LogitLensAnalysis | None"
    dla_result: "DLAResult | None"
    sae_features: list["SAEAnalysisResult"]
    completeness: "CompletenessResult"
    guarantee: "FormalGuarantee"
    robustness: "RobustnessCertificate"
    report: QueryReport
    runtime_seconds: float

    def save(self, output_dir: str) -> None:
        import json

        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)

        def _safe_json(obj: object) -> str:
            def _convert(o: object) -> object:
                if hasattr(o, "__float__"):
                    return float(o)
                if hasattr(o, "__int__"):
                    return int(o)
                if isinstance(o, dict):
                    return {str(k): _convert(v) for k, v in o.items()}
                if isinstance(o, (list, tuple)):
                    return [_convert(i) for i in o]
                return o
            return json.dumps(_convert(obj), indent=2, default=str)

        (out / "circuit.json").write_text(_safe_json(self.circuit.to_dict()))
        (out / "faithfulness.json").write_text(_safe_json(self.faithfulness.to_dict()))
        (out / "patching_heatmap.json").write_text(
            _safe_json(self.patching_results.to_heatmap_data())
        )

        if self.logit_lens is not None:
            (out / "logit_lens.json").write_text(
                _safe_json(self.logit_lens.to_chart_data())
            )

        if self.dla_result is not None:
            (out / "dla.json").write_text(
                _safe_json(self.dla_result.to_bar_chart_data())
            )

        (out / "report.md").write_text(self.report.to_markdown())

        config_data = {
            "model_name": self.model_name,
            "task_name": self.task.name,
            "n_examples": len(self.task.examples),
            "runtime_seconds": self.runtime_seconds,
        }
        (out / "config.json").write_text(_safe_json(config_data))
        print(f"Results saved to {output_dir}/")


class InterpretabilityPipeline:

    def __init__(self, config: PipelineConfig) -> None:
        self.config = config

    def run(self) -> PipelineResult:
        start_time = time.time()
        cfg = self.config

        print(f"[Step 1/14] Loading model {cfg.model_name}...")
        from mip.backend.model_backend import TransformerBackend

        backend = TransformerBackend.from_pretrained(
            cfg.model_name,
            load_in_4bit=cfg.load_in_4bit,
            device=cfg.device,
        )

        print(f"[Step 2/14] Loading task '{cfg.task_name}'...")
        from mip.tasks.dataset_loader import load_task

        task = load_task(cfg.task_name, cfg.model_name, n=cfg.n_examples)

        patching_results = None
        circuit = Circuit.empty()

        if cfg.run_patching:
            print("[Step 3/14] Running activation patching (causal trace)...")
            from mip.patching.activation_patch import ActivationPatcher

            patcher = ActivationPatcher(backend)
            patching_results = patcher.causal_trace(task, include_mlp=True)
        else:
            from mip.patching.activation_patch import PatchingResults
            patching_results = PatchingResults(
                results=[], task_name=task.name, model_name=cfg.model_name, n_examples=0
            )

        print("[Step 4/14] Building initial circuit from patching results...")
        if patching_results.results:
            circuit = patching_results.to_circuit(threshold=cfg.patching_threshold)
            print(f"  Initial circuit: {len(circuit.nodes)} components")
        else:
            circuit = Circuit.from_nodes(
                u for u in backend.units if u.kind in ("head", "mlp")
            )

        print(f"[Step 5/14] Refining circuit with '{cfg.solver}' solver...")
        from mip.backend.ablation_evaluator import AblationEvaluator

        evaluator = AblationEvaluator(backend, task, cfg.ablation_mode)

        if cfg.solver == "beam":
            from mip.solvers.search import BeamSearch

            solver = BeamSearch.for_llm(backend, task, ablation_mode=cfg.ablation_mode)
            refined = solver.run(max_size=min(len(circuit.nodes) + 5, len(backend.units)))
            circuit = refined.circuit if len(refined.circuit.nodes) > 0 else circuit

        elif cfg.solver == "greedy":
            from mip.solvers.search import GreedyPruner

            pruner = GreedyPruner.for_llm(backend, task, ablation_mode=cfg.ablation_mode)
            refined = pruner.run(circuit)
            circuit = refined.circuit if len(refined.circuit.nodes) > 0 else circuit

        elif cfg.solver == "evolutionary":
            from mip.solvers.search import EvolutionarySearch

            evo = EvolutionarySearch.for_llm(backend, task, ablation_mode=cfg.ablation_mode)
            refined = evo.run(generations=10, population_size=8)
            circuit = refined.circuit if len(refined.circuit.nodes) > 0 else circuit

        elif cfg.solver == "all":
            from mip.solvers.search import BeamSearch, GreedyPruner, EvolutionarySearch

            results_list = []
            for SolverCls in [BeamSearch, GreedyPruner, EvolutionarySearch]:
                s = SolverCls.for_llm(backend, task, ablation_mode=cfg.ablation_mode)
                if SolverCls == BeamSearch:
                    r = s.run(max_size=min(len(circuit.nodes) + 5, len(backend.units)))
                elif SolverCls == EvolutionarySearch:
                    r = s.run(generations=5, population_size=4)
                else:
                    r = s.run(circuit)
                results_list.append(r)
            best = min(results_list, key=lambda r: len(r.circuit.nodes))
            circuit = best.circuit if len(best.circuit.nodes) > 0 else circuit

        print("[Step 6/14] Computing faithfulness...")
        from mip.metrics.llm_metrics import LogitDiffFaithfulness

        full_diffs: list[float] = []
        for example in task.evaluation_examples:
            fd = backend.get_logit_diff(
                example.clean_prompt, example.correct_token, example.incorrect_token
            )
            full_diffs.append(fd)

        circuit_diffs = evaluator(circuit)

        ldf = LogitDiffFaithfulness()
        faithfulness = ldf.compute(
            full_diffs,
            circuit_diffs,
            n_circuit_components=len(circuit.nodes),
            n_total_components=len(backend.units),
        )
        print(f"  Faithfulness: {faithfulness.mean_recovery:.3f}")

        logit_lens_result = None
        if cfg.run_logit_lens and task.examples:
            print("[Step 7/14] Running logit lens analysis...")
            from mip.features.logit_lens import LogitLensEngine

            example = task.examples[0]
            engine = LogitLensEngine(backend)
            try:
                logit_lens_result = engine.analyse(
                    example.clean_prompt, example.correct_token
                )
                layer = logit_lens_result.first_correct_layer()
                print(f"  First correct layer: {layer}")
            except Exception as e:
                print(f"  Logit lens failed: {e}")
        else:
            print("[Step 7/14] Skipping logit lens (disabled).")

        dla_result = None
        if cfg.run_dla and task.examples:
            print("[Step 8/14] Running direct logit attribution...")
            from mip.features.direct_logit_attribution import DirectLogitAttributor

            example = task.examples[0]
            attributor = DirectLogitAttributor(backend)
            try:
                dla_result = attributor.attribute(
                    example.clean_prompt, example.correct_token
                )
                top = dla_result.top_positive(1)
                if top:
                    print(f"  Top positive contributor: {top[0].unit}")
            except Exception as e:
                print(f"  DLA failed: {e}")
        else:
            print("[Step 8/14] Skipping DLA (disabled).")

        sae_features: list = []
        if cfg.run_sae:
            print("[Step 9/14] Running SAE feature analysis...")
            from mip.features.sparse_autoencoder import SparseAutoencoder

            try:
                hook_name = f"blocks.{backend.model.cfg.n_layers // 2}.hook_resid_pre"
                sae = SparseAutoencoder.from_pretrained(cfg.model_name, hook_name)
                if task.examples:
                    example = task.examples[0]
                    token_ids = backend.tokenize(example.clean_prompt).unsqueeze(0)
                    import torch
                    with torch.no_grad():
                        _, cache = backend.model.run_with_cache(token_ids)
                    if hook_name in cache:
                        act = cache[hook_name][0, -1, :]
                        result = sae.analyse_activation(act, backend.tokenizer)
                        sae_features.append(result)
            except Exception as e:
                print(f"  SAE analysis skipped: {e}")
        else:
            print("[Step 9/14] Skipping SAE (disabled).")

        print("[Step 10/14] Computing completeness...")
        from mip.completeness.metrics import CompletenessMetric

        completeness = CompletenessMetric().compute_llm(
            full_diffs,
            circuit_diffs,
            n_circuit_components=len(circuit.nodes),
            n_total_components=len(backend.units),
        )
        print(f"  Completeness: {completeness.explained_fraction:.3f}")

        print("[Step 11/14] Computing PAC guarantee...")
        from mip.formal.guarantees import GuaranteeEstimator

        faithfulness_scores = [
            cd / fd if abs(fd) > 1e-8 else 1.0
            for fd, cd in zip(full_diffs, circuit_diffs)
        ]
        try:
            guarantee = GuaranteeEstimator().pac_bound_llm(faithfulness_scores, delta=0.05)
        except ValueError as e:
            print(f"  PAC bound warning: {e}")
            guarantee = GuaranteeEstimator().pac_bound(
                [max(0.0, 1.0 - s) for s in faithfulness_scores],
                delta=0.05,
                loss_range=(0.0, 1.0),
            )

        print("[Step 12/14] Computing robustness certificate...")
        from mip.robustness.certificates import RobustnessVerifier

        def ref_fn(example_idx: object) -> list[float]:
            idx = int(example_idx)
            ex = task.evaluation_examples[idx]
            return [backend.get_logit_diff(ex.clean_prompt, ex.correct_token, ex.incorrect_token)]

        def circ_fn(circ: Circuit, example_idx: object) -> list[float]:
            idx = int(example_idx)
            ex = task.evaluation_examples[idx]

            if cfg.ablation_mode == "mean":
                interventions = evaluator.build_interventions(circ, backend.units)
                return [backend.get_logit_diff(ex.clean_prompt, ex.correct_token, ex.incorrect_token, interventions=interventions)]
            masks = evaluator.build_masks(circ, backend.units)
            return [backend.get_logit_diff(ex.clean_prompt, ex.correct_token, ex.incorrect_token, masks=masks)]

        verifier = RobustnessVerifier(reference=ref_fn, candidate=circ_fn)
        domain_sample = list(range(min(10, len(task.evaluation_examples))))
        robustness = verifier.verify_finite_domain(
            circuit, domain_sample, tolerance=cfg.faithfulness_threshold
        )
        print(f"  Robustness bound: {robustness.certified_bound:.4f}")

        print("[Step 13/14] Building 11-section research report...")
        top_components = patching_results.top_components(5)
        top_strs = [
            f"{r.unit} (score={r.normalized_patch_score:.3f})" for r in top_components
        ]
        evidence_items = [
            f"Circuit contains {len(circuit.nodes)} components out of {len(backend.units)} total",
            f"Faithfulness (logit-diff recovery): {faithfulness.mean_recovery:.3f} "
            f"[95% CI: {faithfulness.ci_95[0]:.3f}-{faithfulness.ci_95[1]:.3f}]",
            f"Compression ratio: {faithfulness.compression_ratio:.1%} of model compressed away",
            f"Ablation mode: {cfg.ablation_mode}",
        ]
        causal_items = [
            f"Activation patching identified top components: {', '.join(top_strs[:3])}",
            f"Patching threshold used: {cfg.patching_threshold}",
            f"Task: {task.name} — {task.description}",
        ]
        info_items = [
            f"Direct logit attribution computed for {len(circuit.nodes)} circuit components",
        ]
        if dla_result is not None:
            pos = dla_result.top_positive(3)
            info_items.append(
                "Top positive DLA contributors: "
                + ", ".join(f"{c.unit}({c.logit_contribution:.3f})" for c in pos)
            )

        from mip.meta_reliability.score import ReliabilityComponents, ReliabilityScorer
        reliability = ReliabilityScorer().score(
            ReliabilityComponents(
                causal_validity=min(1.0, faithfulness.mean_recovery),
                completeness=completeness.explained_fraction,
                robustness=1.0 if robustness.robust else 0.5,
                uncertainty=faithfulness.ci_95[0],
                formal_guarantee=guarantee.confidence,
            )
        )

        unknown_items: list[str] = []
        for r in patching_results.top_components(20):
            if r.unit not in circuit.nodes and abs(r.normalized_patch_score) > cfg.patching_threshold:
                unknown_items.append(
                    f"{r.unit} has score {r.normalized_patch_score:.3f} but was excluded from circuit"
                )

        limitations = [
            f"Analysis uses {cfg.ablation_mode} ablation which may not capture all component interactions",
            f"Circuit identified on {task.name} task only — generalization not guaranteed",
            f"Model: {cfg.model_name} — results may differ across model versions",
            "Activation patching assumes linear decomposability of the residual stream",
        ]
        if len(task.examples) < 200:
            limitations.append(
                f"Only {len(task.examples)} examples used — PAC bound may be vacuous"
            )

        report = QueryReport(
            hypothesis=(
                f"The {task.name} behavior in {cfg.model_name} is implemented by a circuit of "
                f"{len(circuit.nodes)} components: {', '.join(str(u) for u in list(circuit.nodes)[:5])}"
                f"{'...' if len(circuit.nodes) > 5 else ''}"
            ),
            evidence=evidence_items,
            causal_validation=causal_items,
            information_analysis=info_items,
            confidence=reliability,
            limitations=limitations,
            completeness_score=completeness.explained_fraction,
            robustness_worst_case_bound=robustness.certified_bound,
            formal_epsilon=guarantee.epsilon,
            formal_delta=guarantee.delta,
            residual_analysis=[
                f"Mean residual logit-diff: {sum(completeness.residual_signal)/max(1,len(completeness.residual_signal)):.4f}",
                f"Unexplained fraction: {completeness.unexplained_fraction:.3f}",
            ],
            unknown_detection=unknown_items or ["No unexplained computation flagged above threshold."],
            meta_reliability_score=reliability,
        )

        print("[Step 14/14] Saving results...")
        runtime = time.time() - start_time
        result = PipelineResult(
            model_name=cfg.model_name,
            task=task,
            circuit=circuit,
            faithfulness=faithfulness,
            patching_results=patching_results,
            logit_lens=logit_lens_result,
            dla_result=dla_result,
            sae_features=sae_features,
            completeness=completeness,
            guarantee=guarantee,
            robustness=robustness,
            report=report,
            runtime_seconds=runtime,
        )
        result.save(cfg.output_dir)
        print(f"Analysis complete in {runtime:.1f}s")
        return result
