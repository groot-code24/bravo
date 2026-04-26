from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

from mip.core.math import flatten, mean


@dataclass(frozen=True)
class CompletenessResult:
    explained_fraction: float
    unexplained_fraction: float
    explanation_gap: float
    residual_signal: tuple[float, ...]
    computation_coverage: Mapping[str, float]

    @property
    def percent_explained(self) -> float:
        return 100.0 * self.explained_fraction


class CompletenessMetric:
    def compute(self, model_outputs: Sequence[float], circuit_outputs: Sequence[float], coverage: Mapping[str, float] | None = None) -> CompletenessResult:
        model, circuit = flatten(model_outputs), flatten(circuit_outputs)
        residual = tuple(m - c for m, c in zip(model, circuit))
        centered = [v - mean(model) for v in model]
        total = sum(v * v for v in centered) or sum(v * v for v in model) or 1.0
        unexplained = max(0.0, min(1.0, sum(v * v for v in residual) / total))
        explained = 1.0 - unexplained
        return CompletenessResult(explained, unexplained, unexplained, residual, dict(coverage or {}))

    def compute_llm(
        self,
        full_model_diffs: list[float],
        circuit_diffs: list[float],
        n_circuit_components: int,
        n_total_components: int,
    ) -> CompletenessResult:
        from mip.metrics.llm_metrics import LogitDiffFaithfulness
        ldf = LogitDiffFaithfulness()
        faithfulness = ldf.compute(
            full_model_diffs,
            circuit_diffs,
            n_circuit_components=n_circuit_components,
            n_total_components=n_total_components,
        )
        residual_signal = tuple(f - c for f, c in zip(full_model_diffs, circuit_diffs))
        return CompletenessResult(
            explained_fraction=faithfulness.mean_recovery,
            unexplained_fraction=1.0 - faithfulness.mean_recovery,
            explanation_gap=faithfulness.std_recovery,
            residual_signal=residual_signal,
            computation_coverage={
                "n_circuit": float(n_circuit_components),
                "n_total": float(n_total_components),
                "compression_ratio": float(faithfulness.compression_ratio),
                "ci_95_lower": float(faithfulness.ci_95[0]),
                "ci_95_upper": float(faithfulness.ci_95[1]),
            },
        )
