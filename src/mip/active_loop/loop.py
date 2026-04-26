from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence


@dataclass(frozen=True)
class ExperimentResult:
    hypothesis: str
    evidence_score: float
    refined_hypothesis: str
    should_rerun: bool


class ScientificLoop:
    def run_once(self, residual_gap: float, unknown_regions: Sequence[str], evaluator: Callable[[list[str]], float]) -> ExperimentResult:
        hypothesis = f"Residual computation remains in {', '.join(unknown_regions) or 'unlocalized regions'}." if residual_gap > 0.1 else "Current circuit family is sufficient."
        experiments = ["ablate implicated units", "verify robustness", "recompute completeness"]
        score = evaluator(experiments)
        refined = f"Retain: {hypothesis}" if score >= 0.5 else f"Refine: {hypothesis}"
        return ExperimentResult(hypothesis, score, refined, score < 0.8 or residual_gap > 0.05)
