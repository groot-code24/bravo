from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence


@dataclass(frozen=True)
class QueryReport:
    hypothesis: str
    evidence: Sequence[str]
    causal_validation: Sequence[str]
    information_analysis: Sequence[str]
    confidence: float
    limitations: Sequence[str]
    completeness_score: float = 0.0
    robustness_worst_case_bound: float | None = None
    formal_epsilon: float | None = None
    formal_delta: float | None = None
    residual_analysis: Sequence[str] = field(default_factory=tuple)
    unknown_detection: Sequence[str] = field(default_factory=tuple)
    meta_reliability_score: float | None = None

    def to_markdown(self) -> str:
        robustness = f"{self.robustness_worst_case_bound:.6f}" if self.robustness_worst_case_bound is not None else "not certified"
        formal = f"epsilon={self.formal_epsilon:.6f}, delta={self.formal_delta:.6f}" if self.formal_epsilon is not None and self.formal_delta is not None else "not certified"
        confidence = [f"{self.confidence:.3f}"]
        if self.meta_reliability_score is not None:
            confidence.append(f"Meta-reliability score: {self.meta_reliability_score:.3f}")
        return "\n".join([
            "1. Hypothesis", self.hypothesis,
            "2. Evidence", *[f"- {x}" for x in self.evidence],
            "3. Causal validation", *[f"- {x}" for x in self.causal_validation],
            "4. Information analysis", *[f"- {x}" for x in self.information_analysis],
            "5. Completeness score", f"{self.completeness_score:.3f}",
            "6. Robustness (worst-case bound)", robustness,
            "7. Formal guarantee (epsilon, delta)", formal,
            "8. Residual analysis", *[f"- {x}" for x in (self.residual_analysis or ("No residual analysis supplied.",))],
            "9. Confidence", *confidence,
            "10. Limitations", *[f"- {x}" for x in self.limitations],
            "11. Unknown detection", *[f"- {x}" for x in (self.unknown_detection or ("No unknown computation flagged.",))],
        ])
