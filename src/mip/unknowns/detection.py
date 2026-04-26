from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

from mip.core.math import mean


@dataclass(frozen=True)
class UnknownRegion:
    name: str
    anomaly_score: float
    reason: str


class UnknownDetectionEngine:
    def detect_residual_anomalies(self, residual_signal: Sequence[float], threshold: float = 0.1) -> list[UnknownRegion]:
        baseline = mean([abs(v) for v in residual_signal]) if residual_signal else 0.0
        return [UnknownRegion(f"residual[{i}]", abs(v), "unexplained computation") for i, v in enumerate(residual_signal) if abs(v) >= max(threshold, baseline) and abs(v) > 0.0]

    def detect_activation_anomalies(self, activations: Mapping[str, Sequence[float]], z_threshold: float = 2.0) -> list[UnknownRegion]:
        scores = {k: mean([abs(v) for v in vals]) for k, vals in activations.items()}
        center = mean(list(scores.values())) if scores else 0.0
        spread = mean([abs(v - center) for v in scores.values()]) or 1.0
        return [UnknownRegion(k, abs(v - center) / spread, "activation outside explained manifold") for k, v in scores.items() if abs(v - center) / spread >= z_threshold]
