from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch


class KLDivergenceMetric:

    def compute(
        self,
        reference_logits: "torch.Tensor",
        circuit_logits: "torch.Tensor",
        temperature: float = 1.0,
    ) -> float:
        import torch
        import torch.nn.functional as F

        ref_log_probs = F.log_softmax(reference_logits / temperature, dim=-1)
        circ_log_probs = F.log_softmax(circuit_logits / temperature, dim=-1)
        ref_probs = ref_log_probs.exp()

        kl = F.kl_div(circ_log_probs, ref_probs, reduction="sum", log_target=False)
        return float(kl.clamp(0.0, 100.0).item())

    def batch_compute(
        self,
        reference_logits: list["torch.Tensor"],
        circuit_logits: list["torch.Tensor"],
    ) -> tuple[float, float]:
        import math

        scores = [
            self.compute(ref, circ)
            for ref, circ in zip(reference_logits, circuit_logits)
        ]
        if not scores:
            return 0.0, 0.0
        mean_kl = sum(scores) / len(scores)
        if len(scores) > 1:
            variance = sum((s - mean_kl) ** 2 for s in scores) / (len(scores) - 1)
            std_kl = math.sqrt(variance)
        else:
            std_kl = 0.0
        return mean_kl, std_kl


@dataclass(frozen=True)
class FaithfulnessResult:

    mean_recovery: float
    std_recovery: float
    n_examples: int
    ci_95: tuple[float, float]
    n_circuit_components: int
    n_total_components: int

    @property
    def is_faithful(self) -> bool:
        return self.mean_recovery >= 0.90

    @property
    def compression_ratio(self) -> float:
        if self.n_total_components == 0:
            return 0.0
        return 1.0 - (self.n_circuit_components / self.n_total_components)

    def to_dict(self) -> dict:
        return {
            "mean_recovery": float(self.mean_recovery),
            "std_recovery": float(self.std_recovery),
            "n_examples": int(self.n_examples),
            "ci_95_lower": float(self.ci_95[0]),
            "ci_95_upper": float(self.ci_95[1]),
            "n_circuit_components": int(self.n_circuit_components),
            "n_total_components": int(self.n_total_components),
            "is_faithful": bool(self.is_faithful),
            "compression_ratio": float(self.compression_ratio),
        }


class LogitDiffFaithfulness:

    def compute(
        self,
        full_model_diffs: list[float],
        circuit_diffs: list[float],
        n_circuit_components: int = 0,
        n_total_components: int = 1,
    ) -> "FaithfulnessResult":
        import math

        recoveries: list[float] = []
        for fd, cd in zip(full_model_diffs, circuit_diffs):
            if abs(fd) > 1e-8:
                recoveries.append(cd / fd)
            else:
                recoveries.append(1.0 if abs(cd) < 1e-8 else 0.0)

        n = len(recoveries)
        if n == 0:
            return FaithfulnessResult(
                mean_recovery=0.0,
                std_recovery=0.0,
                n_examples=0,
                ci_95=(0.0, 0.0),
                n_circuit_components=n_circuit_components,
                n_total_components=n_total_components,
            )

        mean_r = sum(recoveries) / n
        if n > 1:
            variance = sum((r - mean_r) ** 2 for r in recoveries) / (n - 1)
            std_r = math.sqrt(variance)
        else:
            std_r = 0.0

        rng = random.Random(42)
        bootstrap_means: list[float] = []
        for _ in range(1000):
            sample = [rng.choice(recoveries) for _ in range(n)]
            bootstrap_means.append(sum(sample) / n)
        bootstrap_means.sort()
        lower = bootstrap_means[int(0.025 * 1000)]
        upper = bootstrap_means[int(0.975 * 1000)]

        return FaithfulnessResult(
            mean_recovery=mean_r,
            std_recovery=std_r,
            n_examples=n,
            ci_95=(lower, upper),
            n_circuit_components=n_circuit_components,
            n_total_components=n_total_components,
        )

    def minimum_circuit_score(
        self,
        faithfulness: "FaithfulnessResult",
        n_circuit_components: int,
        n_total_components: int,
    ) -> float:
        ratio = n_circuit_components / n_total_components if n_total_components > 0 else 1.0
        return faithfulness.mean_recovery - 0.01 * ratio
