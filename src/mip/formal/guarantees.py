from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

from mip.core.math import mean


@dataclass(frozen=True)
class ValidityDomain:
    name: str
    assumptions: tuple[str, ...]
    sample_size: int
    bounded_loss_range: tuple[float, float]


@dataclass(frozen=True)
class CertifiedBounds:
    behavioral_divergence_lower: float
    behavioral_divergence_upper: float
    information_loss_lower: float
    information_loss_upper: float


@dataclass(frozen=True)
class FormalGuarantee:
    epsilon: float
    delta: float
    validity_domain: ValidityDomain
    bounds: CertifiedBounds
    statement: str

    @property
    def confidence(self) -> float:
        return 1.0 - self.delta


class GuaranteeEstimator:
    def pac_bound_llm(
        self,
        faithfulness_scores: list[float],
        delta: float = 0.05,
    ) -> FormalGuarantee:
        import warnings

        n = len(faithfulness_scores)
        if n < 50:
            raise ValueError(
                f"PAC bound requires >= 50 examples. Got {n}. "
                "Collect more task examples."
            )
        if n < 200:
            eps_preview = math.sqrt(math.log(2.0 / delta) / (2.0 * n))
            warnings.warn(
                f"PAC bound with {n} examples: epsilon={eps_preview:.3f} is likely vacuous. "
                "Recommend n>=200.",
                UserWarning,
                stacklevel=2,
            )

        errors = [max(0.0, 1.0 - s) for s in faithfulness_scores]
        return self.pac_bound(
            errors,
            delta=delta,
            loss_range=(0.0, 1.0),
            domain_name="faithfulness_evaluation",
            assumptions=("iid samples from task distribution", "faithfulness in [0,1]"),
        )

    def pac_bound(
        self,
        empirical_errors: Sequence[float],
        delta: float,
        loss_range: tuple[float, float] = (0.0, 1.0),
        domain_name: str = "empirical_distribution",
        assumptions: Sequence[str] = ("iid samples from D", "bounded divergence"),
        information_losses: Sequence[float] | None = None,
    ) -> FormalGuarantee:
        if not empirical_errors:
            raise ValueError("PAC bound requires at least one empirical error")
        if not 0.0 < delta < 1.0:
            raise ValueError("delta must lie in (0, 1)")
        low, high = loss_range
        radius = (high - low) * math.sqrt(
            math.log(1.0 / delta) / (2.0 * len(empirical_errors))
        )
        empirical = mean(list(empirical_errors))
        info = mean(list(information_losses or [0.0]))
        bounds = CertifiedBounds(
            max(low, empirical - radius),
            min(high, empirical + radius),
            max(0.0, info - radius),
            info + radius,
        )
        domain = ValidityDomain(
            domain_name, tuple(assumptions), len(empirical_errors), loss_range
        )
        statement = (
            f"With probability >= {1.0 - delta:.3f}, behavioral error <= "
            f"{bounds.behavioral_divergence_upper:.6f} on {domain.name}."
        )
        return FormalGuarantee(
            bounds.behavioral_divergence_upper, delta, domain, bounds, statement
        )
