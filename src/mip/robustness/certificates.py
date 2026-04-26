from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

from mip.core.circuit import Circuit
from mip.core.math import mse


@dataclass(frozen=True)
class VulnerabilityPoint:
    input_value: object
    divergence: float
    certificate: str


@dataclass(frozen=True)
class RobustnessCertificate:
    worst_case_divergence: float
    certified_bound: float
    domain: str
    method: str
    vulnerability_map: tuple[VulnerabilityPoint, ...]
    robust: bool


class RobustnessVerifier:
    def __init__(self, reference: Callable[[object], Sequence[float]], candidate: Callable[[Circuit, object], Sequence[float]]) -> None:
        self.reference = reference
        self.candidate = candidate

    def verify_finite_domain(self, circuit: Circuit, domain: Sequence[object], tolerance: float) -> RobustnessCertificate:
        points = tuple(
            VulnerabilityPoint(value, mse(self.reference(value), self.candidate(circuit, value)), "finite-domain exhaustive check")
            for value in domain
        )
        worst = max((p.divergence for p in points), default=0.0)
        return RobustnessCertificate(worst, worst, f"finite domain of {len(domain)} inputs", "adversarial_verification", tuple(sorted(points, key=lambda p: p.divergence, reverse=True)), worst <= tolerance)

    def lipschitz_bound(self, center_divergence: float, model_lipschitz: float, circuit_lipschitz: float, perturbation_radius: float, domain: str, tolerance: float) -> RobustnessCertificate:
        bound = center_divergence + (model_lipschitz + circuit_lipschitz) * perturbation_radius
        return RobustnessCertificate(bound, bound, domain, "lipschitz_bound", tuple(), bound <= tolerance)
