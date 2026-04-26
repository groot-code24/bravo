from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

from mip.core.math import dot
from mip.core.types import UnitID


@dataclass(frozen=True)
class DataContribution:
    example_id: str
    contribution: float
    mapped_units: tuple[UnitID, ...]


class DataAttributionEngine:
    def influence_scores(self, train_gradients: Mapping[str, Sequence[float]], circuit_gradient: Sequence[float], unit_map: Mapping[str, Sequence[UnitID]] | None = None) -> list[DataContribution]:
        return sorted(
            [DataContribution(k, dot(v, circuit_gradient), tuple((unit_map or {}).get(k, tuple()))) for k, v in train_gradients.items()],
            key=lambda item: abs(item.contribution),
            reverse=True,
        )
