from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Protocol

from mip.core.types import UnitID


@dataclass
class ActivationCache:
    values: dict[UnitID, Any] = field(default_factory=dict)

    def record(self, unit: UnitID, value: Any) -> None:
        self.values[unit] = value


@dataclass(frozen=True)
class Intervention:
    unit: UnitID
    value: Any | Callable[[Any], Any]

    def apply(self, current: Any) -> Any:
        return self.value(current) if callable(self.value) else self.value


class IntervenableModel(Protocol):
    units: tuple[UnitID, ...]

    def run(self, inputs: Any, masks: Mapping[UnitID, float] | None = None, interventions: Mapping[UnitID, Intervention] | None = None) -> Any:
        ...
