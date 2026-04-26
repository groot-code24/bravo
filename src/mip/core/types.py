from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, order=True)
class UnitID:

    kind: str
    layer: int
    index: int | None = None
    token: int | None = None
    architecture: str = "generic"
    component: str | None = None

    def __str__(self) -> str:
        parts = [self.kind, f"L{self.layer}"]
        if self.index is not None:
            parts.append(f"I{self.index}")
        if self.token is not None:
            parts.append(f"T{self.token}")
        if self.architecture != "generic":
            parts.append(f"A{self.architecture}")
        if self.component is not None:
            parts.append(f"C{self.component}")
        return ":".join(parts)

    @classmethod
    def parse(cls, value: str) -> "UnitID":
        parts = value.split(":")
        if len(parts) < 2 or not parts[1].startswith("L"):
            raise ValueError(f"Invalid UnitID string: {value!r}")
        kwargs: dict[str, object] = {"kind": parts[0], "layer": int(parts[1][1:])}
        for part in parts[2:]:
            if part.startswith("I"):
                kwargs["index"] = int(part[1:])
            elif part.startswith("T"):
                kwargs["token"] = int(part[1:])
            elif part.startswith("A"):
                kwargs["architecture"] = part[1:]
            elif part.startswith("C"):
                kwargs["component"] = part[1:]
            else:
                raise ValueError(f"Unknown UnitID segment: {part!r}")
        return cls(**kwargs)


@dataclass(frozen=True, order=True)
class CircuitEdge:
    source: UnitID
    target: UnitID
    relation: str = "causal"
    weight: float = 1.0

    def as_tuple(self) -> tuple[str, str, str, float]:
        return (str(self.source), str(self.target), self.relation, self.weight)
