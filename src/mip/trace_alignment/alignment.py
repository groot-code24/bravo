from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

from mip.core.math import cosine


@dataclass(frozen=True)
class ReasoningStepContribution:
    step: str
    token_index: int
    unit_path: tuple[str, ...]
    contribution: float


@dataclass(frozen=True)
class ReasoningAlignmentResult:
    aligned_paths: tuple[ReasoningStepContribution, ...]
    mean_alignment: float


class ReasoningAlignment:
    def align(self, activation_trajectory: Mapping[int, Sequence[float]], reasoning_steps: Mapping[str, Sequence[float]], circuit_paths: Mapping[int, Sequence[str]] | None = None) -> ReasoningAlignmentResult:
        paths = []
        for step, vector in reasoning_steps.items():
            score, token = max(((cosine(vector, activation), token) for token, activation in activation_trajectory.items()), key=lambda item: item[0])
            paths.append(ReasoningStepContribution(step, token, tuple((circuit_paths or {}).get(token, tuple())), score))
        mean_alignment = sum(p.contribution for p in paths) / max(len(paths), 1)
        return ReasoningAlignmentResult(tuple(paths), mean_alignment)
