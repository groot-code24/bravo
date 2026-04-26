from __future__ import annotations

from typing import TYPE_CHECKING

from mip.core.circuit import Circuit
from mip.core.types import UnitID

if TYPE_CHECKING:
    from mip.backend.model_backend import TransformerBackend
    from mip.tasks.task import Task


class AblationEvaluator:

    def __init__(
        self,
        backend: "TransformerBackend",
        task: "Task",
        ablation_mode: str = "mean",
        mean_cache: dict | None = None,
    ) -> None:
        self.backend = backend
        self.task = task
        self.ablation_mode = ablation_mode
        self._mean_cache = mean_cache
        self._full_model_diffs: list[float] | None = None

    def _ensure_mean_cache(self) -> None:
        if self._mean_cache is not None or self.ablation_mode != "mean":
            return
        all_units = self.backend.units
        hook_names = []
        for unit in all_units:
            if unit.kind == "head":
                hook_names.append(f"blocks.{unit.layer}.attn.hook_z")
            elif unit.kind == "mlp":
                hook_names.append(f"blocks.{unit.layer}.hook_mlp_out")
        hook_names = list(set(hook_names))
        print(
            f"Computing mean ablation baseline over "
            f"{len(self.task.reference_prompts)} reference prompts..."
        )
        self._mean_cache = self.backend.mean_activations(
            self.task.reference_prompts, hook_names
        )

    def build_masks(
        self, circuit: Circuit, all_units: tuple[UnitID, ...]
    ) -> dict[UnitID, float]:
        masks: dict[UnitID, float] = {}
        for unit in all_units:
            if unit.kind not in ("head", "mlp"):
                continue
            if unit in circuit.nodes:
                masks[unit] = 1.0
            else:
                masks[unit] = 0.0
        return masks

    def build_interventions(
        self, circuit: Circuit, all_units: tuple[UnitID, ...]
    ) -> "dict[UnitID, object]":
        from mip.instrumentation.hooks import Intervention

        self._ensure_mean_cache()
        interventions: dict[UnitID, Intervention] = {}

        for unit in all_units:
            if unit.kind not in ("head", "mlp"):
                continue
            if unit in circuit.nodes:
                continue


            if unit.kind == "head":
                hook_name = f"blocks.{unit.layer}.attn.hook_z"
            else:
                hook_name = f"blocks.{unit.layer}.hook_mlp_out"

            mean_tensor = (self._mean_cache or {}).get(hook_name)
            if mean_tensor is None:

                interventions[unit] = Intervention(unit=unit, value=lambda v: v * 0.0)
                continue


            def _make_mean_fn(mean_val: object, head_idx: "int | None") -> object:
                import torch as _torch

                def _mean_hook(current: object) -> object:


                    expanded = mean_val.to(current.device)
                    if head_idx is not None and current.dim() == 4:
                        out = current.clone()
                        out[:, :, head_idx, :] = expanded[:, :, head_idx, :]
                        return out

                    if expanded.shape != current.shape:
                        expanded = expanded.expand_as(current)
                    return expanded.clone()

                return _mean_hook

            interventions[unit] = Intervention(
                unit=unit,
                value=_make_mean_fn(mean_tensor, unit.index if unit.kind == "head" else None),
            )

        return interventions

    def __call__(self, circuit: Circuit) -> list[float]:
        self._ensure_mean_cache()
        all_units = self.backend.units
        scores: list[float] = []

        if self.ablation_mode == "mean":
            interventions = self.build_interventions(circuit, all_units)
            for example in self.task.evaluation_examples:
                score = self.backend.get_logit_diff(
                    example.clean_prompt,
                    example.correct_token,
                    example.incorrect_token,
                    interventions=interventions,
                )
                scores.append(score)
        else:
            masks = self.build_masks(circuit, all_units)
            for example in self.task.evaluation_examples:
                score = self.backend.get_logit_diff(
                    example.clean_prompt,
                    example.correct_token,
                    example.incorrect_token,
                    masks=masks,
                )
                scores.append(score)

        return scores

    def faithfulness(self, circuit: Circuit) -> float:
        circuit_diffs = self(circuit)
        if self._full_model_diffs is None:
            self._full_model_diffs = []
            for example in self.task.evaluation_examples:
                diff = self.backend.get_logit_diff(
                    example.clean_prompt,
                    example.correct_token,
                    example.incorrect_token,
                )
                self._full_model_diffs.append(diff)
        recoveries: list[float] = []
        for fd, cd in zip(self._full_model_diffs, circuit_diffs):
            if abs(fd) > 1e-8:
                recoveries.append(cd / fd)
            else:
                recoveries.append(1.0 if abs(cd) < 1e-8 else 0.0)
        if not recoveries:
            return 0.0
        return sum(recoveries) / len(recoveries)
