from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from mip.core.types import UnitID

if TYPE_CHECKING:
    import torch
    from mip.backend.model_backend import TransformerBackend


@dataclass(frozen=True)
class ComponentContribution:

    unit: UnitID
    logit_contribution: float
    fraction_of_total: float


@dataclass
class DLAResult:

    contributions: list[ComponentContribution]
    prompt: str
    target_token: str
    total_logit: float

    def top_positive(self, n: int = 10) -> list[ComponentContribution]:
        return sorted(
            (c for c in self.contributions if c.logit_contribution > 0),
            key=lambda c: c.logit_contribution,
            reverse=True,
        )[:n]

    def top_negative(self, n: int = 10) -> list[ComponentContribution]:
        return sorted(
            (c for c in self.contributions if c.logit_contribution < 0),
            key=lambda c: c.logit_contribution,
        )[:n]

    def to_bar_chart_data(self, n: int = 20) -> dict:
        sorted_contrib = sorted(
            self.contributions,
            key=lambda c: abs(c.logit_contribution),
            reverse=True,
        )[:n]
        return {
            "labels": [str(c.unit) for c in sorted_contrib],
            "values": [float(c.logit_contribution) for c in sorted_contrib],
            "fractions": [float(c.fraction_of_total) for c in sorted_contrib],
            "total_logit": float(self.total_logit),
            "prompt": self.prompt,
            "target_token": self.target_token,
        }


class DirectLogitAttributor:

    def __init__(self, backend: "TransformerBackend") -> None:
        self.backend = backend

    def attribute(
        self,
        prompt: str,
        target_token: str,
        position: int = -1,
    ) -> DLAResult:
        import torch

        model = self.backend.model
        cfg = model.cfg
        n_layers = cfg.n_layers
        n_heads = cfg.n_heads

        target_ids = self.backend.tokenizer.encode(target_token, add_special_tokens=False)
        if not target_ids:
            raise ValueError(f"Target token {target_token!r} could not be tokenized.")
        target_id = target_ids[0]

        token_ids = self.backend.tokenize(prompt).unsqueeze(0)

        with torch.no_grad():
            _, cache = model.run_with_cache(token_ids)

        W_U = model.W_U
        target_direction = W_U[:, target_id]

        pos_idx = position

        contributions: list[ComponentContribution] = []
        total_logit = 0.0

        for layer in range(n_layers):
            head_hook = f"blocks.{layer}.attn.hook_result"
            if head_hook in cache:
                head_out = cache[head_hook]
                pos_act = pos_idx if pos_idx >= 0 else head_out.shape[1] - 1
                for head in range(n_heads):
                    component_out = head_out[0, pos_act, head, :]
                    contribution = float(
                        torch.dot(component_out.float(), target_direction.float()).item()
                    )
                    contributions.append(ComponentContribution(
                        unit=UnitID("head", layer, head, architecture="transformer"),
                        logit_contribution=contribution,
                        fraction_of_total=0.0,
                    ))
                    total_logit += contribution

            mlp_hook = f"blocks.{layer}.hook_mlp_out"
            if mlp_hook in cache:
                mlp_out = cache[mlp_hook]
                pos_act = pos_idx if pos_idx >= 0 else mlp_out.shape[1] - 1
                component_out = mlp_out[0, pos_act, :]
                contribution = float(
                    torch.dot(component_out.float(), target_direction.float()).item()
                )
                contributions.append(ComponentContribution(
                    unit=UnitID("mlp", layer, architecture="transformer"),
                    logit_contribution=contribution,
                    fraction_of_total=0.0,
                ))
                total_logit += contribution

        total_abs = sum(abs(c.logit_contribution) for c in contributions) or 1.0
        contributions = [
            ComponentContribution(
                unit=c.unit,
                logit_contribution=c.logit_contribution,
                fraction_of_total=abs(c.logit_contribution) / total_abs,
            )
            for c in contributions
        ]
        contributions.sort(key=lambda c: abs(c.logit_contribution), reverse=True)

        return DLAResult(
            contributions=contributions,
            prompt=prompt,
            target_token=target_token,
            total_logit=total_logit,
        )
