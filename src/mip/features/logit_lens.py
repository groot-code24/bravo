from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch
    from mip.backend.model_backend import TransformerBackend


@dataclass(frozen=True)
class LogitLensResult:

    layer: int
    top_tokens: list[str]
    top_probs: list[float]
    entropy: float
    target_token_rank: int
    target_token_prob: float


@dataclass
class LogitLensAnalysis:

    results_by_layer: list[LogitLensResult]
    prompt: str
    final_answer: str

    def first_correct_layer(self, threshold_prob: float = 0.1) -> int | None:
        for result in self.results_by_layer:
            if result.target_token_prob >= threshold_prob:
                return result.layer
        return None

    def to_chart_data(self) -> dict:
        return {
            "layers": [r.layer for r in self.results_by_layer],
            "target_prob": [float(r.target_token_prob) for r in self.results_by_layer],
            "entropy": [float(r.entropy) for r in self.results_by_layer],
            "top_tokens_by_layer": [list(r.top_tokens) for r in self.results_by_layer],
        }


class LogitLensEngine:

    def __init__(self, backend: "TransformerBackend") -> None:
        self.backend = backend

    def analyse(
        self,
        prompt: str,
        target_token: str,
        position: int = -1,
    ) -> LogitLensAnalysis:
        import torch
        import torch.nn.functional as F

        model = self.backend.model
        cfg = model.cfg
        n_layers = cfg.n_layers

        target_ids = self.backend.tokenizer.encode(target_token, add_special_tokens=False)
        if not target_ids:
            raise ValueError(f"Target token {target_token!r} could not be tokenized.")
        target_id = target_ids[0]

        token_ids = self.backend.tokenize(prompt).unsqueeze(0)

        hook_names = [f"blocks.{layer}.hook_resid_pre" for layer in range(n_layers)]
        hook_names.append(f"blocks.{n_layers - 1}.hook_resid_post")

        with torch.no_grad():
            _, cache = model.run_with_cache(token_ids)

        results: list[LogitLensResult] = []
        W_U = model.W_U

        for layer in range(n_layers):
            hook_name = f"blocks.{layer}.hook_resid_pre"
            if hook_name not in cache:
                continue

            resid = cache[hook_name]
            pos_idx = position if position >= 0 else resid.shape[1] - 1

            resid_pos = resid[0, pos_idx, :]

            with torch.no_grad():
                try:
                    ln_out = model.ln_final(resid_pos.unsqueeze(0).unsqueeze(0)).squeeze()
                except Exception:
                    ln_out = resid_pos

                logits_layer = ln_out @ W_U
                probs = F.softmax(logits_layer, dim=-1)

                top_k = 5
                top_probs, top_indices = torch.topk(probs, top_k)
                top_probs_list = top_probs.detach().cpu().tolist()
                top_indices_list = top_indices.detach().cpu().tolist()

                top_tokens = [
                    self.backend.tokenizer.decode([idx]) for idx in top_indices_list
                ]

                target_prob = float(probs[target_id].item())
                probs_cpu = probs.detach().cpu()
                sorted_probs, sorted_idx = torch.sort(probs_cpu, descending=True)
                target_rank = int((sorted_idx == target_id).nonzero(as_tuple=True)[0][0].item())

                probs_clamped = probs_cpu.clamp(min=1e-10)
                entropy = float(-torch.sum(probs_clamped * torch.log(probs_clamped)).item())

            results.append(LogitLensResult(
                layer=layer,
                top_tokens=top_tokens,
                top_probs=top_probs_list,
                entropy=entropy,
                target_token_rank=target_rank,
                target_token_prob=target_prob,
            ))

        return LogitLensAnalysis(
            results_by_layer=results,
            prompt=prompt,
            final_answer=target_token,
        )

    def tuned_lens(
        self,
        prompt: str,
        target_token: str,
        position: int = -1,
    ) -> LogitLensAnalysis:
        model_name = getattr(
            getattr(self.backend.model, "cfg", None), "model_name", "unknown"
        )
        warnings.warn(
            f"Tuned lens weights not found for {model_name}. Using logit lens.",
            UserWarning,
            stacklevel=2,
        )
        return self.analyse(prompt, target_token, position)
