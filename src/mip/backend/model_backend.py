from __future__ import annotations

import warnings
from typing import TYPE_CHECKING, Mapping

from mip.core.types import UnitID
from mip.instrumentation.hooks import ActivationCache, Intervention

if TYPE_CHECKING:
    import torch


def _resolve_device(device: str) -> str:
    try:
        import torch
        if device == "auto":
            if torch.cuda.is_available():
                return "cuda"
            if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                return "mps"
            return "cpu"
        return device
    except ImportError:
        return "cpu"


class TransformerBackend:

    def __init__(self, model: object, tokenizer: object, device: str = "auto") -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.device = _resolve_device(device)

    @classmethod
    def from_pretrained(
        cls,
        model_name: str,
        load_in_4bit: bool = False,
        load_in_8bit: bool = False,
        dtype: str = "float16",
        device: str = "auto",
    ) -> "TransformerBackend":
        resolved_device = _resolve_device(device)
        print(f"Loading {model_name} on {resolved_device} ({dtype})...")

        try:
            import torch
            from transformer_lens import HookedTransformer
        except ImportError as exc:
            raise RuntimeError(
                "Install optional dependencies with `pip install -e .[torch]`."
            ) from exc

        dtype_map = {
            "float16": torch.float16,
            "float32": torch.float32,
            "bfloat16": torch.bfloat16,
        }
        torch_dtype = dtype_map.get(dtype, torch.float16)

        if load_in_4bit or load_in_8bit:
            from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig

            bnb_config = BitsAndBytesConfig(
                load_in_4bit=load_in_4bit,
                load_in_8bit=load_in_8bit,
            )
            hf_model = AutoModelForCausalLM.from_pretrained(
                model_name,
                quantization_config=bnb_config,
                device_map="auto",
            )
            tokenizer = AutoTokenizer.from_pretrained(model_name)
            model = HookedTransformer.from_pretrained_no_processing(
                model_name,
                hf_model=hf_model,
                dtype=torch_dtype,
            )
        else:
            model = HookedTransformer.from_pretrained(
                model_name,
                dtype=torch_dtype,
                device=resolved_device,
            )
            tokenizer = model.tokenizer

        cfg = model.cfg
        print(
            f"Loaded. Layers={cfg.n_layers}, Heads={cfg.n_heads}, dModel={cfg.d_model}"
        )
        return cls(model, tokenizer, device)

    @property
    def units(self) -> tuple[UnitID, ...]:
        cfg = self.model.cfg
        result: list[UnitID] = []
        for layer in range(cfg.n_layers):
            result.append(UnitID("residual_pre", layer, architecture="transformer"))
            for head in range(cfg.n_heads):
                result.append(UnitID("head", layer, head, architecture="transformer"))
            result.append(UnitID("mlp", layer, architecture="transformer"))
        return tuple(result)

    def tokenize(self, prompt: str) -> "torch.Tensor":
        import torch

        ids = self.tokenizer.encode(prompt, return_tensors="pt").squeeze(0)
        if (
            len(ids) > 0
            and hasattr(self.tokenizer, "bos_token_id")
            and self.tokenizer.bos_token_id is not None
            and ids[0].item() == self.tokenizer.bos_token_id
        ):
            ids = ids[1:]
        return ids.to(self.device)

    def decode(self, token_ids: "torch.Tensor") -> list[str]:
        return [self.tokenizer.decode([tid.item()]) for tid in token_ids]

    def run(
        self,
        inputs: object,
        masks: Mapping[UnitID, float] | None = None,
        interventions: Mapping[UnitID, Intervention] | None = None,
    ) -> dict:
        import torch

        if isinstance(inputs, str):
            token_ids = self.tokenize(inputs)
        else:
            token_ids = inputs

        if token_ids.dim() == 1:
            token_ids = token_ids.unsqueeze(0)

        token_ids = token_ids.to(self.device)

        hook_fns: list[tuple[str, object]] = []
        raw_cache: dict[str, object] = {}

        def make_cache_hook(name: str):
            def cache_hook(value: object, hook: object) -> object:
                raw_cache[name] = value
                return value
            return cache_hook

        if masks:
            for unit, mask_value in masks.items():
                if unit.kind == "head":
                    layer = unit.layer
                    head_idx = unit.index
                    hook_name = f"blocks.{layer}.attn.hook_z"

                    def make_head_mask(ln: int, hi: int, scale: float):
                        def head_mask_hook(value: object, hook: object) -> object:
                            value[:, :, hi, :] = value[:, :, hi, :] * scale
                            return value
                        return head_mask_hook

                    hook_fns.append((hook_name, make_head_mask(layer, head_idx, mask_value)))

                elif unit.kind == "mlp":
                    layer = unit.layer
                    hook_name = f"blocks.{layer}.hook_mlp_out"

                    def make_mlp_mask(scale: float):
                        def mlp_mask_hook(value: object, hook: object) -> object:
                            import torch as _torch
                            return value * scale
                        return mlp_mask_hook

                    hook_fns.append((hook_name, make_mlp_mask(mask_value)))

                elif unit.kind == "residual_pre":
                    layer = unit.layer
                    hook_name = f"blocks.{layer}.hook_resid_pre"

                    def make_resid_mask(scale: float):
                        def resid_mask_hook(value: object, hook: object) -> object:
                            import torch as _torch
                            return value * scale
                        return resid_mask_hook

                    hook_fns.append((hook_name, make_resid_mask(mask_value)))

        if interventions:
            for unit, intervention in interventions.items():
                if unit.kind == "head":
                    hook_name = f"blocks.{unit.layer}.attn.hook_z"
                elif unit.kind == "mlp":
                    hook_name = f"blocks.{unit.layer}.hook_mlp_out"
                else:
                    hook_name = f"blocks.{unit.layer}.hook_resid_pre"

                def make_intervention_hook(interv: Intervention):
                    def intervention_hook(value: object, hook: object) -> object:
                        return interv.apply(value)
                    return intervention_hook

                hook_fns.append((hook_name, make_intervention_hook(intervention)))


        with torch.no_grad():
            logits, cache_tl = self.model.run_with_cache(
                token_ids,
                fwd_hooks=hook_fns,
            )

        logits_squeezed = logits.squeeze(0)

        return {
            "logits": logits_squeezed,
            "loss": None,
            "cache": cache_tl,
        }

    def get_logit_diff(
        self,
        inputs: object,
        correct_token: str | int,
        incorrect_token: str | int,
        masks: Mapping[UnitID, float] | None = None,
        interventions: Mapping[UnitID, Intervention] | None = None,
    ) -> float:
        import torch

        def resolve_token(tok: str | int) -> int:
            if isinstance(tok, int):
                return tok
            ids = self.tokenizer.encode(tok, add_special_tokens=False)
            if len(ids) != 1:
                raise ValueError(
                    f"Token string {tok!r} encodes to {len(ids)} tokens; expected exactly 1."
                )
            return ids[0]

        correct_id = resolve_token(correct_token)
        incorrect_id = resolve_token(incorrect_token)

        out = self.run(inputs, masks=masks, interventions=interventions)
        logits = out["logits"]
        last_logits = logits[-1]
        return float(last_logits[correct_id].item() - last_logits[incorrect_id].item())

    def mean_activations(
        self,
        prompts: list[str],
        hook_names: list[str],
    ) -> dict[str, "torch.Tensor"]:
        import torch

        accum: dict[str, list] = {name: [] for name in hook_names}
        chunk_size = 100

        for i in range(0, len(prompts), chunk_size):
            batch = prompts[i : i + chunk_size]
            for prompt in batch:
                token_ids = self.tokenize(prompt).unsqueeze(0)
                with torch.no_grad():
                    _, cache = self.model.run_with_cache(token_ids)
                for name in hook_names:
                    if name in cache:
                        accum[name].append(cache[name].detach().cpu())

            if i + chunk_size < len(prompts):
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

        result: dict[str, torch.Tensor] = {}
        for name, tensors in accum.items():
            if tensors:
                result[name] = torch.stack(tensors).mean(dim=0)
        return result
