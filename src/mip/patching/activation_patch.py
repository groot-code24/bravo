from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from mip.core.circuit import Circuit
from mip.core.types import CircuitEdge, UnitID

if TYPE_CHECKING:
    import torch
    from mip.backend.model_backend import TransformerBackend
    from mip.tasks.task import Task


@dataclass(frozen=True)
class PatchResult:

    unit: UnitID
    position: int
    logit_diff_clean: float
    logit_diff_corrupted: float
    logit_diff_patched: float
    normalized_patch_score: float
    layer: int
    head: int | None


@dataclass
class PatchingResults:

    results: list[PatchResult]
    task_name: str
    model_name: str
    n_examples: int

    def top_components(self, n: int = 20) -> list[PatchResult]:
        return sorted(
            self.results,
            key=lambda r: abs(r.normalized_patch_score),
            reverse=True,
        )[:n]

    def by_layer(self) -> dict[int, list[PatchResult]]:
        out: dict[int, list[PatchResult]] = {}
        for r in self.results:
            out.setdefault(r.layer, []).append(r)
        return out

    def to_circuit(self, threshold: float = 0.1) -> Circuit:
        included = [
            r for r in self.results if abs(r.normalized_patch_score) >= threshold
        ]
        included_sorted = sorted(included, key=lambda r: (r.layer, r.head or 0))
        circuit = Circuit.from_nodes(r.unit for r in included_sorted)

        for i in range(len(included_sorted) - 1):
            a = included_sorted[i]
            b = included_sorted[i + 1]
            if b.layer > a.layer:
                edge = CircuitEdge(
                    source=a.unit,
                    target=b.unit,
                    weight=float(
                        (abs(a.normalized_patch_score) + abs(b.normalized_patch_score)) / 2
                    ),
                )
                circuit = circuit.with_edge(edge)

        return circuit

    def to_heatmap_data(self) -> dict:
        head_results = [r for r in self.results if r.unit.kind == "head"]
        mlp_results = [r for r in self.results if r.unit.kind == "mlp"]

        if head_results:
            layers = sorted(set(r.layer for r in head_results))
            heads = sorted(set(r.head for r in head_results if r.head is not None))
            score_map = {(r.layer, r.head): r.normalized_patch_score for r in head_results}
            values = [
                [score_map.get((layer, head), 0.0) for head in heads]
                for layer in layers
            ]
            max_abs = max((abs(v) for row in values for v in row), default=1.0)
            return {
                "layers": layers,
                "heads": heads,
                "values": values,
                "max_abs_score": max_abs,
                "component_type": "head",
            }
        elif mlp_results:
            layers = sorted(set(r.layer for r in mlp_results))
            score_map = {r.layer: r.normalized_patch_score for r in mlp_results}
            values = [[score_map.get(layer, 0.0)] for layer in layers]
            max_abs = max((abs(v) for row in values for v in row), default=1.0)
            return {
                "layers": layers,
                "heads": [0],
                "values": values,
                "max_abs_score": max_abs,
                "component_type": "mlp",
            }
        return {
            "layers": [],
            "heads": [],
            "values": [],
            "max_abs_score": 1.0,
            "component_type": "head",
        }


class ActivationPatcher:

    def __init__(self, backend: "TransformerBackend") -> None:
        self.backend = backend

    def patch_all_heads(
        self,
        task: "Task",
        position: int = -1,
        batch_size: int = 8,
    ) -> PatchingResults:
        import torch
        try:
            from tqdm import tqdm
            use_tqdm = True
        except ImportError:
            use_tqdm = False

        cfg = self.backend.model.cfg
        n_layers = cfg.n_layers
        n_heads = cfg.n_heads
        examples = task.evaluation_examples

        scores: dict[tuple[int, int], list[dict]] = {}
        for layer in range(n_layers):
            for head in range(n_heads):
                scores[(layer, head)] = []

        layer_iter = range(n_layers)
        if use_tqdm:
            layer_iter = tqdm(layer_iter, desc="Patching heads")

        for layer in layer_iter:
            if use_tqdm:
                layer_iter.set_description(f"Patching heads | Layer {layer}/{n_layers}")

            hook_name = f"blocks.{layer}.attn.hook_z"

            for i in range(0, len(examples), batch_size):
                batch = examples[i : i + batch_size]
                for example in batch:
                    with torch.no_grad():
                        token_clean = self.backend.tokenize(example.clean_prompt).unsqueeze(0)
                        _, cache_clean = self.backend.model.run_with_cache(token_clean)

                        token_corrupted = self.backend.tokenize(
                            example.corrupted_prompt
                        ).unsqueeze(0)
                        _, cache_corrupted = self.backend.model.run_with_cache(
                            token_corrupted
                        )

                    clean_z = cache_clean[hook_name].detach()
                    pos_idx = position if position >= 0 else clean_z.shape[1] - 1

                    def resolve_token_id(tok: str | int) -> int:
                        if isinstance(tok, int):
                            return tok
                        ids = self.backend.tokenizer.encode(tok, add_special_tokens=False)
                        return ids[0]

                    correct_id = resolve_token_id(example.correct_token)
                    incorrect_id = resolve_token_id(example.incorrect_token)

                    with torch.no_grad():
                        logits_clean, _ = self.backend.model.run_with_cache(token_clean)
                        logits_clean = logits_clean.squeeze(0)
                        diff_clean = float(
                            logits_clean[-1, correct_id].item()
                            - logits_clean[-1, incorrect_id].item()
                        )

                        logits_corrupted, _ = self.backend.model.run_with_cache(
                            token_corrupted
                        )
                        logits_corrupted = logits_corrupted.squeeze(0)
                        diff_corrupted = float(
                            logits_corrupted[-1, correct_id].item()
                            - logits_corrupted[-1, incorrect_id].item()
                        )

                    for head in range(n_heads):
                        captured_z = clean_z.clone()

                        def make_patch_hook(cz: "torch.Tensor", h: int, p: int):
                            def patch_hook(value: object, hook: object) -> object:
                                value[:, p, h, :] = cz[:, p, h, :]
                                return value
                            return patch_hook

                        with torch.no_grad():
                            logits_patched = self.backend.model.run_with_hooks(
                                token_corrupted,
                                fwd_hooks=[(hook_name, make_patch_hook(captured_z, head, pos_idx))],
                            )
                        logits_patched = logits_patched.squeeze(0)
                        diff_patched = float(
                            logits_patched[-1, correct_id].item()
                            - logits_patched[-1, incorrect_id].item()
                        )

                        denom = diff_clean - diff_corrupted
                        if abs(denom) > 1e-8:
                            norm_score = (diff_patched - diff_corrupted) / denom
                        else:
                            norm_score = 0.0

                        scores[(layer, head)].append({
                            "clean": diff_clean,
                            "corrupted": diff_corrupted,
                            "patched": diff_patched,
                            "norm": norm_score,
                        })

                if torch.cuda.is_available() and (i // batch_size) % 4 == 3:
                    torch.cuda.empty_cache()

        results: list[PatchResult] = []
        for layer in range(n_layers):
            for head in range(n_heads):
                data = scores[(layer, head)]
                if not data:
                    continue
                avg = lambda key: sum(d[key] for d in data) / len(data)
                results.append(PatchResult(
                    unit=UnitID("head", layer, head, architecture="transformer"),
                    position=position,
                    logit_diff_clean=avg("clean"),
                    logit_diff_corrupted=avg("corrupted"),
                    logit_diff_patched=avg("patched"),
                    normalized_patch_score=avg("norm"),
                    layer=layer,
                    head=head,
                ))

        return PatchingResults(
            results=results,
            task_name=task.name,
            model_name=str(getattr(self.backend.model, "cfg", {}).get("model_name", "unknown") if hasattr(self.backend.model.cfg, "get") else getattr(getattr(self.backend.model, "cfg", None), "model_name", "unknown")),
            n_examples=len(examples),
        )

    def patch_all_mlp(
        self,
        task: "Task",
        position: int = -1,
        batch_size: int = 8,
    ) -> PatchingResults:
        import torch
        try:
            from tqdm import tqdm
            use_tqdm = True
        except ImportError:
            use_tqdm = False

        cfg = self.backend.model.cfg
        n_layers = cfg.n_layers
        examples = task.evaluation_examples

        layer_scores: dict[int, list[dict]] = {layer: [] for layer in range(n_layers)}

        layer_iter = range(n_layers)
        if use_tqdm:
            layer_iter = tqdm(layer_iter, desc="Patching MLPs")

        for layer in layer_iter:
            hook_name = f"blocks.{layer}.hook_mlp_out"

            for i in range(0, len(examples), batch_size):
                batch = examples[i : i + batch_size]
                for example in batch:
                    with torch.no_grad():
                        token_clean = self.backend.tokenize(example.clean_prompt).unsqueeze(0)
                        _, cache_clean = self.backend.model.run_with_cache(token_clean)
                        token_corrupted = self.backend.tokenize(
                            example.corrupted_prompt
                        ).unsqueeze(0)

                    clean_mlp = cache_clean[hook_name].detach()
                    pos_idx = position if position >= 0 else clean_mlp.shape[1] - 1

                    def resolve_token_id(tok: str | int) -> int:
                        if isinstance(tok, int):
                            return tok
                        ids = self.backend.tokenizer.encode(tok, add_special_tokens=False)
                        return ids[0]

                    correct_id = resolve_token_id(example.correct_token)
                    incorrect_id = resolve_token_id(example.incorrect_token)

                    with torch.no_grad():
                        logits_clean, _ = self.backend.model.run_with_cache(token_clean)
                        logits_clean = logits_clean.squeeze(0)
                        diff_clean = float(
                            logits_clean[-1, correct_id].item()
                            - logits_clean[-1, incorrect_id].item()
                        )

                        logits_corrupted, _ = self.backend.model.run_with_cache(
                            token_corrupted
                        )
                        logits_corrupted = logits_corrupted.squeeze(0)
                        diff_corrupted = float(
                            logits_corrupted[-1, correct_id].item()
                            - logits_corrupted[-1, incorrect_id].item()
                        )

                    captured_mlp = clean_mlp.clone()

                    def make_mlp_patch_hook(cm: "torch.Tensor", p: int):
                        def mlp_patch_hook(value: object, hook: object) -> object:
                            value[:, p, :] = cm[:, p, :]
                            return value
                        return mlp_patch_hook

                    with torch.no_grad():
                        logits_patched = self.backend.model.run_with_hooks(
                            token_corrupted,
                            fwd_hooks=[(hook_name, make_mlp_patch_hook(captured_mlp, pos_idx))],
                        )
                    logits_patched = logits_patched.squeeze(0)
                    diff_patched = float(
                        logits_patched[-1, correct_id].item()
                        - logits_patched[-1, incorrect_id].item()
                    )

                    denom = diff_clean - diff_corrupted
                    norm_score = (
                        (diff_patched - diff_corrupted) / denom if abs(denom) > 1e-8 else 0.0
                    )
                    layer_scores[layer].append({
                        "clean": diff_clean,
                        "corrupted": diff_corrupted,
                        "patched": diff_patched,
                        "norm": norm_score,
                    })

        results: list[PatchResult] = []
        for layer in range(n_layers):
            data = layer_scores[layer]
            if not data:
                continue
            avg = lambda key: sum(d[key] for d in data) / len(data)
            results.append(PatchResult(
                unit=UnitID("mlp", layer, architecture="transformer"),
                position=position,
                logit_diff_clean=avg("clean"),
                logit_diff_corrupted=avg("corrupted"),
                logit_diff_patched=avg("patched"),
                normalized_patch_score=avg("norm"),
                layer=layer,
                head=None,
            ))

        cfg_name = getattr(getattr(self.backend.model, "cfg", None), "model_name", "unknown")
        return PatchingResults(
            results=results,
            task_name=task.name,
            model_name=str(cfg_name),
            n_examples=len(examples),
        )

    def patch_all_residual(
        self,
        task: "Task",
        position: int = -1,
        batch_size: int = 8,
    ) -> PatchingResults:
        import torch
        cfg = self.backend.model.cfg
        n_layers = cfg.n_layers
        examples = task.evaluation_examples
        layer_scores: dict[int, list[dict]] = {layer: [] for layer in range(n_layers)}

        for layer in range(n_layers):
            hook_name = f"blocks.{layer}.hook_resid_pre"
            for i in range(0, len(examples), batch_size):
                batch = examples[i : i + batch_size]
                for example in batch:
                    with torch.no_grad():
                        token_clean = self.backend.tokenize(example.clean_prompt).unsqueeze(0)
                        _, cache_clean = self.backend.model.run_with_cache(token_clean)
                        token_corrupted = self.backend.tokenize(
                            example.corrupted_prompt
                        ).unsqueeze(0)

                    clean_resid = cache_clean[hook_name].detach()
                    pos_idx = position if position >= 0 else clean_resid.shape[1] - 1

                    def resolve_token_id(tok: str | int) -> int:
                        if isinstance(tok, int):
                            return tok
                        ids = self.backend.tokenizer.encode(tok, add_special_tokens=False)
                        return ids[0]

                    correct_id = resolve_token_id(example.correct_token)
                    incorrect_id = resolve_token_id(example.incorrect_token)

                    with torch.no_grad():
                        logits_clean, _ = self.backend.model.run_with_cache(token_clean)
                        logits_clean = logits_clean.squeeze(0)
                        diff_clean = float(
                            logits_clean[-1, correct_id].item()
                            - logits_clean[-1, incorrect_id].item()
                        )
                        logits_corrupted, _ = self.backend.model.run_with_cache(token_corrupted)
                        logits_corrupted = logits_corrupted.squeeze(0)
                        diff_corrupted = float(
                            logits_corrupted[-1, correct_id].item()
                            - logits_corrupted[-1, incorrect_id].item()
                        )

                    captured = clean_resid.clone()

                    def make_resid_patch(cr: "torch.Tensor", p: int):
                        def resid_hook(value: object, hook: object) -> object:
                            value[:, p, :] = cr[:, p, :]
                            return value
                        return resid_hook

                    with torch.no_grad():
                        logits_patched = self.backend.model.run_with_hooks(
                            token_corrupted,
                            fwd_hooks=[(hook_name, make_resid_patch(captured, pos_idx))],
                        )
                    logits_patched = logits_patched.squeeze(0)
                    diff_patched = float(
                        logits_patched[-1, correct_id].item()
                        - logits_patched[-1, incorrect_id].item()
                    )
                    denom = diff_clean - diff_corrupted
                    norm_score = (
                        (diff_patched - diff_corrupted) / denom if abs(denom) > 1e-8 else 0.0
                    )
                    layer_scores[layer].append({
                        "clean": diff_clean,
                        "corrupted": diff_corrupted,
                        "patched": diff_patched,
                        "norm": norm_score,
                    })

        results: list[PatchResult] = []
        for layer in range(n_layers):
            data = layer_scores[layer]
            if not data:
                continue
            avg = lambda key: sum(d[key] for d in data) / len(data)
            results.append(PatchResult(
                unit=UnitID("residual_pre", layer, architecture="transformer"),
                position=position,
                logit_diff_clean=avg("clean"),
                logit_diff_corrupted=avg("corrupted"),
                logit_diff_patched=avg("patched"),
                normalized_patch_score=avg("norm"),
                layer=layer,
                head=None,
            ))

        cfg_name = getattr(getattr(self.backend.model, "cfg", None), "model_name", "unknown")
        return PatchingResults(
            results=results,
            task_name=task.name,
            model_name=str(cfg_name),
            n_examples=len(examples),
        )

    def path_patch(
        self,
        task: "Task",
        source_unit: UnitID,
        target_units: list[UnitID],
        position: int = -1,
    ) -> dict[UnitID, float]:
        import torch

        if len(target_units) > 20:
            target_units = target_units[:20]

        examples = task.evaluation_examples
        result_scores: dict[UnitID, list[float]] = {u: [] for u in target_units}

        def unit_hook_name(unit: UnitID) -> str:
            if unit.kind == "head":
                return f"blocks.{unit.layer}.attn.hook_z"
            if unit.kind == "mlp":
                return f"blocks.{unit.layer}.hook_mlp_out"
            return f"blocks.{unit.layer}.hook_resid_pre"

        source_hook = unit_hook_name(source_unit)

        for example in examples:
            with torch.no_grad():
                token_clean = self.backend.tokenize(example.clean_prompt).unsqueeze(0)
                _, cache_clean = self.backend.model.run_with_cache(token_clean)
                token_corrupted = self.backend.tokenize(
                    example.corrupted_prompt
                ).unsqueeze(0)
                _, cache_corrupted = self.backend.model.run_with_cache(token_corrupted)

            def resolve_token_id(tok: str | int) -> int:
                if isinstance(tok, int):
                    return tok
                ids = self.backend.tokenizer.encode(tok, add_special_tokens=False)
                return ids[0]

            correct_id = resolve_token_id(example.correct_token)
            incorrect_id = resolve_token_id(example.incorrect_token)

            with torch.no_grad():
                logits_clean = self.backend.model(token_clean)
                diff_clean = float(
                    logits_clean[0, -1, correct_id].item()
                    - logits_clean[0, -1, incorrect_id].item()
                )
                logits_corrupted = self.backend.model(token_corrupted)
                diff_corrupted = float(
                    logits_corrupted[0, -1, correct_id].item()
                    - logits_corrupted[0, -1, incorrect_id].item()
                )

            clean_source_act = cache_clean[source_hook].detach().clone()
            pos_idx = position if position >= 0 else clean_source_act.shape[1] - 1

            for target in target_units:
                def make_source_hook(cs: "torch.Tensor", p: int):
                    def sh(value: object, hook: object) -> object:
                        value[:, p, ...] = cs[:, p, ...]
                        return value
                    return sh

                hook_fns = [(source_hook, make_source_hook(clean_source_act, pos_idx))]

                with torch.no_grad():
                    logits_path = self.backend.model.run_with_hooks(
                        token_corrupted, fwd_hooks=hook_fns
                    )
                diff_path = float(
                    logits_path[0, -1, correct_id].item()
                    - logits_path[0, -1, incorrect_id].item()
                )
                denom = diff_clean - diff_corrupted
                norm = (diff_path - diff_corrupted) / denom if abs(denom) > 1e-8 else 0.0
                result_scores[target].append(norm)

        return {
            unit: sum(scores) / len(scores) if scores else 0.0
            for unit, scores in result_scores.items()
        }

    def causal_trace(
        self,
        task: "Task",
        position: int = -1,
        include_mlp: bool = True,
    ) -> "PatchingResults":
        head_results = self.patch_all_heads(task, position=position)
        all_results = list(head_results.results)

        if include_mlp:
            mlp_results = self.patch_all_mlp(task, position=position)
            all_results.extend(mlp_results.results)

        all_results.sort(key=lambda r: (r.layer, r.head if r.head is not None else 9999))

        cfg_name = getattr(getattr(self.backend.model, "cfg", None), "model_name", "unknown")
        return PatchingResults(
            results=all_results,
            task_name=task.name,
            model_name=str(cfg_name),
            n_examples=len(task.evaluation_examples),
        )
