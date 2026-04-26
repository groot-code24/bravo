from __future__ import annotations

import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch
    from mip.backend.model_backend import TransformerBackend


@dataclass
class SAEConfig:

    d_model: int
    d_sae: int
    hook_name: str
    model_name: str
    dtype: str = "float32"


@dataclass(frozen=True)
class SAEFeature:

    index: int
    activation: float
    top_tokens: list[str]
    description: str
    is_dead: bool


@dataclass
class SAEAnalysisResult:

    hook_name: str
    active_features: list[SAEFeature]
    prompt: str
    reconstruction_loss: float
    l0_sparsity: float

    def top_features(self, n: int = 10) -> list[SAEFeature]:
        return sorted(
            self.active_features, key=lambda f: f.activation, reverse=True
        )[:n]


try:
    import torch
    import torch.nn as nn

    class SparseAutoencoder(nn.Module):

        def __init__(self, config: SAEConfig) -> None:
            super().__init__()
            self.config = config
            self.W_enc = nn.Linear(config.d_model, config.d_sae)
            self.W_dec = nn.Linear(config.d_sae, config.d_model, bias=False)
            self.b_enc = nn.Parameter(torch.zeros(config.d_sae))

        def forward(
            self, x: "torch.Tensor"
        ) -> tuple["torch.Tensor", "torch.Tensor"]:
            z = torch.relu(self.W_enc(x) + self.b_enc)
            x_hat = self.W_dec(z)
            return z, x_hat

        def _normalize_decoder(self) -> None:
            with torch.no_grad():
                norms = self.W_dec.weight.data.norm(dim=0, keepdim=True).clamp(min=1e-8)
                self.W_dec.weight.data = self.W_dec.weight.data / norms

        @classmethod
        def from_pretrained(
            cls, model_name: str, hook_name: str
        ) -> "SparseAutoencoder":
            safe_hook = hook_name.replace(".", "_").replace("/", "_")
            safe_model = model_name.replace("/", "_")
            local_path = (
                Path.home()
                / ".mip_cache"
                / "saes"
                / safe_model
                / f"{safe_hook}.pt"
            )
            if local_path.exists():
                state = torch.load(str(local_path), map_location="cpu", weights_only=True)
                d_model = state["W_enc.weight"].shape[1]
                d_sae = state["W_enc.weight"].shape[0]
                config = SAEConfig(
                    d_model=d_model,
                    d_sae=d_sae,
                    hook_name=hook_name,
                    model_name=model_name,
                )
                sae = cls(config)
                sae.load_state_dict(state)
                return sae

            if "gpt2" in model_name.lower():
                try:
                    from huggingface_hub import hf_hub_download
                    path = hf_hub_download(
                        repo_id="EleutherAI/sae-suite",
                        filename=f"{safe_model}/{safe_hook}.pt",
                    )
                    state = torch.load(path, map_location="cpu", weights_only=True)
                    d_model = state["W_enc.weight"].shape[1]
                    d_sae = state["W_enc.weight"].shape[0]
                    config = SAEConfig(
                        d_model=d_model,
                        d_sae=d_sae,
                        hook_name=hook_name,
                        model_name=model_name,
                    )
                    sae = cls(config)
                    sae.load_state_dict(state)
                    return sae
                except Exception:
                    pass

            raise FileNotFoundError(
                f"No pre-trained SAE found for {model_name} at {hook_name}. "
                "Train one with SparseAutoencoder.train_on_model() or download from "
                "https://github.com/EleutherAI/sae-suite"
            )

        def analyse_activation(
            self,
            activation: "torch.Tensor",
            tokenizer: object,
            top_k_tokens: int = 5,
        ) -> SAEAnalysisResult:
            with torch.no_grad():
                z, x_hat = self.forward(activation.float())
                recon_loss = float(
                    torch.nn.functional.mse_loss(x_hat, activation.float()).item()
                )
                active_mask = z > 0
                l0 = float(active_mask.float().sum().item())
                active_indices = active_mask.nonzero(as_tuple=True)[0].tolist()

                features = []
                for idx in active_indices:
                    feat_activation = float(z[idx].item())
                    decoder_col = self.W_dec.weight.data[:, idx]
                    _, top_vocab = torch.topk(decoder_col, top_k_tokens)
                    top_toks = [
                        tokenizer.decode([tok_id.item()]) for tok_id in top_vocab
                    ]
                    features.append(SAEFeature(
                        index=int(idx),
                        activation=feat_activation,
                        top_tokens=top_toks,
                        description=f"Feature {idx}: activates on {top_toks[0] if top_toks else '?'}",
                        is_dead=False,
                    ))

            return SAEAnalysisResult(
                hook_name=self.config.hook_name,
                active_features=features,
                prompt="",
                reconstruction_loss=recon_loss,
                l0_sparsity=l0,
            )

except ImportError:
    class SparseAutoencoder:

        def __init__(self, config: SAEConfig) -> None:
            raise RuntimeError("Install torch to use SparseAutoencoder.")


class SAETrainer:

    def train(
        self,
        backend: "TransformerBackend",
        hook_name: str,
        training_texts: list[str],
        n_steps: int = 50_000,
        l1_coefficient: float = 8e-5,
        lr: float = 2e-4,
        batch_size: int = 4096,
        save_path: str | None = None,
    ) -> "SparseAutoencoder":
        import torch
        import torch.nn as nn

        cfg = backend.model.cfg
        d_model = cfg.d_model
        d_sae = d_model * 4

        config = SAEConfig(
            d_model=d_model,
            d_sae=d_sae,
            hook_name=hook_name,
            model_name=str(getattr(getattr(backend.model, "cfg", None), "model_name", "unknown")),
        )
        sae = SparseAutoencoder(config).to(backend.device)
        optimizer = torch.optim.Adam(sae.parameters(), lr=lr, betas=(0.9, 0.999))

        activation_buffer: list["torch.Tensor"] = []
        step = 0

        for text_idx, text in enumerate(training_texts):
            if step >= n_steps:
                break
            token_ids = backend.tokenize(text).unsqueeze(0)
            with torch.no_grad():
                _, cache = backend.model.run_with_cache(token_ids)
                if hook_name in cache:
                    acts = cache[hook_name].squeeze(0).detach()
                    activation_buffer.append(acts)

            while len(activation_buffer) >= 2:
                batch = torch.cat(activation_buffer[:2], dim=0)
                activation_buffer = activation_buffer[2:]

                if batch.shape[0] < batch_size:
                    continue

                batch = batch[:batch_size].to(backend.device)
                z, x_hat = sae(batch)
                mse_loss = nn.functional.mse_loss(x_hat, batch)
                l1_loss = l1_coefficient * z.abs().mean()
                loss = mse_loss + l1_loss

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                if step % 100 == 0:
                    sae._normalize_decoder()

                if step % 1000 == 0:
                    print(f"Step {step}/{n_steps} | Loss: {loss.item():.6f}")

                step += 1
                if step >= n_steps:
                    break

        if save_path:
            torch.save(sae.state_dict(), save_path)

        return sae
