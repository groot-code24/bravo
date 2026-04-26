from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from mip.core.types import UnitID


@dataclass
class TransformerLensAdapter:

    model: Any

    @classmethod
    def from_pretrained(cls, model_name: str, **kwargs: Any) -> "TransformerLensAdapter":
        try:
            from transformer_lens import HookedTransformer
        except ImportError as exc:
            raise RuntimeError("Install optional dependencies with `python -m pip install -e .[torch]`.") from exc
        return cls(HookedTransformer.from_pretrained(model_name, **kwargs))

    def make_backend(self, **kwargs: object) -> "TransformerBackend":
        from mip.backend.model_backend import TransformerBackend
        return TransformerBackend(self.model, self.model.tokenizer, **kwargs)
