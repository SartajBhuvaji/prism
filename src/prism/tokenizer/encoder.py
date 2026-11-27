"""Content encoder: a fixed sentence-embedding model, pinned to a revision.

Needs the ``embed`` extra (torch and transformers). The import happens on first use, so the rest
of the tokenizer works without them.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

MODEL = "BAAI/bge-base-en-v1.5"
REVISION = "a5beb1e3e68b9ab74eb54cfd186867f64f240e1a"
MAX_LENGTH = 512


@dataclass
class Encoder:
    """BGE-style encoder: the [CLS] hidden state, L2-normalised."""

    model: str = MODEL
    revision: str = REVISION
    max_length: int = MAX_LENGTH
    batch_size: int = 64
    device: str | None = None

    def __post_init__(self) -> None:
        self._loaded: tuple[Any, Any, Any] | None = None

    def _load(self) -> tuple[Any, Any, Any]:
        if self._loaded is None:
            import torch
            from transformers import AutoModel, AutoTokenizer

            device = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
            tokenizer = AutoTokenizer.from_pretrained(self.model, revision=self.revision)
            model = AutoModel.from_pretrained(self.model, revision=self.revision)
            dtype = torch.float16 if device == "cuda" else torch.float32
            model = model.to(device=device, dtype=dtype).eval()
            self._loaded = (torch, tokenizer, model)
        return self._loaded

    def encode(self, texts: Sequence[str]) -> NDArray[np.float32]:
        torch, tokenizer, model = self._load()
        out = np.empty((len(texts), model.config.hidden_size), dtype=np.float32)
        # Longest first keeps padding low within a batch; rows go back to input order.
        order = sorted(range(len(texts)), key=lambda i: -len(texts[i]))
        with torch.inference_mode():
            for start in range(0, len(texts), self.batch_size):
                rows = order[start : start + self.batch_size]
                batch = tokenizer(
                    [texts[i] for i in rows],
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors="pt",
                ).to(model.device)
                cls = model(**batch).last_hidden_state[:, 0].float()
                out[rows] = torch.nn.functional.normalize(cls, dim=-1).cpu().numpy()
        return out
