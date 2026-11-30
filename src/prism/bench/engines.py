"""Engines: ways to turn a batch of user histories into ranked items.

Every engine takes token IDs on the CPU and returns item indices on the CPU, so the harness
times the same span for all of them: copy to the device, generate, map codes back to items.
Later phases add engines (shared KV, layer sharing, lower precision, vLLM) behind the same
interface.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

from prism.decode.beam import Catalog, generate
from prism.models.vocab import PAD

if TYPE_CHECKING:
    import torch
    from transformers import PreTrainedModel


@dataclass
class Retrieval:
    ranked: list[list[int]]
    valid: int
    total: int


class Engine(Protocol):
    name: str

    def retrieve(self, input_ids: torch.Tensor, beams: int, top_k: int) -> Retrieval: ...


class HFGenerate:
    """Plain beam search with Hugging Face ``generate``, unconstrained, invalid IDs dropped."""

    def __init__(self, model: PreTrainedModel, catalog: Catalog, half: bool, name: str) -> None:
        self.model = model.eval()
        self.catalog = catalog
        self.half = half
        self.name = name

    def retrieve(self, input_ids: torch.Tensor, beams: int, top_k: int) -> Retrieval:
        device = next(self.model.parameters()).device
        ids = input_ids.to(device)
        ranked, valid, total = generate(
            self.model, ids, (ids != PAD).long(), self.catalog, beams, top_k, half=self.half
        )
        return Retrieval(ranked, valid, total)


ENGINES = {
    "hf-generate-fp16": lambda model, catalog: HFGenerate(model, catalog, True, "hf-generate-fp16"),
    "hf-generate-fp32": lambda model, catalog: HFGenerate(
        model, catalog, False, "hf-generate-fp32"
    ),
}


def build_engine(name: str, model: PreTrainedModel, catalog: Catalog) -> Engine:
    if name not in ENGINES:
        raise ValueError(f"unknown engine {name}; known: {', '.join(ENGINES)}")
    engine: Engine = ENGINES[name](model, catalog)
    return engine
