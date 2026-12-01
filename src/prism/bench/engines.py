"""Engines: ways to turn a batch of user histories into ranked items.

Every engine takes token IDs on the CPU and returns item indices on the CPU, so the harness
times the same span for all of them: copy to the device, generate, map codes back to items.
Later phases add engines (shared KV, layer sharing, lower precision, vLLM) behind the same
interface.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

from prism.decode.beam import Catalog, generate
from prism.decode.shared import GraphedSearch, shared_beam_search
from prism.models.decoder import is_decoder_only
from prism.models.vocab import PAD

if TYPE_CHECKING:
    import torch
    from transformers import PreTrainedModel


class UnsupportedModel(ValueError):
    """The engine cannot run this kind of model (for example a decoder-only engine and a T5)."""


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


class SharedHistory:
    """Beam search with the history's KV cache stored once per request, not once per beam
    (``prism.decode.shared``), optionally captured as CUDA graphs. Decoder-only models;
    unconstrained, invalid IDs dropped."""

    def __init__(
        self, model: PreTrainedModel, catalog: Catalog, half: bool, name: str, graphs: bool = False
    ) -> None:
        if not is_decoder_only(model):
            raise UnsupportedModel(f"{name} needs a decoder-only model")
        self.model = model.eval()
        self.catalog = catalog
        self.half = half
        self.name = name
        # With ``graphs``, the whole search is one CUDA graph per batch shape (technique 3).
        self.graphed = GraphedSearch(model, catalog.vocab.levels, half) if graphs else None

    def retrieve(self, input_ids: torch.Tensor, beams: int, top_k: int) -> Retrieval:
        device = next(self.model.parameters()).device
        ids = input_ids.to(device)
        mask = (ids != PAD).long()
        if self.graphed is not None:
            codes, _ = self.graphed(ids, mask, beams)
        else:
            codes, _ = shared_beam_search(
                self.model, ids, mask, self.catalog.vocab.levels, beams, self.half
            )
        # Items on the GPU in one lookup; only the per-row de-duplication runs in Python.
        items = self.catalog.lookup_tensor(codes)  # [B, W], -1 where no item matches
        valid = int((items >= 0).sum())
        ranked = [list(dict.fromkeys(i for i in row if i >= 0))[:top_k] for row in items.tolist()]
        return Retrieval(ranked, valid, codes.shape[0] * codes.shape[1])


ENGINES: dict[str, Callable[[PreTrainedModel, Catalog], Engine]] = {
    "hf-generate-fp16": lambda model, catalog: HFGenerate(model, catalog, True, "hf-generate-fp16"),
    "hf-generate-fp32": lambda model, catalog: HFGenerate(
        model, catalog, False, "hf-generate-fp32"
    ),
    "prism-shared-fp16": lambda model, catalog: SharedHistory(
        model, catalog, True, "prism-shared-fp16"
    ),
    "prism-shared-fp32": lambda model, catalog: SharedHistory(
        model, catalog, False, "prism-shared-fp32"
    ),
    "prism-graph-fp16": lambda model, catalog: SharedHistory(
        model, catalog, True, "prism-graph-fp16", graphs=True
    ),
    "prism-graph-fp32": lambda model, catalog: SharedHistory(
        model, catalog, False, "prism-graph-fp32", graphs=True
    ),
}


def build_engine(name: str, model: PreTrainedModel, catalog: Catalog) -> Engine:
    if name not in ENGINES:
        raise ValueError(f"unknown engine {name}; known: {', '.join(ENGINES)}")
    engine: Engine = ENGINES[name](model, catalog)
    return engine
