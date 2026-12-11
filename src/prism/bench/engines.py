"""Engines: ways to turn a batch of user histories into ranked items.

Every engine takes token IDs on the CPU and returns item indices on the CPU, so the harness
times the same span for all of them: copy to the device, generate, map codes back to items.
Later phases add engines (shared KV, layer sharing, lower precision, vLLM) behind the same
interface.

Lower precision is a suffix on a shared-history engine's name: ``-w<format>`` for the blocks'
linear layers (``fp8``, ``int4``, ``nvfp4``) and ``-kv<format>`` for the KV cache (``fp8``,
``int4``), as in ``prism-shared-fp32-wint4-kvfp8``. On the fp32 and fp16 engines the formats are
simulated exactly (``prism.quant.simulate``), which measures their quality on any device. On the
bf16 engines (the model in bfloat16, no autocast) the weights run torchao's real kernels
(``prism.quant.kernels``, a CUDA GPU), which is what speed is measured on. The KV cache is
simulated on every engine: see docs/design/quantization.md.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

from prism.decode.beam import Catalog, generate
from prism.decode.shared import GraphedSearch, KVRound, shared_beam_search
from prism.models.decoder import is_decoder_only
from prism.models.vocab import PAD
from prism.quant.formats import KV_FORMATS, WEIGHT_FORMATS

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
    """Beam search with Hugging Face ``generate``. Unconstrained, invalid IDs dropped; or
    constrained to real items by a GPU logits processor (technique 1 on its own)."""

    def __init__(
        self,
        model: PreTrainedModel,
        catalog: Catalog,
        half: bool,
        name: str,
        constrained: bool = False,
    ) -> None:
        self.model = model.eval()
        self.catalog = catalog
        self.half = half
        self.name = name
        self.constrained = constrained

    def retrieve(self, input_ids: torch.Tensor, beams: int, top_k: int) -> Retrieval:
        device = next(self.model.parameters()).device
        ids = input_ids.to(device)
        ranked, valid, total = generate(
            self.model,
            ids,
            (ids != PAD).long(),
            self.catalog,
            beams,
            top_k,
            constrained=self.constrained,
            half=self.half,
        )
        return Retrieval(ranked, valid, total)


class SharedHistory:
    """Beam search with the history's KV cache stored once per request, not once per beam
    (``prism.decode.shared``; technique 2), optionally constrained to real items (technique 1)
    and captured as CUDA graphs (technique 3). Decoder-only models; invalid IDs dropped."""

    def __init__(
        self,
        model: PreTrainedModel,
        catalog: Catalog,
        half: bool,
        name: str,
        graphs: bool = False,
        constrained: bool = False,
        kv: KVRound | None = None,
    ) -> None:
        if not is_decoder_only(model):
            raise UnsupportedModel(f"{name} needs a decoder-only model")
        self.model = model.eval()
        self.kv = kv
        self.catalog = catalog
        self.half = half
        self.name = name
        device = next(model.parameters()).device
        self.constraint = catalog.prefix_mask(device) if constrained else None
        levels = catalog.vocab.levels
        self.graphed = (
            GraphedSearch(model, levels, half, constraint=self.constraint, kv=kv)
            if graphs
            else None
        )

    def retrieve(self, input_ids: torch.Tensor, beams: int, top_k: int) -> Retrieval:
        device = next(self.model.parameters()).device
        ids = input_ids.to(device)
        mask = (ids != PAD).long()
        if self.graphed is not None:
            codes, scores = self.graphed(ids, mask, beams)
        else:
            codes, scores = shared_beam_search(
                self.model,
                ids,
                mask,
                self.catalog.vocab.levels,
                beams,
                self.half,
                self.constraint,
                self.kv,
            )
        # Items on the GPU in one lookup; only the per-row de-duplication runs in Python. A beam
        # that found no valid continuation under the constraint scores -inf and counts as invalid.
        items = self.catalog.lookup_tensor(codes)  # [B, W], -1 where no item matches
        items = items.masked_fill(scores.isneginf(), -1)
        valid = int((items >= 0).sum())
        ranked = [list(dict.fromkeys(i for i in row if i >= 0))[:top_k] for row in items.tolist()]
        return Retrieval(ranked, valid, codes.shape[0] * codes.shape[1])


def _bf16(model: PreTrainedModel) -> PreTrainedModel:
    from prism.quant.kernels import bf16_copy

    return bf16_copy(model)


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
    # The model in bfloat16 without autocast: the base for torchao's quantized kernels.
    "prism-shared-bf16": lambda model, catalog: SharedHistory(
        _bf16(model), catalog, False, "prism-shared-bf16"
    ),
    "prism-graph-bf16": lambda model, catalog: SharedHistory(
        _bf16(model), catalog, False, "prism-graph-bf16", graphs=True
    ),
    # Constrained to real items (technique 1): alone on generate, then with the others.
    "hf-generate-constrained-fp16": lambda model, catalog: HFGenerate(
        model, catalog, True, "hf-generate-constrained-fp16", constrained=True
    ),
    "hf-generate-constrained-fp32": lambda model, catalog: HFGenerate(
        model, catalog, False, "hf-generate-constrained-fp32", constrained=True
    ),
    "prism-shared-constrained-fp16": lambda model, catalog: SharedHistory(
        model, catalog, True, "prism-shared-constrained-fp16", constrained=True
    ),
    "prism-graph-constrained-fp16": lambda model, catalog: SharedHistory(
        model, catalog, True, "prism-graph-constrained-fp16", graphs=True, constrained=True
    ),
}


_PRECISION = re.compile(
    rf"(?P<base>.+?)(?:-w(?P<weights>{'|'.join(WEIGHT_FORMATS)}))?"
    rf"(?:-kv(?P<kv>{'|'.join(KV_FORMATS)}))?"
)


def build_engine(name: str, model: PreTrainedModel, catalog: Catalog) -> Engine:
    if name in ENGINES:
        engine: Engine = ENGINES[name](model, catalog)
        return engine
    match = _PRECISION.fullmatch(name)
    base = match["base"] if match else name
    if not match or base not in ENGINES or not base.startswith("prism-"):
        raise ValueError(
            f"unknown engine {name}; known: {', '.join(ENGINES)}, and the prism- ones with "
            f"-w<{'|'.join(WEIGHT_FORMATS)}> and/or -kv<{'|'.join(KV_FORMATS)}>"
        )
    built = ENGINES[base](model, catalog)
    if not isinstance(built, SharedHistory):  # every prism- engine is; keeps mypy and us honest
        raise ValueError(f"{base} cannot take a lower precision")
    native = base.endswith("-bf16")  # the bf16 engines run real kernels
    if match["weights"] and native:
        from prism.quant.kernels import quantize

        model = quantize(model, match["weights"])
    elif match["weights"]:
        from prism.quant.simulate import simulate

        model = simulate(model, match["weights"])
    elif native:
        model = built.model  # already a bfloat16 copy
    kv = KV_FORMATS[match["kv"]] if match["kv"] else None
    return SharedHistory(
        model,
        catalog,
        built.half,
        name,
        graphs=built.graphed is not None,
        constrained=built.constraint is not None,
        kv=kv,
    )
