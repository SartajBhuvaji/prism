"""Beam search over semantic IDs with Hugging Face ``generate``.

Unconstrained decoding is TIGER's setup: the model may generate code tuples that match no item,
and those are dropped afterwards. Constrained decoding restricts every step to prefixes of real
items through a trie, so every beam ends on a valid item.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray

from prism.models.vocab import EOS, PAD, SIDVocab

if TYPE_CHECKING:
    import torch
    from transformers import PreTrainedModel


class Catalog:
    """Maps generated token tuples back to items, and holds the trie of valid prefixes."""

    def __init__(self, sids: NDArray[np.int64], vocab: SIDVocab) -> None:
        self.vocab = vocab
        self.item_of: dict[tuple[int, ...], int] = {}
        self.children: dict[tuple[int, ...], list[int]] = {}
        for item, sid in enumerate(sids.tolist()):
            tokens = tuple(vocab.item_tokens(sid))
            self.item_of[tokens] = item
            for depth in range(len(tokens)):
                self.children.setdefault(tokens[:depth], []).append(tokens[depth])
        self.children = {k: sorted(set(v)) for k, v in self.children.items()}

    def lookup(self, tokens: Sequence[int]) -> int | None:
        return self.item_of.get(tuple(tokens))

    def prefix_allowed_tokens(self) -> Callable[[int, torch.Tensor], list[int]]:
        levels = self.vocab.levels

        def allowed(_batch_id: int, decoded: torch.Tensor) -> list[int]:
            prefix = tuple(decoded.tolist()[1:])  # drop the decoder start token
            if len(prefix) >= levels:
                return [EOS]
            return self.children.get(prefix, [EOS])

        return allowed


def generate(
    model: PreTrainedModel,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    catalog: Catalog,
    beams: int,
    top_k: int,
    constrained: bool = False,
    half: bool = True,
) -> tuple[list[list[int]], int, int]:
    """Top items per row, best first, plus the counts of valid and total generated sequences.

    On a GPU, ``half`` runs the model under float16 autocast; otherwise it runs in float32."""
    import torch

    kwargs: dict[str, Any] = {}
    if constrained:
        kwargs["prefix_allowed_tokens_fn"] = catalog.prefix_allowed_tokens()
    use_amp = half and input_ids.device.type == "cuda"
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
        out = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            num_beams=beams,
            num_return_sequences=beams,
            max_new_tokens=catalog.vocab.levels + 1,
            early_stopping=True,
            pad_token_id=PAD,
            eos_token_id=EOS,
            decoder_start_token_id=PAD,
            **kwargs,
        )
    sequences = out.view(input_ids.shape[0], beams, -1).tolist()
    ranked: list[list[int]] = []
    valid = 0
    for row in sequences:
        items: list[int] = []
        for seq in row:
            codes = seq[1 : 1 + catalog.vocab.levels]
            item = catalog.lookup(codes)
            if item is not None:
                valid += 1
                if item not in items:
                    items.append(item)
        ranked.append(items[:top_k])
    return ranked, valid, len(sequences) * beams
