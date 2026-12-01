"""Beam search over semantic IDs with Hugging Face ``generate``.

Unconstrained decoding is TIGER's setup: the model may generate code tuples that match no item,
and those are dropped afterwards. Constrained decoding restricts every step to prefixes of real
items through the catalog's trie, held as tensors on the GPU (``prism.decode.constrain``), so every
beam ends on a valid item.

Works for the T5 encoder-decoder and the decoder-only generator. A decoder-only model continues
its prompt, so prompts are moved to the right end of each row (left padding) and the generated
codes are read after the prompt; T5 output starts with the decoder start token instead.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray

from prism.models.decoder import is_decoder_only
from prism.models.vocab import EOS, PAD, SIDVocab

if TYPE_CHECKING:
    import torch
    from transformers import PreTrainedModel

    from prism.decode.constrain import PrefixMask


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
        self._tables: dict[Any, tuple[torch.Tensor, torch.Tensor]] = {}
        self._masks: dict[torch.device | str, PrefixMask] = {}

    def lookup(self, tokens: Sequence[int]) -> int | None:
        return self.item_of.get(tuple(tokens))

    def prefix_mask(self, device: torch.device | str) -> PrefixMask:
        """The trie as tensors on ``device`` for constrained decoding, built once per device."""
        from prism.decode.constrain import PrefixMask

        if device not in self._masks:
            self._masks[device] = PrefixMask(self, device)
        return self._masks[device]

    def lookup_tensor(self, tokens: torch.Tensor) -> torch.Tensor:
        """Items for generated token tuples ``[..., levels]`` on any device, -1 where none
        matches. One ``searchsorted`` over the catalog's packed codes, no Python loop."""
        import torch

        levels, size = self.vocab.levels, self.vocab.codebook_size
        table = self._tables.get(tokens.device)
        if table is None:
            keys = torch.tensor(list(self.item_of), dtype=torch.long, device=tokens.device)
            items = torch.tensor(
                list(self.item_of.values()), dtype=torch.long, device=tokens.device
            )
            packed = self._pack(keys)
            order = packed.argsort()
            table = self._tables[tokens.device] = (packed[order], items[order])
        packed_keys, items = table
        offsets = self.vocab.code_offset + size * torch.arange(levels, device=tokens.device)
        codes = tokens.long() - offsets
        known = ((codes >= 0) & (codes < size)).all(-1)
        packed = self._pack(tokens.long())
        at = torch.searchsorted(packed_keys, packed).clamp(max=len(packed_keys) - 1)
        found = known & (packed_keys[at] == packed)
        return torch.where(found, items[at], -1)

    def _pack(self, tokens: torch.Tensor) -> torch.Tensor:
        """One integer per token tuple: the codes as digits in base ``codebook_size``."""
        import torch

        levels, size = self.vocab.levels, self.vocab.codebook_size
        offsets = self.vocab.code_offset + size * torch.arange(levels, device=tokens.device)
        codes = (tokens - offsets).clamp(0, size - 1)
        weights = size ** torch.arange(levels - 1, -1, -1, device=tokens.device)
        return (codes * weights).sum(-1)

    def prefix_allowed_tokens(self, skip: int = 1) -> Callable[[int, torch.Tensor], list[int]]:
        """``skip`` is the number of tokens before the first code: the decoder start token for
        T5, the prompt for a decoder-only model."""
        levels = self.vocab.levels

        def allowed(_batch_id: int, decoded: torch.Tensor) -> list[int]:
            prefix = tuple(decoded.tolist()[skip:])
            if len(prefix) >= levels:
                return [EOS]
            return self.children.get(prefix, [EOS])

        return allowed


def left_align(
    input_ids: torch.Tensor, attention_mask: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Move each row's tokens to the right end, keeping their order: padding goes first."""
    import torch

    order = torch.sort(attention_mask, dim=1, stable=True).indices
    return input_ids.gather(1, order), attention_mask.gather(1, order)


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
    if is_decoder_only(model):
        input_ids, attention_mask = left_align(input_ids, attention_mask)
        skip = input_ids.shape[1]
    else:
        kwargs["decoder_start_token_id"] = PAD
        skip = 1
    if constrained:
        from transformers import LogitsProcessorList

        from prism.decode.constrain import ConstrainedLogitsProcessor

        processor = ConstrainedLogitsProcessor(catalog.prefix_mask(input_ids.device), skip)
        kwargs["logits_processor"] = LogitsProcessorList([processor])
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
            **kwargs,
        )
    sequences = out.view(input_ids.shape[0], beams, -1).tolist()
    ranked: list[list[int]] = []
    valid = 0
    for row in sequences:
        items: list[int] = []
        for seq in row:
            codes = seq[skip : skip + catalog.vocab.levels]
            item = catalog.lookup(codes)
            if item is not None:
                valid += 1
                if item not in items:
                    items.append(item)
        ranked.append(items[:top_k])
    return ranked, valid, len(sequences) * beams
