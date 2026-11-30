"""Exact retrieval: score every item in the catalog and keep the best.

The score of an item is the sum of the log-probabilities of its codes and the end token, with
the decoder fed the item's own codes. Beam search ranks finished beams by the same sum (every
item has the same length, so length normalisation does not change the order), so this is the
top-K that beam search approximates. It costs one decoder pass per item per user.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from prism.models.vocab import EOS, PAD, SIDVocab

if TYPE_CHECKING:
    import torch
    from transformers import PreTrainedModel


def item_scores(
    model: PreTrainedModel,
    input_ids: torch.Tensor,
    sids: NDArray[np.int64],
    vocab: SIDVocab,
    chunk: int = 4096,
) -> torch.Tensor:
    """Scores of every item for one user, shape (items,). ``input_ids`` has shape (1, length)."""
    import torch

    device = next(model.parameters()).device
    ids = input_ids.to(device)
    mask = (ids != PAD).long()
    tokens = torch.tensor([vocab.item_tokens(s) for s in sids.tolist()], device=device)
    n = len(tokens)
    targets = torch.cat([tokens, torch.full((n, 1), EOS, device=device)], dim=1)
    decoder_in = torch.cat([torch.full((n, 1), PAD, device=device), tokens], dim=1)
    scores = torch.empty(n, device=device)
    with torch.inference_mode():
        hidden = model.get_encoder()(input_ids=ids, attention_mask=mask).last_hidden_state
        for start in range(0, n, chunk):
            end = min(start + chunk, n)
            size = end - start
            logits = model(
                encoder_outputs=(hidden.expand(size, -1, -1),),
                attention_mask=mask.expand(size, -1),
                decoder_input_ids=decoder_in[start:end],
            ).logits.float()
            logp = torch.log_softmax(logits, dim=-1)
            scores[start:end] = logp.gather(-1, targets[start:end, :, None]).squeeze(-1).sum(-1)
    return scores


def exact_topk(
    model: PreTrainedModel,
    requests: list[torch.Tensor],
    sids: NDArray[np.int64],
    vocab: SIDVocab,
    top_k: int,
) -> list[list[int]]:
    """Exact top ``top_k`` items for each request (each of shape (1, length))."""
    out = []
    for ids in requests:
        scores = item_scores(model, ids, sids, vocab)
        out.append(scores.topk(top_k).indices.tolist())
    return out
