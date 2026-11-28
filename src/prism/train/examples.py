"""Training and evaluation examples for next-item generation.

Each example is the encoder input (the user token, then the semantic-ID tokens of up to
``max_history`` past items, then EOS) and the target (the next item's tokens, then EOS).

Training uses every next-item prediction inside each user's training part (all but the last two
items). Validation predicts the second-to-last item and test the last one, from the items before
them, following TIGER's leave-one-out protocol.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from prism.models.vocab import EOS, SIDVocab

MAX_HISTORY = 20


@dataclass(frozen=True)
class Example:
    user: str
    history: tuple[int, ...]  # item indices, oldest first
    target: int  # item index


def training_examples(
    sequences: Mapping[str, Sequence[int]], max_history: int = MAX_HISTORY
) -> list[Example]:
    out = []
    for user, items in sequences.items():
        train = items[:-2]
        for t in range(1, len(train)):
            out.append(Example(user, tuple(train[max(0, t - max_history) : t]), train[t]))
    return out


def evaluation_examples(
    sequences: Mapping[str, Sequence[int]], split: str, max_history: int = MAX_HISTORY
) -> list[Example]:
    if split not in ("valid", "test"):
        raise ValueError(f"split must be valid or test, not {split}")
    end = -2 if split == "valid" else -1
    return [
        Example(user, tuple(items[:end][-max_history:]), items[end])
        for user, items in sequences.items()
    ]


def encode(
    example: Example, sids: NDArray[np.int64], vocab: SIDVocab
) -> tuple[list[int], list[int]]:
    """Encoder input tokens and target tokens for one example."""
    source = [vocab.user_token(example.user)]
    for item in example.history:
        source.extend(vocab.item_tokens(sids[item].tolist()))
    source.append(EOS)
    target = [*vocab.item_tokens(sids[example.target].tolist()), EOS]
    return source, target
