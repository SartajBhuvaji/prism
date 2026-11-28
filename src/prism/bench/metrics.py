"""Ranking metrics for next-item retrieval with one relevant item per user.

``ranked`` holds each user's retrieved items, best first. Invalid generations are dropped before
ranking, so a list can be shorter than ``k``.
"""

from __future__ import annotations

import math
from collections.abc import Sequence


def recall_at_k(ranked: Sequence[Sequence[int]], targets: Sequence[int], k: int) -> float:
    if len(ranked) != len(targets):
        raise ValueError("ranked and targets must have the same length")
    hits = sum(1 for items, target in zip(ranked, targets, strict=True) if target in items[:k])
    return hits / len(targets)


def ndcg_at_k(ranked: Sequence[Sequence[int]], targets: Sequence[int], k: int) -> float:
    """With a single relevant item, NDCG is 1 / log2(rank + 1) at its 1-based rank, else 0."""
    if len(ranked) != len(targets):
        raise ValueError("ranked and targets must have the same length")
    total = 0.0
    for items, target in zip(ranked, targets, strict=True):
        top = list(items[:k])
        if target in top:
            total += 1.0 / math.log2(top.index(target) + 2)
    return total / len(targets)
