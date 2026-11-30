"""Ranking metrics for next-item retrieval with one relevant item per user.

``ranked`` holds each user's retrieved items, best first. Invalid generations are dropped before
ranking, so a list can be shorter than ``k``.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray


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


def topk_overlap(
    ranked: Sequence[Sequence[int]], reference: Sequence[Sequence[int]], k: int
) -> float:
    """Mean over users of the share of the reference's top ``k`` that ``ranked`` also has in its
    top ``k``. A reference list can be shorter than ``k`` when invalid IDs were dropped; a user
    whose reference list is empty counts as full agreement only if ``ranked`` is empty too."""
    if len(ranked) != len(reference):
        raise ValueError("ranked and reference must have the same length")
    if not ranked:
        return 0.0
    total = 0.0
    for a, b in zip(ranked, reference, strict=True):
        ref = set(b[:k])
        if ref:
            total += len(set(a[:k]) & ref) / len(ref)
        else:
            total += 1.0 if not a[:k] else 0.0
    return total / len(ranked)


def revenue_weighted_recall(
    ranked: Sequence[Sequence[int]],
    targets: Sequence[int],
    bids: Sequence[float] | NDArray[np.float64],
    k: int,
) -> float:
    """Recall@k with each user weighted by the bid of their target item."""
    if len(ranked) != len(targets):
        raise ValueError("ranked and targets must have the same length")
    hit = sum(bids[t] for items, t in zip(ranked, targets, strict=True) if t in items[:k])
    return float(hit / sum(bids[t] for t in targets))
