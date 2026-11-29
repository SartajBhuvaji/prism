"""Collision handling and codebook statistics for semantic IDs."""

from __future__ import annotations

from collections import Counter
from typing import Any

import numpy as np
from numpy.typing import NDArray

IntArray = NDArray[np.int64]


def add_disambiguation(codes: IntArray) -> IntArray:
    """Append a last code that makes every semantic ID unique.

    Items that share all their codes get 0, 1, 2, ... in row order. Items with no collision get
    0, as in TIGER. The last code can exceed the codebook size when a group has more items than
    that; ``collision_stats`` reports the largest group.
    """
    seen: Counter[tuple[int, ...]] = Counter()
    extra = np.empty(len(codes), dtype=np.int64)
    for row, prefix in enumerate(map(tuple, codes.tolist())):
        extra[row] = seen[prefix]
        seen[prefix] += 1
    return np.concatenate([codes, extra[:, None]], axis=1)


def codebook_stats(codes: IntArray, codebook_size: int) -> list[dict[str, Any]]:
    """Per level: codes used, dead codes, and how evenly items spread over the used codes."""
    out = []
    for level in range(codes.shape[1]):
        counts = np.bincount(codes[:, level], minlength=codebook_size)
        used = int((counts > 0).sum())
        p = counts[counts > 0] / counts.sum()
        entropy = float(-(p * np.log2(p)).sum())
        out.append(
            {
                "level": level + 1,
                "used_codes": used,
                "dead_codes": codebook_size - used,
                "usage": round(used / codebook_size, 4),
                "perplexity": round(2.0**entropy, 2),
                "largest_code_share": round(float(np.max(counts)) / float(counts.sum()), 4),
            }
        )
    return out


def collision_stats(codes: IntArray) -> dict[str, Any]:
    """How many items share their full code tuple with another item, before disambiguation."""
    # np.unique over rows, not a Counter of tuples: a catalog of tens of millions of items would
    # need several GB of Python tuples.
    counts: NDArray[np.int64] = np.unique(np.asarray(codes), axis=0, return_counts=True)[1]
    colliding = int(counts[counts > 1].sum())
    return {
        "items": len(codes),
        "unique_ids": len(counts),
        "colliding_items": colliding,
        "collision_rate": round(colliding / len(codes), 4),
        "largest_group": int(np.max(counts)),
    }
