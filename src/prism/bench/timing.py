"""Latency, throughput and memory, measured the same way for every engine.

A request is one user's history. The timed span runs from a padded batch of token IDs on the CPU
to item indices on the CPU, with the device synchronised before each clock read. Each request in
a batch is charged the batch's latency. Warm-up batches run first and are not timed.

Because a batch's requests share one time, percentiles over requests are percentiles over
batches: with 2,000 requests at batch size 32, P99 is set by the slowest one or two of 63
batches. Each setting records how many batches lie beyond its P99, and P99 is left out (None)
when fewer than ``min_tail`` do. ``min_batches`` times more batches, cycling through the
requests, when P99 is wanted at a larger batch size.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import numpy as np

from prism.models.vocab import PAD

if TYPE_CHECKING:
    import torch

    from prism.bench.engines import Engine


def collate(rows: Sequence[Sequence[int]]) -> torch.Tensor:
    import torch

    width = max(len(r) for r in rows)
    return torch.tensor([list(r) + [PAD] * (width - len(r)) for r in rows])


def _cycle(requests: Sequence[Sequence[int]], n: int) -> list[Sequence[int]]:
    return [requests[i % len(requests)] for i in range(n)]


def _sync() -> None:
    import torch

    if torch.cuda.is_available():
        torch.cuda.synchronize()


def measure(
    engine: Engine,
    requests: Sequence[Sequence[int]],
    beams: int,
    top_k: int,
    batch_size: int,
    warmup: int,
    min_batches: int = 0,
    min_tail: int = 10,
) -> dict[str, Any]:
    import torch

    # At least one full batch, so a batch size above the request count times what it says.
    timed = _cycle(requests, max(len(requests), batch_size, min_batches * batch_size))
    batches = [collate(timed[i : i + batch_size]) for i in range(0, len(timed), batch_size)]
    for offset in range(0, warmup, batch_size):
        engine.retrieve(collate(_cycle(requests, min(batch_size, warmup - offset))), beams, top_k)
    _sync()
    cuda = torch.cuda.is_available()
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    latencies: list[float] = []
    begin = time.perf_counter()
    for batch in batches:
        _sync()
        start = time.perf_counter()
        engine.retrieve(batch, beams, top_k)
        _sync()
        latencies += [time.perf_counter() - start] * len(batch)
    elapsed = time.perf_counter() - begin
    ms = np.array(latencies) * 1000
    tail = len(batches) // 100
    return {
        "batch_size": batch_size,
        "requests": len(timed),
        "batches": len(batches),
        "warmup": warmup,
        "p50_ms": round(float(np.percentile(ms, 50)), 2),
        "p99_ms": round(float(np.percentile(ms, 99)), 2) if tail >= min_tail else None,
        "p99_tail_batches": tail,
        "mean_ms": round(float(ms.mean()), 2),
        "requests_per_second": round(len(timed) / elapsed, 1),
        "peak_memory_mb": round(torch.cuda.max_memory_allocated() / 2**20) if cuda else None,
    }


def largest_batch(
    engine: Engine, requests: Sequence[Sequence[int]], beams: int, top_k: int, cap: int
) -> int:
    """The largest power of two up to ``cap`` that runs without running out of memory."""
    import torch

    best, size = 1, 1
    while size <= cap:
        try:
            engine.retrieve(collate(_cycle(requests, size)), beams, top_k)
        except torch.OutOfMemoryError:
            torch.cuda.empty_cache()
            break
        best, size = size, size * 2
    return best
