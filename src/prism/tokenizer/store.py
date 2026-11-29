"""Item embeddings on disk, in fixed-size float16 shards.

A catalog of tens of millions of items does not fit in memory as float32 (768 dims is about
3 KB per item), so embeddings are written and read one shard at a time. Writing resumes from the
last finished shard, which matters for runs that take hours.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable, Iterator, Sequence
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

SHARD_SIZE = 50_000


class EmbeddingStore:
    def __init__(self, directory: Path) -> None:
        self.directory = directory

    @property
    def shards(self) -> list[Path]:
        return sorted(self.directory.glob("shard_*.npy"))

    def __len__(self) -> int:
        return sum(np.load(p, mmap_mode="r").shape[0] for p in self.shards)

    def chunks(self) -> Iterator[NDArray[np.float32]]:
        for path in self.shards:
            yield np.load(path).astype(np.float32)

    def write(
        self,
        texts: Sequence[str],
        encode: Callable[[Sequence[str]], NDArray[np.float32]],
        meta: dict[str, object],
        shard_size: int = SHARD_SIZE,
        progress: Callable[[int, int], None] | None = None,
    ) -> None:
        """Encode ``texts`` into shards. Finished shards are kept if ``meta`` matches."""
        batches = (texts[start : start + shard_size] for start in range(0, len(texts), shard_size))
        self.write_batches(batches, len(texts), encode, meta, shard_size, progress)

    def write_batches(
        self,
        batches: Iterable[Sequence[str]],
        count: int,
        encode: Callable[[Sequence[str]], NDArray[np.float32]],
        meta: dict[str, object],
        shard_size: int = SHARD_SIZE,
        progress: Callable[[int, int], None] | None = None,
    ) -> None:
        """Like ``write``, for ``count`` texts that arrive one shard at a time, so a catalog of
        tens of millions of items never sits in memory. Every batch but the last must hold
        ``shard_size`` texts. Batches for finished shards are read but not encoded."""
        self.directory.mkdir(parents=True, exist_ok=True)
        meta_path = self.directory / "meta.json"
        meta = {**meta, "count": count, "shard_size": shard_size}
        if meta_path.exists() and json.loads(meta_path.read_text()) != meta:
            for path in self.shards:
                path.unlink()
        meta_path.write_text(json.dumps(meta, indent=2) + "\n")

        done = 0
        for number, batch in enumerate(batches):
            done += len(batch)
            if len(batch) != shard_size and done < count:
                raise ValueError(f"batch {number} has {len(batch)} texts, expected {shard_size}")
            path = self.directory / f"shard_{number:05d}.npy"
            if path.exists():
                continue
            vectors = encode(batch).astype(np.float16)
            partial = path.with_suffix(".part.npy")
            np.save(partial, vectors)
            partial.rename(path)
            if progress is not None:
                progress(done, count)
        if done != count:
            raise ValueError(f"expected {count} texts, got {done}")
