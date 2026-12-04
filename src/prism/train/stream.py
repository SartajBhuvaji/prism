"""Training batches built on the fly from flat sequence arrays, for datasets too large to hold
every example as Python objects (the pretraining data has about 75 million).

An example is a sequence and a cut point inside its training part: the history is up to
``max_history`` items before the cut and the target is the item at it, as in
``prism.train.examples.training_examples``. Rows are laid out as ``encode`` lays out a
decoder-only example: the user token, the history's codes, EOS, then the target's codes and EOS,
padded on the right; only the target and its EOS are labelled.
"""

from __future__ import annotations

import queue
import threading
from collections.abc import Generator
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from prism.models.vocab import EOS, PAD, SIDVocab
from prism.train.examples import MAX_HISTORY

if TYPE_CHECKING:
    from prism.data.amazon2023_5core import Sequences

Batch = tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.int64]]


class SequenceExamples:
    def __init__(self, data: Sequences, vocab: SIDVocab, max_history: int = MAX_HISTORY) -> None:
        if data.sids.shape[1] != vocab.levels:
            raise ValueError(f"{data.sids.shape[1]} codes per item, vocabulary has {vocab.levels}")
        self.data = data
        self.vocab = vocab
        self.max_history = max_history
        levels = np.arange(vocab.levels)
        self.item_tokens = (
            vocab.code_offset + levels * vocab.codebook_size + data.sids.astype(np.int64)
        )
        lengths = np.diff(data.offsets)
        # Each sequence's training part is all but its last two items; every item in it after
        # the first is one target.
        per_sequence = np.maximum(lengths - 3, 0)
        self.first_example = np.r_[0, np.cumsum(per_sequence)]

    def __len__(self) -> int:
        return int(self.first_example[-1])

    def history_lengths(self, examples: NDArray[np.int64]) -> NDArray[np.int64]:
        seq = np.searchsorted(self.first_example, examples, side="right") - 1
        lengths: NDArray[np.int64] = np.minimum(
            examples - self.first_example[seq] + 1, self.max_history
        )
        return lengths

    def batch(self, examples: NDArray[np.int64]) -> Batch:
        """Input IDs, attention mask and labels for the given example indices."""
        seq = np.searchsorted(self.first_example, examples, side="right") - 1
        cut = examples - self.first_example[seq] + 1  # target's position in its sequence
        return self._rows(seq, cut)

    def _rows(self, seq: NDArray[np.int64], cut: NDArray[np.int64]) -> Batch:
        levels, h_max = self.vocab.levels, self.max_history
        start = np.maximum(cut - h_max, 0)
        hist = cut - start
        base = self.data.offsets[seq]
        longest = int(np.max(hist))
        width = 1 + longest * levels + 1 + levels + 1
        rows = len(seq)
        ids = np.full((rows, width), PAD, dtype=np.int64)
        labels = np.full((rows, width), -100, dtype=np.int64)
        ids[:, 0] = self.vocab.user_offset + self.data.user_bucket[seq].astype(np.int64)
        row_index = np.arange(rows)[:, None]
        level_index = np.arange(levels)[None, :]
        for j in range(longest):
            has = j < hist
            items = self.data.items[base[has] + start[has] + j]
            ids[row_index[has], 1 + j * levels + level_index] = self.item_tokens[items]
        eos = 1 + hist * levels
        ids[np.arange(rows), eos] = EOS
        target = self.item_tokens[self.data.items[base + cut]]
        cols = (eos + 1)[:, None] + level_index
        ids[row_index, cols] = target
        labels[row_index, cols] = target
        ids[np.arange(rows), eos + levels + 1] = EOS
        labels[np.arange(rows), eos + levels + 1] = EOS
        mask = (np.arange(width)[None, :] <= (eos + levels + 1)[:, None]).astype(np.int64)
        return ids, mask, labels

    def evaluation(
        self, split: str, sequences: NDArray[np.int64]
    ) -> tuple[list[list[int]], list[int]]:
        """Prompts (user token, history codes, EOS) and target items for the validation or test
        item of the given sequences, as ``evaluation_examples`` and ``encode`` build them."""
        if split not in ("valid", "test"):
            raise ValueError(f"split must be valid or test, not {split}")
        lengths = np.diff(self.data.offsets)[sequences]
        cut = lengths - (2 if split == "valid" else 1)
        ids, mask, _ = self._rows(sequences.astype(np.int64), cut.astype(np.int64))
        prompts, targets = [], []
        for r, s in enumerate(sequences):
            n = int(mask[r].sum()) - self.vocab.levels - 1  # drop the target and its EOS
            prompts.append(ids[r, :n].tolist())
            targets.append(int(self.data.items[self.data.offsets[s] + cut[r]]))
        return prompts, targets

    def epochs(
        self,
        rng: np.random.Generator,
        batch_size: int,
        prefetch: int = 8,
        length_buckets: int = 1,
    ) -> Generator[Batch, None, None]:
        """Batches over shuffled examples, epoch after epoch, built in a background thread.

        With ``length_buckets`` above 1, each run of that many batches of shuffled examples is
        sorted by history length before it is cut into batches, and those batches go out in
        random order. Rows are padded to the longest history in their batch, and most histories
        are far shorter than the longest, so this removes most of the padding."""
        out: queue.Queue[Batch] = queue.Queue(prefetch)
        stop = threading.Event()

        def produce() -> None:
            while not stop.is_set():
                order = rng.permutation(len(self))
                order = order[: len(order) // batch_size * batch_size]
                window = batch_size * length_buckets
                for w in range(0, len(order), window):
                    chunk = order[w : w + window]
                    if length_buckets > 1:
                        chunk = chunk[np.argsort(self.history_lengths(chunk), kind="stable")]
                    rows = chunk.reshape(-1, batch_size)
                    for b in rng.permutation(len(rows)) if length_buckets > 1 else range(len(rows)):
                        if stop.is_set():
                            return
                        out.put(self.batch(rows[b]))

        thread = threading.Thread(target=produce, daemon=True)
        thread.start()
        try:
            while True:
                yield out.get()
        finally:
            stop.set()
