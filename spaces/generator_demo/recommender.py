"""The demo's logic: the catalog (semantic IDs, titles, categories), title search, and recommending.

The model and the decoding follow the example on the model card: a history of items becomes a user
token, five code tokens per item and EOS; beam search generates five codes; each generated ID is
looked up in the catalog.
"""

from __future__ import annotations

import gzip
import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

REPO = "sartajbhuvaji/prism-ads-semantic-id-generative-retrieval-100m"
USERS, LEVELS, SIZE = 2000, 5, 512
CODE = 2 + USERS  # first code token
EOS = 1
MAX_HISTORY = 20  # the model was trained on the last 20 items
SCAN_LIMIT = 200_000  # matches checked per search, most rated first


def user_token(user_id: str) -> int:
    digest = hashlib.blake2b(user_id.encode(), digest_size=8).digest()
    return 2 + int.from_bytes(digest, "big") % USERS


def key(codes: np.ndarray) -> np.ndarray:
    """One integer per semantic ID, for looking items up by their codes."""
    return np.asarray(codes, dtype=np.int64) @ (SIZE ** np.arange(LEVELS - 1, -1, -1))


def format_sid(codes: np.ndarray) -> str:
    return "-".join(str(int(c)) for c in codes)


def shared_prefix(a: np.ndarray, b: np.ndarray) -> int:
    """How many leading codes two semantic IDs share."""
    n = 0
    for x, y in zip(a, b, strict=True):
        if x != y:
            break
        n += 1
    return n


@dataclass
class Recommendation:
    item: int
    shared: int  # leading codes shared with the last item in the history
    probability: float  # the model's probability that this is the next item


@dataclass
class Step:
    """Items whose semantic ID starts with the first ``level`` codes of a given ID."""

    level: int
    code: int | None  # the code chosen at this level; None before the first
    count: int
    top_category: int  # the most common category among them
    top_share: float  # its share of them
    example: int  # the most rated of them


@dataclass
class Result:
    recommendations: list[Recommendation]
    beams: int
    valid: int  # beams that are a real item
    in_history: int = 0  # valid beams left out because the item is already in the history
    outside: int = 0  # valid beams left out because the item is outside the asked category


class Catalog:
    """Items in catalog order: semantic IDs, ASINs, categories, titles and rating counts.

    Titles and ASINs are kept as byte blocks and arrays rather than millions of Python strings,
    which keeps the full catalog to about 1 GB.
    """

    def __init__(
        self,
        sids: np.ndarray,
        asins: np.ndarray | list[str],
        categories: list[str],
        item_category: np.ndarray,
        titles: bytes | list[str],
        ratings: np.ndarray,
    ) -> None:
        """``titles`` is a list, or UTF-8 titles joined by newlines, in catalog order."""
        if isinstance(titles, list):
            titles = "\n".join(titles).encode()
        ends = np.flatnonzero(np.frombuffer(titles, dtype=np.uint8) == 10)
        if not (len(ends) == len(sids) and titles.endswith(b"\n")):
            ends = np.append(ends, len(titles))  # no trailing newline closes the last title
        n = len(sids)
        if not len(asins) == len(item_category) == len(ends) == len(ratings) == n:
            raise ValueError("catalog arrays differ in length")
        self.sids = np.asarray(sids, dtype=np.int16)  # codes are below 512
        self._asins = np.asarray(asins, dtype="S10")
        self.categories = categories
        self.item_category = np.asarray(item_category)
        self.ratings = np.asarray(ratings)
        self._titles = titles
        self._title_starts = np.concatenate([[0], ends[:-1] + 1])
        self._title_ends = ends
        keys = key(self.sids)
        self.order = np.argsort(keys, kind="stable")
        self.sorted_keys = keys[self.order]
        self._asin_order = np.argsort(self._asins, kind="stable")
        # Search text: lowercase titles, most rated first, one per line. The first matches found
        # are then the most rated. Built in blocks to keep the peak memory low.
        self.search_order = np.argsort(-self.ratings, kind="stable")
        blocks, lengths = [], np.empty(n, dtype=np.int64)
        for lo in range(0, n, 200_000):
            items = self.search_order[lo : lo + 200_000]
            lines = [
                self._titles[self._title_starts[i] : self._title_ends[i]].lower() for i in items
            ]
            lengths[lo : lo + len(items)] = [len(t) + 1 for t in lines]
            blocks.append(b"\n".join(lines))
        self.text = b"\n".join(blocks)
        self.starts = np.concatenate([[0], np.cumsum(lengths)[:-1]])

    def __len__(self) -> int:
        return len(self.sids)

    def title(self, item: int) -> str:
        return self._titles[self._title_starts[item] : self._title_ends[item]].decode()

    def asin(self, item: int) -> str:
        return bytes(self._asins[item]).decode()

    def find(self, asin: str) -> int | None:
        """The item with this ASIN, or None."""
        target = asin.encode()
        j = int(np.searchsorted(self._asins, target, sorter=self._asin_order))
        if j < len(self._asin_order) and self._asins[self._asin_order[j]] == target:
            return int(self._asin_order[j])
        return None

    @classmethod
    def load(cls, model_dir: str | Path, titles_dir: str | Path) -> Catalog:
        model_dir, titles_dir = Path(model_dir), Path(titles_dir)
        with gzip.open(model_dir / "item_asins.txt.gz", "rb") as f:
            asins = np.array(f.read().split(), dtype="S10")
        with gzip.open(titles_dir / "item_titles.txt.gz", "rb") as f:
            titles = f.read()
        return cls(
            np.load(model_dir / "semantic_ids.npy"),
            asins,
            (model_dir / "categories.txt").read_text().split(),
            np.load(model_dir / "item_categories.npy"),
            titles,
            np.load(titles_dir / "item_ratings.npy"),
        )

    def lookup(self, codes: np.ndarray) -> int | None:
        """The item with these codes, or None if no item has them."""
        k = key(codes)
        j = int(np.searchsorted(self.sorted_keys, k))
        if j < len(self.order) and self.sorted_keys[j] == k:
            return int(self.order[j])
        return None

    def search(self, query: str, category: int | None = None, limit: int = 25) -> list[int]:
        """Items whose title contains every word of the query, most rated first."""
        words = [w.encode() for w in query.lower().split()]
        if not words:
            return []
        longest = max(words, key=len)
        hits: list[int] = []
        pos, scanned = self.text.find(longest), 0
        while pos != -1 and len(hits) < limit and scanned < SCAN_LIMIT:
            line = int(np.searchsorted(self.starts, pos, side="right")) - 1
            start = int(self.starts[line])
            end = self.text.find(b"\n", start)
            end = len(self.text) if end == -1 else end
            item = int(self.search_order[line])
            title = self.text[start:end]
            if all(w in title for w in words) and (
                category is None or self.item_category[item] == category
            ):
                hits.append(item)
            scanned += 1
            pos = self.text.find(longest, end)
        return hits

    def funnel(self, codes: np.ndarray) -> list[Step]:
        """How choosing one code after another narrows the catalog down to one item."""
        steps = []
        for level in range(LEVELS + 1):
            width = SIZE ** (LEVELS - level)
            low = int(key(np.pad(codes[:level], (0, LEVELS - level))))
            lo = int(np.searchsorted(self.sorted_keys, low, side="left"))
            hi = int(np.searchsorted(self.sorted_keys, low + width, side="left"))
            items = self.order[lo:hi]
            counts = np.bincount(self.item_category[items], minlength=len(self.categories))
            top = int(np.argmax(counts))
            steps.append(
                Step(
                    level,
                    int(codes[level - 1]) if level else None,
                    len(items),
                    top,
                    float(counts[top] / max(len(items), 1)),
                    int(items[int(np.argmax(self.ratings[items]))]),
                )
            )
        return steps

    def prompt(self, history: list[int], user: str = "demo") -> list[int]:
        tokens = [user_token(user)]
        for item in history[-MAX_HISTORY:]:
            tokens += [CODE + level * SIZE + int(c) for level, c in enumerate(self.sids[item])]
        return [*tokens, EOS]

    def pick(
        self,
        sequences: list[list[int]],
        history: list[int],
        count: int,
        category: int | None = None,
        probabilities: list[float] | None = None,
    ) -> Result:
        """Turn generated code sequences (best first) into recommendations.

        Beams that are no item are counted and dropped; so are items already in the history and
        repeats, and, if a category is given, items outside it.
        """
        history_set, seen = set(history), set(history)
        valid = in_history = outside = 0
        picked: list[Recommendation] = []
        last = self.sids[history[-1]] if history else None
        for n, seq in enumerate(sequences):
            codes = np.array([t - CODE - level * SIZE for level, t in enumerate(seq[:LEVELS])])
            if len(codes) < LEVELS or codes.min() < 0 or codes.max() >= SIZE:
                continue
            item = self.lookup(codes)
            if item is None:
                continue
            valid += 1
            if item in history_set:
                in_history += 1
                continue
            if category is not None and self.item_category[item] != category:
                outside += 1
                continue
            if item in seen:
                continue
            seen.add(item)
            if len(picked) < count:
                shared = shared_prefix(self.sids[item], last) if last is not None else 0
                probability = probabilities[n] if probabilities is not None else float("nan")
                picked.append(Recommendation(item, shared, probability))
        return Result(picked, len(sequences), valid, in_history, outside)


def recommend(
    model: Any,  # noqa: ANN401 (a transformers causal LM)
    catalog: Catalog,
    history: list[int],
    count: int = 10,
    category: int | None = None,
) -> Result:
    """Beam-search the model for the next items after ``history`` (oldest first)."""
    import torch

    if not history:
        return Result([], 0, 0)
    ids = catalog.prompt(history)
    # A category filter keeps few beams, so search wider; so does leaving out the history.
    beams = 100 if category is not None else 30
    with torch.no_grad():
        out = model.generate(
            torch.tensor([ids]),
            attention_mask=torch.ones(1, len(ids), dtype=torch.long),
            num_beams=beams,
            num_return_sequences=beams,
            max_new_tokens=LEVELS + 1,
            do_sample=False,
            pad_token_id=0,
            eos_token_id=EOS,
        )
    # The probability of each beam's five codes, from one more forward pass over the beams.
    codes = out[:, : len(ids) + LEVELS]
    if codes.shape[1] < len(ids) + LEVELS:  # every beam stopped early: none is an item
        return catalog.pick(out[:, len(ids) :].tolist(), history, count, category)
    with torch.no_grad():
        logits = model(input_ids=codes, attention_mask=torch.ones_like(codes)).logits
    logp = torch.log_softmax(logits[:, len(ids) - 1 : len(ids) - 1 + LEVELS].float(), dim=-1)
    chosen = logp.gather(-1, codes[:, len(ids) :, None]).squeeze(-1)
    probabilities = chosen.sum(-1).exp().tolist()
    sequences = out[:, len(ids) :].tolist()
    return catalog.pick(sequences, history, count, category, probabilities)
