"""Amazon product reviews 2014: Beauty, Sports and Outdoors, Toys and Games.

These are the three categories TIGER evaluates on. The raw files are the 5-core review files and
the item metadata from SNAP. The review files are JSON lines; the metadata files are one Python
dict literal per line, so they are read with ``ast.literal_eval``.

Sequences follow TIGER (Appendix C): each user's reviews sorted by time, users with fewer than
5 reviews dropped, leave-one-out splits, history capped at 20 items. Review times are whole days,
so many reviews tie. Ties keep the order of the review file (a stable sort), which TIGER does not
specify.
"""

from __future__ import annotations

import ast
import gzip
import hashlib
import json
import statistics
import urllib.request
from collections import defaultdict
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

BASE_URL = "https://snap.stanford.edu/data/amazon/productGraph/categoryFiles"

# Short name -> the category's name in the SNAP file names.
CATEGORIES: dict[str, str] = {
    "beauty": "Beauty",
    "sports": "Sports_and_Outdoors",
    "toys": "Toys_and_Games",
}

# SHA-256 of the files as downloaded on 2026-11-27, so a changed upstream file is caught.
SHA256: dict[str, str] = {
    "reviews_Beauty_5.json.gz": "e5925ec99023f1dc9c7d3dff7ef34cfeacd40d1b981b5525e1e4ba9c8abc18fe",
    "meta_Beauty.json.gz": "c7977dc0e0ead14ac7df8c1c6de74da00e4bebfad87a0f0c5763d4c5bc9b53a0",
    "reviews_Sports_and_Outdoors_5.json.gz": "8130a2206c3062db1b4b9d4353efc303b0ebd13f48372559fee26c47a1d7fe51",
    "meta_Sports_and_Outdoors.json.gz": "677108a0fe0f47cce08885a348879a5a89dd69e75fbc5d66410ae436750df086",
    "reviews_Toys_and_Games_5.json.gz": "f9f0cc56ad6b5de15a1b0dd1c07fcfc9e7367efc73481f5d94d8065f91149286",
    "meta_Toys_and_Games.json.gz": "beffb81f3632050b28d8b0acb1ee27f0ddc2142e9a6abba293357a5312f5e876",
}

MIN_REVIEWS = 5
MAX_HISTORY = 20

# Metadata fields kept for each item. The tokenizer decides how to turn them into text.
META_FIELDS = ("title", "brand", "categories", "price", "description")


@dataclass(frozen=True)
class Review:
    user: str
    item: str
    time: int


@dataclass(frozen=True)
class Example:
    """One evaluation example: a user's history and the item that came next."""

    history: list[int]
    target: int


@dataclass(frozen=True)
class Split:
    """Leave-one-out split of one user's sequence."""

    train: list[int]
    valid: Example
    test: Example


def reviews_filename(category: str) -> str:
    return f"reviews_{CATEGORIES[category]}_5.json.gz"


def meta_filename(category: str) -> str:
    return f"meta_{CATEGORIES[category]}.json.gz"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def download(category: str, raw_dir: Path) -> tuple[Path, Path]:
    """Download the review and metadata files for a category, skipping files already present."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for name in (reviews_filename(category), meta_filename(category)):
        path = raw_dir / name
        if not path.exists():
            partial = path.with_suffix(path.suffix + ".part")
            urllib.request.urlretrieve(f"{BASE_URL}/{name}", partial)
            partial.rename(path)
        expected = SHA256.get(name)
        if expected is not None and sha256(path) != expected:
            raise ValueError(
                f"{path} does not match the recorded SHA-256; the upstream file changed"
            )
        paths.append(path)
    return paths[0], paths[1]


def iter_reviews(path: Path) -> Iterator[Review]:
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            yield Review(user=row["reviewerID"], item=row["asin"], time=int(row["unixReviewTime"]))


def iter_meta(path: Path) -> Iterator[dict[str, Any]]:
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            row = ast.literal_eval(line)
            if not isinstance(row, dict):
                raise ValueError(f"metadata line is not a dict: {line[:80]!r}")
            yield row


def build_sequences(
    reviews: Iterable[Review], min_reviews: int = MIN_REVIEWS
) -> dict[str, list[str]]:
    """Each user's items in time order. Ties keep input order. Short sequences are dropped."""
    by_user: dict[str, list[tuple[int, int, str]]] = defaultdict(list)
    for position, review in enumerate(reviews):
        by_user[review.user].append((review.time, position, review.item))
    return {
        user: [item for _, _, item in sorted(rows)]
        for user, rows in by_user.items()
        if len(rows) >= min_reviews
    }


def leave_one_out(items: list[int], max_history: int = MAX_HISTORY) -> Split:
    """Last item for test, second to last for validation, the rest for training."""
    if len(items) < 3:
        raise ValueError(f"need at least 3 items for a leave-one-out split, got {len(items)}")
    return Split(
        train=items[:-2],
        valid=Example(history=items[:-2][-max_history:], target=items[-2]),
        test=Example(history=items[:-1][-max_history:], target=items[-1]),
    )


def sequence_stats(sequences: Mapping[str, list[int]]) -> dict[str, float]:
    lengths = [len(s) for s in sequences.values()]
    items = {i for s in sequences.values() for i in s}
    return {
        "users": len(lengths),
        "items": len(items),
        "interactions": sum(lengths),
        "mean_sequence_length": round(statistics.fmean(lengths), 4),
        "median_sequence_length": statistics.median(lengths),
    }


def prepare(category: str, raw_dir: Path, out_dir: Path) -> dict[str, Any]:
    """Build items, sequences and statistics for one category and write them to ``out_dir``.

    Writes ``items.jsonl`` (index, asin and the metadata fields), ``sequences.jsonl`` (user and
    item indices in time order) and ``stats.json``. Item indices follow sorted ASIN order.
    """
    reviews_path, meta_path = (
        raw_dir / reviews_filename(category),
        raw_dir / meta_filename(category),
    )
    raw_sequences = build_sequences(iter_reviews(reviews_path))

    asins = sorted({a for s in raw_sequences.values() for a in s})
    index = {asin: i for i, asin in enumerate(asins)}
    sequences = {user: [index[a] for a in s] for user, s in sorted(raw_sequences.items())}

    meta: dict[str, dict[str, Any]] = {}
    for row in iter_meta(meta_path):
        asin = row.get("asin")
        if asin in index:
            meta[asin] = {k: row[k] for k in META_FIELDS if k in row}

    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "items.jsonl").open("w", encoding="utf-8") as f:
        for asin in asins:
            f.write(json.dumps({"index": index[asin], "asin": asin, **meta.get(asin, {})}) + "\n")
    with (out_dir / "sequences.jsonl").open("w", encoding="utf-8") as f:
        for user, items in sequences.items():
            f.write(json.dumps({"user": user, "items": items}) + "\n")

    stats: dict[str, Any] = {
        "category": category,
        "reviews_file": reviews_path.name,
        "reviews_sha256": sha256(reviews_path),
        "meta_file": meta_path.name,
        "meta_sha256": sha256(meta_path),
        **sequence_stats(sequences),
        "items_without_meta": len(asins) - len(meta),
        "items_without_title": sum(1 for a in asins if not meta.get(a, {}).get("title")),
    }
    (out_dir / "stats.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    return stats


def load_sequences(out_dir: Path) -> dict[str, list[int]]:
    with (out_dir / "sequences.jsonl").open(encoding="utf-8") as f:
        rows = (json.loads(line) for line in f)
        return {row["user"]: row["items"] for row in rows}


def load_items(out_dir: Path) -> list[dict[str, Any]]:
    with (out_dir / "items.jsonl").open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]
