"""Amazon Reviews 2023 purchase sequences, for pretraining one generator across categories.

The release's 5-core benchmark files (every user and item has at least five ratings within a
category) come already split leave-last-out: ``<Category>.train.csv`` holds each user's first
N-2 ratings, ``.valid.csv`` the second to last and ``.test.csv`` the last, with columns
``user_id,parent_asin,rating,timestamp``. One sequence is one user in one category: the 5-core
filter and the split are per category, so a user who rated in two categories has two sequences.

Items get semantic IDs from tokenizer v0.2 (the four residual k-means codes every product
already has, from the all-Amazon codes artefact), plus a uniqueness code that separates items
sharing all four codes, in catalog order, over the combined catalog of the built categories. The
largest such group in the 21 product categories with 5-core data is 335 items, so the
uniqueness code needs more than 256 values; the vocabulary uses 512 per level.

Everything is stored as flat numpy arrays, because the full build is about 110 million ratings:

- ``catalog_asins.txt.gz``, ``catalog_category.npy``: one line and one category index per item.
- ``semantic_ids.npy``: int16, items x 5.
- ``seq_items.npy`` (int32) and ``seq_offsets.npy`` (int64): sequence ``s`` is
  ``seq_items[seq_offsets[s]:seq_offsets[s + 1]]``, oldest first; its last item is the test
  target and the one before it the validation target.
- ``seq_user_bucket.npy`` (uint16): the user ID hashed into the vocabulary's user buckets.
- ``seq_category.npy`` (uint8).
- ``stats.json``: counts per category, what was dropped, and collision statistics.

Building works one category at a time, in parallel processes, so memory follows the largest
category rather than the total.
"""

from __future__ import annotations

import csv
import gzip
import hashlib
import json
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from prism.data.amazon2023 import BROAD_CATEGORIES, PRODUCT_CATEGORIES, REPO, REVISION

SPLITS = ("train", "valid", "test")
TOKENIZER_LEVELS = 4
LEVELS = TOKENIZER_LEVELS + 1  # with the uniqueness code
CODEBOOK_SIZE = 512

# Product categories with 5-core benchmark files in the release. Amazon_Fashion, Appliances,
# Handmade_Products, Health_and_Personal_Care and Subscription_Boxes have none.
NO_5CORE = (
    "Amazon_Fashion",
    "Appliances",
    "Handmade_Products",
    "Health_and_Personal_Care",
    "Subscription_Boxes",
)
# Pretraining categories: every product category with 5-core data except those covering the 2014
# Beauty, Sports and Toys benchmarks, which stay unseen for the zero-shot test.
PRETRAIN_CATEGORIES = tuple(c for c in BROAD_CATEGORIES if c not in NO_5CORE)
# Release categories: every product category with 5-core data, for the generator that is
# published. It has seen the benchmarks' domains, so it is never tested zero-shot on them.
RELEASE_CATEGORIES = tuple(c for c in PRODUCT_CATEGORIES if c not in NO_5CORE)


def raw_path(raw_dir: Path, category: str, split: str) -> Path:
    return raw_dir / "benchmark/5core/last_out" / f"{category}.{split}.csv"


def download(categories: Sequence[str], raw_dir: Path, workers: int = 6) -> None:
    """Fetch the leave-last-out files from the release at its pinned revision."""
    from concurrent.futures import ThreadPoolExecutor

    from huggingface_hub import hf_hub_download

    names = [
        f"benchmark/5core/last_out/{c}.{s}.csv"
        for c in categories
        for s in SPLITS
        if not raw_path(raw_dir, c, s).exists()
    ]

    def get(name: str) -> None:
        hf_hub_download(REPO, name, repo_type="dataset", revision=REVISION, local_dir=raw_dir)

    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(get, names))


def user_bucket(user: str, buckets: int) -> int:
    """The bucket ``SIDVocab.user_token`` puts a user in, without the token offset."""
    digest = hashlib.blake2b(user.encode(), digest_size=8).digest()
    return int.from_bytes(digest, "big") % buckets


@dataclass
class _Category:
    name: str
    asins: list[str]  # the category's items, in first-seen order
    codes: NDArray[np.int16]  # items x 4, -1 where the item has no code
    items: NDArray[np.int32]  # local item index per rating, sequences concatenated
    offsets: NDArray[np.int64]
    buckets: NDArray[np.uint16]
    ratings: int
    users: int


def _read_category(category: str, raw_dir: Path, codes_dir: Path, buckets: int) -> _Category:
    """One category's sequences, in local item indices, and its items' tokenizer codes."""
    item_index: dict[str, int] = {}
    user_index: dict[str, int] = {}
    users: list[str] = []
    rows_user: list[int] = []
    rows_item: list[int] = []
    rows_split: list[int] = []
    rows_time: list[int] = []
    for rank, split in enumerate(SPLITS):
        with raw_path(raw_dir, category, split).open(newline="") as f:
            reader = csv.reader(f)
            header = next(reader)
            if header[:2] != ["user_id", "parent_asin"] or header[3] != "timestamp":
                raise ValueError(f"{category}.{split}: unexpected columns {header}")
            for row in reader:
                u = user_index.get(row[0])
                if u is None:
                    u = user_index[row[0]] = len(users)
                    users.append(row[0])
                i = item_index.get(row[1])
                if i is None:
                    i = item_index[row[1]] = len(item_index)
                rows_user.append(u)
                rows_item.append(i)
                rows_split.append(rank)
                rows_time.append(int(row[3]))
    user = np.asarray(rows_user, dtype=np.int64)
    item = np.asarray(rows_item, dtype=np.int32)
    split_rank = np.asarray(rows_split, dtype=np.int8)
    when = np.asarray(rows_time, dtype=np.int64)
    del rows_user, rows_item, rows_split, rows_time
    # Each user's ratings: training ones by time (file order breaks ties), then validation, then
    # test. lexsort is stable and sorts by its last key first.
    order = np.lexsort((np.arange(len(user)), when, split_rank, user))
    item, user = item[order], user[order]
    starts = np.flatnonzero(np.r_[True, user[1:] != user[:-1]])
    offsets = np.r_[starts, len(user)].astype(np.int64)

    asins = list(item_index)
    lut = {a: k for k, a in enumerate(_read_asins(codes_dir, category))}
    all_codes = np.load(codes_dir / f"{category}.npy")
    codes = np.full((len(asins), TOKENIZER_LEVELS), -1, dtype=np.int16)
    for k, a in enumerate(asins):
        pos = lut.get(a)
        if pos is not None:
            codes[k] = all_codes[pos]
    user_ids = [users[u] for u in user[starts]]
    bucket = np.fromiter((user_bucket(u, buckets) for u in user_ids), np.uint16, len(user_ids))
    return _Category(category, asins, codes, item, offsets, bucket, len(item), len(starts))


def _read_asins(codes_dir: Path, category: str) -> list[str]:
    with gzip.open(codes_dir / f"{category}.asins.txt.gz", "rt") as f:
        return f.read().split()


def uniqueness_codes(codes: NDArray[np.integer[Any]]) -> NDArray[np.int64]:
    """0, 1, 2, ... in catalog order among items that share all their codes; 0 for the rest."""
    packed = np.zeros(len(codes), dtype=np.int64)
    for level in range(codes.shape[1]):
        packed = packed * 256 + codes[:, level].astype(np.int64)
    order = np.argsort(packed, kind="stable")
    sorted_keys = packed[order]
    starts = np.r_[True, sorted_keys[1:] != sorted_keys[:-1]]
    group_start = np.maximum.accumulate(np.where(starts, np.arange(len(order)), 0))
    rank = np.empty(len(order), dtype=np.int64)
    rank[order] = np.arange(len(order)) - group_start
    return rank


def build(
    categories: Sequence[str],
    raw_dir: Path,
    codes_dir: Path,
    out_dir: Path,
    user_buckets: int = 2000,
    workers: int = 1,
    log: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Build the pretraining dataset from the downloaded files; return its statistics."""
    start = time.time()
    if workers > 1:
        with ProcessPoolExecutor(workers) as pool:
            parts = list(
                pool.map(
                    _read_category,
                    categories,
                    [raw_dir] * len(categories),
                    [codes_dir] * len(categories),
                    [user_buckets] * len(categories),
                )
            )
    else:
        parts = [_read_category(c, raw_dir, codes_dir, user_buckets) for c in categories]
    log(f"read {len(parts)} categories in {time.time() - start:.0f}s")

    # The combined catalog: every item with codes, in category order then first-seen order. An
    # ASIN rated in two categories is one item.
    global_index: dict[str, int] = {}
    asins: list[str] = []
    item_category: list[int] = []
    code_rows: list[NDArray[np.int16]] = []
    remaps: list[NDArray[np.int64]] = []
    for c, part in enumerate(parts):
        remap = np.full(len(part.asins), -1, dtype=np.int64)
        coded = part.codes[:, 0] >= 0
        for k in np.flatnonzero(coded):
            a = part.asins[k]
            g = global_index.get(a)
            if g is None:
                g = global_index[a] = len(asins)
                asins.append(a)
                item_category.append(c)
                code_rows.append(part.codes[k])
            remap[k] = g
        remaps.append(remap)
    codes = np.stack(code_rows).astype(np.int64)
    unique = uniqueness_codes(codes)
    if int(np.max(unique)) >= CODEBOOK_SIZE:
        raise ValueError(f"a collision group of {int(np.max(unique)) + 1} exceeds {CODEBOOK_SIZE}")
    sids = np.concatenate([codes, unique[:, None]], axis=1).astype(np.int16)

    # Sequences in global item indices. Items without codes leave the training part of a
    # sequence; a sequence whose validation or test item has none is dropped, so the split stays
    # the release's. A sequence needs at least one training item.
    seq_items: list[NDArray[np.int32]] = []
    lengths: list[NDArray[np.int64]] = []
    buckets: list[NDArray[np.uint16]] = []
    seq_category: list[NDArray[np.uint8]] = []
    per_category: dict[str, dict[str, int]] = {}
    for c, (part, remap) in enumerate(zip(parts, remaps, strict=True)):
        mapped = remap[part.items]
        bounds = part.offsets
        keep_rating = mapped >= 0
        n = np.diff(bounds)
        last_two_ok = keep_rating[bounds[1:] - 1] & keep_rating[bounds[1:] - 2]
        kept_len = np.add.reduceat(keep_rating.astype(np.int64), bounds[:-1])
        keep_seq = last_two_ok & (kept_len >= 3)
        rating_seq = np.repeat(np.arange(len(n)), n)
        keep = keep_rating & keep_seq[rating_seq]
        seq_items.append(mapped[keep].astype(np.int32))
        lengths.append(kept_len[keep_seq])
        buckets.append(part.buckets[keep_seq])
        seq_category.append(np.full(int(keep_seq.sum()), c, dtype=np.uint8))
        per_category[part.name] = {
            "users": part.users,
            "items": len(part.asins),
            "ratings": part.ratings,
            "items_without_codes": int((part.codes[:, 0] < 0).sum()),
            "sequences": int(keep_seq.sum()),
            "sequences_dropped": int((~keep_seq).sum()),
            "ratings_kept": int(keep.sum()),
        }
    items = np.concatenate(seq_items)
    seq_len = np.concatenate(lengths)
    offsets = np.r_[0, np.cumsum(seq_len)].astype(np.int64)

    out_dir.mkdir(parents=True, exist_ok=True)
    with gzip.open(out_dir / "catalog_asins.txt.gz", "wt") as f:
        f.write("\n".join(asins) + "\n")
    np.save(out_dir / "catalog_category.npy", np.asarray(item_category, dtype=np.uint8))
    np.save(out_dir / "semantic_ids.npy", sids)
    np.save(out_dir / "seq_items.npy", items)
    np.save(out_dir / "seq_offsets.npy", offsets)
    np.save(out_dir / "seq_user_bucket.npy", np.concatenate(buckets))
    np.save(out_dir / "seq_category.npy", np.concatenate(seq_category))
    groups = np.bincount(np.unique(codes @ (256 ** np.arange(3, -1, -1)), return_inverse=True)[1])
    stats = {
        "source": {"repo": REPO, "revision": REVISION, "files": "benchmark/5core/last_out"},
        "categories": list(categories),
        "user_buckets": user_buckets,
        "levels": LEVELS,
        "codebook_size": CODEBOOK_SIZE,
        "items": len(asins),
        "sequences": len(seq_len),
        "ratings": len(items),
        "training_examples": int((seq_len - 3).sum()),
        "collision_rate": round(float(groups[groups > 1].sum() / len(asins)), 4),
        "largest_collision_group": int(np.max(groups)),
        "seconds": round(time.time() - start),
        "per_category": per_category,
    }
    (out_dir / "stats.json").write_text(json.dumps(stats, indent=2) + "\n")
    log(
        f"wrote {out_dir}: {stats['items']:,} items, {stats['sequences']:,} sequences, "
        f"{stats['ratings']:,} ratings in {stats['seconds']}s"
    )
    return stats


@dataclass
class Sequences:
    """A built dataset, loaded."""

    sids: NDArray[np.int16]
    items: NDArray[np.int32]
    offsets: NDArray[np.int64]
    user_bucket: NDArray[np.uint16]
    category: NDArray[np.uint8]
    stats: dict[str, Any]

    def __len__(self) -> int:
        return len(self.offsets) - 1

    def sequence(self, s: int) -> NDArray[np.int32]:
        return self.items[self.offsets[s] : self.offsets[s + 1]]


def load(out_dir: Path, mmap: bool = True) -> Sequences:
    return Sequences(
        sids=np.load(out_dir / "semantic_ids.npy"),
        items=np.load(out_dir / "seq_items.npy", mmap_mode="r" if mmap else None),
        offsets=np.load(out_dir / "seq_offsets.npy"),
        user_bucket=np.load(out_dir / "seq_user_bucket.npy"),
        category=np.load(out_dir / "seq_category.npy"),
        stats=json.loads((out_dir / "stats.json").read_text()),
    )
