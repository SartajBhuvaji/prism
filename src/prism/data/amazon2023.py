"""Amazon Reviews 2023 item metadata, as extra content for the universal tokenizer.

Only item text is used: no reviews, no users. Files come from the McAuley-Lab/Amazon-Reviews-2023
dataset on Hugging Face at a pinned commit, one JSON object per line. Items are keyed by
``parent_asin``.

Every reader streams line by line, because the full release is tens of millions of items.
``sample`` keeps a fixed-size, seed-determined subset without holding a category in memory: it
keeps the items whose hashed ID is smallest, so the result does not depend on file order.
"""

from __future__ import annotations

import hashlib
import heapq
import json
import urllib.request
from collections.abc import Iterator
from pathlib import Path
from typing import Any

REPO = "McAuley-Lab/Amazon-Reviews-2023"
REVISION = "2b6d039ed471f2ba5fd2acb718bf33b0a7e5598e"

MAX_CHARS = 4000

# Product categories with no overlap with the 2014 Beauty, Sports and Toys benchmarks, so a
# tokenizer trained on them can be checked on those three as unseen catalogs.
CATEGORIES = (
    "Appliances",
    "Video_Games",
    "Musical_Instruments",
    "Baby_Products",
    "Industrial_and_Scientific",
    "Grocery_and_Gourmet_Food",
    "Pet_Supplies",
    "Office_Products",
)

# Every category file in the release.
ALL_CATEGORIES = (
    "All_Beauty",
    "Amazon_Fashion",
    "Appliances",
    "Arts_Crafts_and_Sewing",
    "Automotive",
    "Baby_Products",
    "Beauty_and_Personal_Care",
    "Books",
    "CDs_and_Vinyl",
    "Cell_Phones_and_Accessories",
    "Clothing_Shoes_and_Jewelry",
    "Digital_Music",
    "Electronics",
    "Gift_Cards",
    "Grocery_and_Gourmet_Food",
    "Handmade_Products",
    "Health_and_Household",
    "Health_and_Personal_Care",
    "Home_and_Kitchen",
    "Industrial_and_Scientific",
    "Kindle_Store",
    "Magazine_Subscriptions",
    "Movies_and_TV",
    "Musical_Instruments",
    "Office_Products",
    "Patio_Lawn_and_Garden",
    "Pet_Supplies",
    "Software",
    "Sports_and_Outdoors",
    "Subscription_Boxes",
    "Tools_and_Home_Improvement",
    "Toys_and_Games",
    "Video_Games",
    "Unknown",
)

# Left out of the full fit. Books, film and music listings describe a work (title, author, cast)
# rather than a product's attributes, gift cards and magazine subscriptions are not products, and
# Unknown has no category.
NOT_PRODUCTS = (
    "Books",
    "CDs_and_Vinyl",
    "Digital_Music",
    "Gift_Cards",
    "Kindle_Store",
    "Magazine_Subscriptions",
    "Movies_and_TV",
    "Unknown",
)
PRODUCT_CATEGORIES = tuple(c for c in ALL_CATEGORIES if c not in NOT_PRODUCTS)

# The 2023 categories that cover each 2014 benchmark. BROAD_CATEGORIES leaves them out, so the
# benchmarks stay unseen domains while every other product category is in.
BENCHMARK_DOMAINS = {
    "beauty": ("All_Beauty", "Beauty_and_Personal_Care"),
    "sports": ("Sports_and_Outdoors",),
    "toys": ("Toys_and_Games",),
}
BROAD_CATEGORIES = tuple(
    c for c in PRODUCT_CATEGORIES if not any(c in d for d in BENCHMARK_DOMAINS.values())
)


def filename(category: str) -> str:
    return f"meta_{category}.jsonl"


def url(category: str) -> str:
    return (
        f"https://huggingface.co/datasets/{REPO}/resolve/{REVISION}/raw/meta_categories/"
        f"{filename(category)}"
    )


def download(category: str, raw_dir: Path) -> Path:
    raw_dir.mkdir(parents=True, exist_ok=True)
    path = raw_dir / filename(category)
    if not path.exists():
        partial = path.with_suffix(".jsonl.part")
        urllib.request.urlretrieve(url(category), partial)
        partial.rename(path)
    return path


def _join(value: object) -> str:
    if isinstance(value, list):
        return " ".join(str(v) for v in value if v)
    return str(value) if value else ""


def normalise(row: dict[str, Any]) -> dict[str, Any]:
    """Map a 2023 record onto the fields the tokenizer's text template reads.

    The brand is ``store``, or the Brand detail when ``store`` is empty. The description is the
    description paragraphs, or the feature bullets when there is no description.
    """
    details = row.get("details") or {}
    brand = row.get("store") or (details.get("Brand") if isinstance(details, dict) else None)
    categories = [c for c in row.get("categories") or [] if c]
    if not categories and row.get("main_category"):
        categories = [row["main_category"]]
    return {
        "asin": row["parent_asin"],
        "title": row.get("title") or "",
        "brand": brand or "",
        "categories": [categories] if categories else [],
        # The encoder reads at most 512 tokens, so longer text is never used.
        "description": (_join(row.get("description")) or _join(row.get("features")))[:MAX_CHARS],
    }


def iter_items(path: Path) -> Iterator[dict[str, Any]]:
    with path.open(encoding="utf-8") as f:
        for line in f:
            item = normalise(json.loads(line))
            if item["title"]:
                yield item


def _rank(asin: str, seed: int) -> int:
    return int.from_bytes(hashlib.blake2b(f"{seed}:{asin}".encode(), digest_size=8).digest(), "big")


def sample(items: Iterator[dict[str, Any]], cap: int | None, seed: int = 0) -> list[dict[str, Any]]:
    """Up to ``cap`` items with the smallest hashed IDs, in ID order. ``None`` keeps everything."""
    if cap is None:
        return sorted(items, key=lambda item: item["asin"])
    heap: list[tuple[int, str, dict[str, Any]]] = []
    for item in items:
        entry = (-_rank(item["asin"], seed), item["asin"], item)
        if len(heap) < cap:
            heapq.heappush(heap, entry)
        elif entry > heap[0]:
            heapq.heapreplace(heap, entry)
    return sorted((item for _, _, item in heap), key=lambda item: item["asin"])
