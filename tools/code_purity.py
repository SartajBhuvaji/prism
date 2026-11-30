"""Measure how well a tokenizer's leading codes separate product groups, on all of its content.

    python tools/code_purity.py

Reads per-category codes (uint8, items x levels) from
data/processed/amazon2023-full-codes/codes/<category>.npy, as exported from the machine that
fit tokenizer v0.2 (`a23-products-L4`). Each 2023 category is mapped to one of eight product
groups. Purity at depth d is the share of items that belong to the largest group among the items
sharing their first d codes; chance is the largest group's share of all items. Writes
results/tokenizer/a23-products-L4-codes.json, which tools/make_figures.py draws from, so the
figure does not need the 27M-item data.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

from prism.data import amazon2023

ROOT = Path(__file__).resolve().parent.parent

# Eight product groups, largest first. The order is fixed: it sets the figure's colours.
GROUPS: dict[str, tuple[str, ...]] = {
    "Fashion": ("Amazon_Fashion", "Clothing_Shoes_and_Jewelry"),
    "Home and garden": ("Home_and_Kitchen", "Patio_Lawn_and_Garden", "Appliances"),
    "Tools and auto": ("Tools_and_Home_Improvement", "Automotive", "Industrial_and_Scientific"),
    "Electronics": ("Electronics", "Cell_Phones_and_Accessories", "Software", "Video_Games"),
    "Toys, baby and hobbies": (
        "Toys_and_Games",
        "Baby_Products",
        "Arts_Crafts_and_Sewing",
        "Musical_Instruments",
        "Handmade_Products",
        "Subscription_Boxes",
    ),
    "Beauty and health": (
        "All_Beauty",
        "Beauty_and_Personal_Care",
        "Health_and_Household",
        "Health_and_Personal_Care",
    ),
    "Food, pets and office": ("Grocery_and_Gourmet_Food", "Pet_Supplies", "Office_Products"),
    "Sports and outdoors": ("Sports_and_Outdoors",),
}


def purity(keys: np.ndarray[Any, Any], groups: np.ndarray[Any, Any], cells: int) -> float:
    counts = np.bincount(keys * len(GROUPS) + groups, minlength=cells * len(GROUPS))
    return float(np.max(counts.reshape(cells, len(GROUPS)), axis=1).sum() / len(keys))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--codes", type=Path, default=ROOT / "data/processed/amazon2023-full-codes/codes"
    )
    parser.add_argument(
        "--out", type=Path, default=ROOT / "results/tokenizer/a23-products-L4-codes.json"
    )
    parser.add_argument(
        "--min-share",
        type=float,
        default=0.01,
        help="smallest level-2 code drawn, as a share of its level-1 code",
    )
    args = parser.parse_args()

    mapped = [c for g in GROUPS.values() for c in g]
    if sorted(mapped) != sorted(amazon2023.PRODUCT_CATEGORIES):
        raise SystemExit("GROUPS must cover every product category exactly once")
    group_of = {c: i for i, g in enumerate(GROUPS.values()) for c in g}

    codes, groups = [], []
    for category in amazon2023.PRODUCT_CATEGORIES:
        block = np.load(args.codes / f"{category}.npy")
        codes.append(block)
        groups.append(np.full(len(block), group_of[category], dtype=np.int64))
    all_codes = np.concatenate(codes).astype(np.int64)
    all_groups = np.concatenate(groups)
    n, levels = all_codes.shape
    k = 256

    group_sizes = np.bincount(all_groups, minlength=len(GROUPS))
    l1 = all_codes[:, 0]
    l12 = l1 * k + all_codes[:, 1]
    l123 = l12 * k + all_codes[:, 2]
    by_l1 = np.bincount(l1 * len(GROUPS) + all_groups, minlength=k * len(GROUPS)).reshape(k, -1)
    l2_sizes = np.bincount(l12, minlength=k * k).reshape(k, k)

    level1 = []
    for code in range(k):
        sizes = np.sort(l2_sizes[code][l2_sizes[code] > 0])[::-1]
        total = int(sizes.sum())
        shown = [int(s) for s in sizes if s >= args.min_share * total]
        level1.append(
            {
                "code": code,
                "items": total,
                "by_group": [int(c) for c in by_l1[code]],
                "level2_sizes": shown,
                "level2_rest": total - sum(shown),
                "level2_codes": len(sizes),
            }
        )

    report = {
        "tokenizer": "a23-products-L4",
        "items": int(n),
        "levels": int(levels),
        "groups": {name: list(cats) for name, cats in GROUPS.items()},
        "group_items": [int(s) for s in group_sizes],
        "chance": round(float(np.max(group_sizes) / n), 4),
        "purity": {
            "1": round(purity(l1, all_groups, k), 4),
            "2": round(purity(l12, all_groups, k * k), 4),
            "3": round(float(_purity_sparse(l123, all_groups)), 4),
        },
        "level1": level1,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report) + "\n")
    print(f"chance {report['chance']}, purity {report['purity']}; wrote {args.out}")
    return 0


def _purity_sparse(keys: np.ndarray[Any, Any], groups: np.ndarray[Any, Any]) -> float:
    """Purity for keys too many to count densely (256^3 cells)."""
    pairs = np.unique(keys * len(GROUPS) + groups, return_counts=True)
    cell = pairs[0] // len(GROUPS)
    order = np.lexsort((-pairs[1], cell))
    first = np.ones(len(order), dtype=bool)
    first[1:] = cell[order][1:] != cell[order][:-1]
    return float(pairs[1][order][first].sum() / len(keys))


if __name__ == "__main__":
    sys.exit(main())
