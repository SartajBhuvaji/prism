"""Count how many items of each 2014 benchmark share a code prefix with the pretraining catalog.

    python tools/check_prefix_overlap.py

A generator pretrained on the cross-category data (prism.data.amazon2023_5core) can only write a
benchmark item zero-shot if it has learnt that item's codes, and it sees codes only through the
pretraining items. For each benchmark and each depth k = 1..4 this gives the share of the
benchmark's items whose first k tokenizer codes (a23-products-L4) are the first k codes of at
least one pretraining item. The pretraining catalog is every item of the pretraining categories'
5-core files that has codes. Needs the 5-core files in data/raw/amazon2023/ and the codes in
data/processed/amazon2023-full-codes/codes/. Writes results/pretrain/prefix_overlap.json.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import sys
from pathlib import Path

import numpy as np

from prism.data import amazon
from prism.data import amazon2023_5core as fivecore

ROOT = Path(__file__).resolve().parent.parent
TOKENIZER = "a23-products-L4"


def prefixes(codes: np.ndarray, depth: int) -> np.ndarray:
    """Each row's first ``depth`` codes as one integer (codes are below 256)."""
    key = np.zeros(len(codes), dtype=np.int64)
    for level in range(depth):
        key = key * 256 + codes[:, level].astype(np.int64)
    return key


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--raw", type=Path, default=ROOT / "data/raw/amazon2023")
    parser.add_argument(
        "--codes", type=Path, default=ROOT / "data/processed/amazon2023-full-codes/codes"
    )
    parser.add_argument("--out", type=Path, default=ROOT / "results/pretrain/prefix_overlap.json")
    args = parser.parse_args()
    sys.stdout.reconfigure(line_buffering=True)  # type: ignore[union-attr]

    levels = fivecore.TOKENIZER_LEVELS
    seen: dict[int, set[int]] = {k: set() for k in range(1, levels + 1)}
    catalog: set[str] = set()
    for category in fivecore.PRETRAIN_CATEGORIES:
        asins: set[str] = set()
        for split in fivecore.SPLITS:
            with fivecore.raw_path(args.raw, category, split).open(newline="") as f:
                reader = csv.reader(f)
                next(reader)
                asins.update(row[1] for row in reader)
        with gzip.open(args.codes / f"{category}.asins.txt.gz", "rt") as f:
            lut = {a: k for k, a in enumerate(f.read().split())}
        coded = [a for a in asins if a in lut]
        rows = np.fromiter((lut[a] for a in coded), dtype=np.int64, count=len(coded))
        codes = np.load(args.codes / f"{category}.npy")[rows]
        catalog.update(coded)
        for k in seen:
            seen[k].update(np.unique(prefixes(codes, k)).tolist())
        print(f"{category}: {len(codes):,} items with codes")

    benchmarks = {}
    for name in amazon.CATEGORIES:
        codes = np.load(
            ROOT / "data/processed/amazon2014" / name / "semantic_ids" / f"{TOKENIZER}.npy"
        )
        codes = codes[:, :levels]
        shares = {}
        for k in seen:
            keys = prefixes(codes, k)
            shares[str(k)] = round(float(np.isin(keys, np.fromiter(seen[k], np.int64)).mean()), 4)
        benchmarks[name] = {"items": len(codes), "share_with_prefix": shares}
        print(f"{name}: {shares}")

    report = {
        "tokenizer": TOKENIZER,
        "pretraining_categories": list(fivecore.PRETRAIN_CATEGORIES),
        "pretraining_items_with_codes": len(catalog),
        "distinct_prefixes": {str(k): len(v) for k, v in seen.items()},
        "benchmarks": benchmarks,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
