"""Count how many items of each 2014 benchmark also appear in the 2023 content.

    python tools/check_asin_overlap.py                      # data/processed/amazon2023-full
    python tools/check_asin_overlap.py --content data/processed/amazon2023

A tokenizer fit on 2023 content that holds a benchmark's own items has seen their text (never
their interactions). This measures how often that happens, per 2023 category, from the asins.txt
files that tools/build_amazon2023_content.py writes. The 2023 release keys items by parent ASIN
and the 2014 one by ASIN, so a 2014 variant whose parent differs is not counted: the overlap is a
lower bound. Writes results/data/amazon2014_in_2023.json.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from prism.data import amazon

ROOT = Path(__file__).resolve().parent.parent


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--content", type=Path, default=ROOT / "data/processed/amazon2023-full")
    parser.add_argument("--out", type=Path, default=ROOT / "results/data/amazon2014_in_2023.json")
    args = parser.parse_args()

    benchmarks = {
        c: {item["asin"] for item in amazon.load_items(ROOT / "data/processed/amazon2014" / c)}
        for c in amazon.CATEGORIES
    }
    found: dict[str, dict[str, int]] = {c: {} for c in benchmarks}
    seen: dict[str, set[str]] = {c: set() for c in benchmarks}
    sources = sorted(p.parent for p in args.content.glob("*/asins.txt"))
    if not sources:
        raise SystemExit(f"no */asins.txt under {args.content}; run the read stage first")
    for directory in sources:
        with (directory / "asins.txt").open(encoding="utf-8") as f:
            asins = [line.rstrip("\n") for line in f]
        for category, wanted in benchmarks.items():
            hits = wanted.intersection(asins)
            if hits:
                found[category][directory.name] = len(hits)
                seen[category] |= hits

    report: dict[str, Any] = {
        "content": str(args.content.relative_to(ROOT))
        if args.content.is_relative_to(ROOT)
        else str(args.content),
        "content_categories": [d.name for d in sources],
        "note": "2014 ASIN against 2023 parent ASIN, so a lower bound",
        "benchmarks": {},
    }
    for category, wanted in benchmarks.items():
        report["benchmarks"][category] = {
            "items": len(wanted),
            "found": len(seen[category]),
            "share": round(len(seen[category]) / len(wanted), 4),
            "by_2023_category": dict(sorted(found[category].items(), key=lambda kv: -kv[1])),
        }
        print(f"{category}: {len(seen[category])} of {len(wanted)} items found in 2023 content")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
