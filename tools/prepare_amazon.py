"""Download and prepare the Amazon 2014 categories, and check them against TIGER's statistics.

    python tools/prepare_amazon.py                  # all three categories
    python tools/prepare_amazon.py --category beauty

Raw files go to data/raw/amazon2014/ and processed files to data/processed/amazon2014/<category>/,
both gitignored. The statistics and the comparison are written to results/data/amazon2014.json.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from prism.data import amazon

ROOT = Path(__file__).resolve().parent.parent

# TIGER (arXiv 2305.05065v3), Appendix C, Table 6.
TIGER_TABLE6: dict[str, dict[str, float]] = {
    "beauty": {
        "users": 22363,
        "items": 12101,
        "mean_sequence_length": 8.87,
        "median_sequence_length": 6,
    },
    "sports": {
        "users": 35598,
        "items": 18357,
        "mean_sequence_length": 8.32,
        "median_sequence_length": 6,
    },
    "toys": {
        "users": 19412,
        "items": 11924,
        "mean_sequence_length": 8.63,
        "median_sequence_length": 6,
    },
}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--category", choices=[*amazon.CATEGORIES, "all"], default="all")
    parser.add_argument("--raw", type=Path, default=ROOT / "data/raw/amazon2014")
    parser.add_argument("--out", type=Path, default=ROOT / "data/processed/amazon2014")
    parser.add_argument("--results", type=Path, default=ROOT / "results/data/amazon2014.json")
    args = parser.parse_args()

    categories = list(amazon.CATEGORIES) if args.category == "all" else [args.category]
    results = json.loads(args.results.read_text()) if args.results.exists() else {}
    mismatched = False
    for category in categories:
        amazon.download(category, args.raw)
        stats = amazon.prepare(category, args.raw, args.out / category)
        published = TIGER_TABLE6[category]
        diff = {k: round(stats[k] - v, 4) for k, v in published.items()}
        results[category] = {"ours": stats, "tiger_table6": published, "difference": diff}
        print(
            f"{category}: " + ", ".join(f"{k} {stats[k]} (TIGER {v})" for k, v in published.items())
        )
        # TIGER gives means to two decimals (Beauty's 8.8764 appears as 8.87), so the mean
        # gets 0.01 of slack. Users, items and the median must match exactly.
        mismatched |= any(
            abs(d) >= (0.01 if k == "mean_sequence_length" else 1e-9) for k, d in diff.items()
        )

    args.results.parent.mkdir(parents=True, exist_ok=True)
    args.results.write_text(json.dumps(results, indent=2) + "\n")
    print(f"wrote {args.results}")
    if mismatched:
        print("statistics differ from TIGER Table 6", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
