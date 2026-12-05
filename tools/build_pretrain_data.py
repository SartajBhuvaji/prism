"""Build the cross-category pretraining data from the Amazon 2023 5-core files.

    python tools/build_pretrain_data.py --download --workers 8
    python tools/build_pretrain_data.py --set release --download --workers 8

Downloads the leave-last-out files of the pretraining categories (every product category with
5-core data except those covering the 2014 benchmarks; with --set release, every product category
with 5-core data, named release by default) into data/raw/amazon2023/, and writes the
dataset to data/processed/amazon2023-5core/<name>/ (see prism.data.amazon2023_5core). Needs the
v0.2 codes of every 2023 product in data/processed/amazon2023-full-codes/codes/, from the
experiment artefacts repo. Memory grows with --workers: the largest category, Clothing, takes
several GB on its own.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from prism.data import amazon2023_5core as fivecore

ROOT = Path(__file__).resolve().parent.parent


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--set", choices=("pretrain", "release"), default="pretrain")
    parser.add_argument("--name", help="output folder name; defaults to the --set value")
    parser.add_argument(
        "--categories",
        help="comma-separated categories instead of the pretraining set, for tests",
    )
    parser.add_argument("--raw", type=Path, default=ROOT / "data/raw/amazon2023")
    parser.add_argument(
        "--codes", type=Path, default=ROOT / "data/processed/amazon2023-full-codes/codes"
    )
    parser.add_argument("--out", type=Path, default=ROOT / "data/processed/amazon2023-5core")
    parser.add_argument("--user-buckets", type=int, default=2000)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    sys.stdout.reconfigure(line_buffering=True)  # type: ignore[union-attr]

    sets = {"pretrain": fivecore.PRETRAIN_CATEGORIES, "release": fivecore.RELEASE_CATEGORIES}
    categories = args.categories.split(",") if args.categories else list(sets[args.set])
    name = args.name or args.set
    if args.download:
        fivecore.download(categories, args.raw)
    stats = fivecore.build(
        categories, args.raw, args.codes, args.out / name, args.user_buckets, args.workers
    )
    print(
        f"collision rate {stats['collision_rate']}, largest group "
        f"{stats['largest_collision_group']}, {stats['training_examples']:,} training examples"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
