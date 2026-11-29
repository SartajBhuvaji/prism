"""Download, sample and embed Amazon Reviews 2023 item metadata for tokenizer training.

    python tools/build_amazon2023_content.py --cap 250000           # the 8 held-out categories
    python tools/build_amazon2023_content.py --category Appliances --cap 0   # 0 keeps all items
    python tools/build_amazon2023_content.py --products --cap 0 --stage read  # every product
    python tools/build_amazon2023_content.py --products --cap 0 --stage encode --batch-size 256

Two stages per category. ``read`` downloads the raw file and writes items.jsonl, asins.txt and
items.json (counts); it needs no GPU, so several read processes can run side by side on
different categories. ``encode`` writes float16 embedding shards under embeddings/, one shard in
memory at a time, and resumes from the last finished shard. The default runs both. Two encode
processes on disjoint categories can share a GPU and the results file.

With a cap, items are the ``cap`` with the smallest seeded hashes, in ASIN order. With ``--cap 0``
every titled item is kept, in file order, and output goes to data/processed/amazon2023-full/ and
results/data/amazon2023_full.json, so the capped data under data/processed/amazon2023/ (and
results/data/amazon2023.json) is never overwritten. Everything under data/ is gitignored.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from prism.data import amazon2023
from prism.tokenizer import encoder as encoder_module
from prism.tokenizer.store import SHARD_SIZE, EmbeddingStore
from prism.tokenizer.text import item_text

ROOT = Path(__file__).resolve().parent.parent


def counting(items: Iterator[dict[str, Any]], seen: list[int]) -> Iterator[dict[str, Any]]:
    for item in items:
        seen[0] += 1
        yield item


def read(
    category: str, raw: Path, out: Path, cap: int, seed: int, drop_raw: bool
) -> dict[str, Any]:
    """Write items.jsonl and asins.txt for a category, unless a finished read matches."""
    done = out / "items.json"
    expected = {"cap": cap, "seed": seed, "dataset_revision": amazon2023.REVISION}
    if done.exists():
        info: dict[str, Any] = json.loads(done.read_text())
        if {k: info.get(k) for k in expected} == expected:
            return info
    out.mkdir(parents=True, exist_ok=True)
    path = amazon2023.download(category, raw)
    start = time.time()
    seen = [0]
    items = counting(amazon2023.iter_items(path), seen)
    kept = 0
    items_part, asins_part = out / "items.jsonl.part", out / "asins.txt.part"
    with (
        items_part.open("w", encoding="utf-8") as items_file,
        asins_part.open("w", encoding="utf-8") as asins_file,
    ):
        for item in amazon2023.sample(items, cap, seed=seed) if cap else items:
            items_file.write(json.dumps(item) + "\n")
            asins_file.write(item["asin"] + "\n")
            kept += 1
    items_part.rename(out / "items.jsonl")
    asins_part.rename(out / "asins.txt")
    info = {
        **expected,
        "items_with_title": seen[0],
        "sampled": kept,
        "raw_bytes": path.stat().st_size,
        "read_seconds": round(time.time() - start),
    }
    done.write_text(json.dumps(info, indent=2) + "\n")
    if drop_raw:
        path.unlink()
    print(f"{category}: kept {kept} of {seen[0]} titled items", flush=True)
    return info


def text_batches(items_path: Path, size: int) -> Iterator[list[str]]:
    batch: list[str] = []
    with items_path.open(encoding="utf-8") as f:
        for line in f:
            batch.append(item_text(json.loads(line)))
            if len(batch) == size:
                yield batch
                batch = []
    if batch:
        yield batch


def encode(category: str, out: Path, encoder: encoder_module.Encoder, info: dict[str, Any]) -> int:
    start = time.time()
    meta = {
        "model": encoder.model,
        "revision": encoder.revision,
        "max_length": encoder.max_length,
        "dataset_revision": amazon2023.REVISION,
        "cap": info["cap"],
        "seed": info["seed"],
    }

    def progress(done: int, count: int) -> None:
        rate = done / max(time.time() - start, 1e-9)
        print(f"{category}: {done}/{count} encoded, {rate:.0f} items/s", flush=True)

    EmbeddingStore(out / "embeddings").write_batches(
        text_batches(out / "items.jsonl", SHARD_SIZE),
        info["sampled"],
        encoder.encode,
        meta,
        progress=progress,
    )
    return round(time.time() - start)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--category", nargs="+", choices=amazon2023.ALL_CATEGORIES)
    group.add_argument(
        "--products", action="store_true", help="every product category (see NOT_PRODUCTS)"
    )
    parser.add_argument("--cap", type=int, default=250_000, help="items per category; 0 for all")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--stage", choices=("read", "encode", "all"), default="all")
    parser.add_argument("--batch-size", type=int, default=64, help="encoder batch size")
    parser.add_argument(
        "--drop-raw", action="store_true", help="delete each raw file once it has been read"
    )
    parser.add_argument("--raw", type=Path, default=ROOT / "data/raw/amazon2023")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--results", type=Path)
    args = parser.parse_args()
    suffix = "" if args.cap else "-full"
    out_root = args.out or ROOT / f"data/processed/amazon2023{suffix}"
    results_path = args.results or ROOT / f"results/data/amazon2023{suffix.replace('-', '_')}.json"
    if args.products:
        categories = amazon2023.PRODUCT_CATEGORIES
    else:
        categories = tuple(args.category or amazon2023.CATEGORIES)

    if args.stage == "read":
        for category in categories:
            read(category, args.raw, out_root / category, args.cap, args.seed, args.drop_raw)
        return 0

    encoder = encoder_module.Encoder(batch_size=args.batch_size)
    for category in categories:
        out = out_root / category
        if args.stage == "encode" and not (out / "items.json").exists():
            raise SystemExit(f"{category}: no items.json; run --stage read first")
        info = read(category, args.raw, out, args.cap, args.seed, args.drop_raw)
        encode_seconds = encode(category, out, encoder, info)
        # Read again just before writing: another encode process may share this file.
        results: dict[str, Any] = (
            json.loads(results_path.read_text()) if results_path.exists() else {}
        )
        results[category] = {
            "items_with_title": info["items_with_title"],
            "sampled": info["sampled"],
            "cap": args.cap,
            "seed": args.seed,
            "dataset_revision": amazon2023.REVISION,
            "read_seconds": info["read_seconds"],
            "encode_seconds": encode_seconds,
        }
        results_path.parent.mkdir(parents=True, exist_ok=True)
        results_path.write_text(json.dumps(results, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
