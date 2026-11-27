"""Download, sample and embed Amazon Reviews 2023 item metadata for tokenizer training.

    python tools/build_amazon2023_content.py --cap 250000           # every category in the list
    python tools/build_amazon2023_content.py --category Appliances --cap 0   # 0 keeps all items

Per category this writes data/processed/amazon2023/<category>/items.jsonl and float16 embedding
shards under .../embeddings/, both gitignored. Encoding resumes from the last finished shard.
Counts and timings go to results/data/amazon2023.json.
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
from prism.tokenizer.store import EmbeddingStore
from prism.tokenizer.text import item_text

ROOT = Path(__file__).resolve().parent.parent


def counting(items: Iterator[dict[str, Any]], seen: list[int]) -> Iterator[dict[str, Any]]:
    for item in items:
        seen[0] += 1
        yield item


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--category", nargs="+", choices=amazon2023.CATEGORIES)
    parser.add_argument("--cap", type=int, default=250_000, help="items per category; 0 for all")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--raw", type=Path, default=ROOT / "data/raw/amazon2023")
    parser.add_argument("--out", type=Path, default=ROOT / "data/processed/amazon2023")
    parser.add_argument("--results", type=Path, default=ROOT / "results/data/amazon2023.json")
    args = parser.parse_args()

    encoder = encoder_module.Encoder()
    results: dict[str, Any] = json.loads(args.results.read_text()) if args.results.exists() else {}
    for category in args.category or amazon2023.CATEGORIES:
        path = amazon2023.download(category, args.raw)
        out = args.out / category
        out.mkdir(parents=True, exist_ok=True)

        start = time.time()
        seen = [0]
        items = amazon2023.sample(
            counting(amazon2023.iter_items(path), seen), args.cap or None, seed=args.seed
        )
        total = seen[0]
        with (out / "items.jsonl").open("w", encoding="utf-8") as f:
            for item in items:
                f.write(json.dumps(item) + "\n")
        read_seconds = time.time() - start

        start = time.time()
        meta = {
            "model": encoder.model,
            "revision": encoder.revision,
            "max_length": encoder.max_length,
            "dataset_revision": amazon2023.REVISION,
            "cap": args.cap,
            "seed": args.seed,
        }

        def progress(done: int, count: int, category: str = category, t0: float = start) -> None:
            rate = done / max(time.time() - t0, 1e-9)
            print(f"{category}: {done}/{count} encoded, {rate:.0f} items/s", flush=True)

        EmbeddingStore(out / "embeddings").write(
            [item_text(item) for item in items], encoder.encode, meta, progress=progress
        )
        results[category] = {
            "items_with_title": total,
            "sampled": len(items),
            "cap": args.cap,
            "seed": args.seed,
            "dataset_revision": amazon2023.REVISION,
            "read_seconds": round(read_seconds),
            "encode_seconds": round(time.time() - start),
        }
        print(f"{category}: kept {len(items)} of {total} titled items", flush=True)
        args.results.parent.mkdir(parents=True, exist_ok=True)
        args.results.write_text(json.dumps(results, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
