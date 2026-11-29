"""Train a residual k-means tokenizer and report its codebook statistics.

    python tools/train_tokenizer.py --name all3 --train beauty sports toys
    python tools/train_tokenizer.py --name no-beauty --train sports toys
    python tools/train_tokenizer.py --name a23-8 --train amazon2023/all --fit-sample 1000000
    python tools/train_tokenizer.py --name a23-products-L4 --train amazon2023-full/products \
        --fit-sample 300000

Sources are Amazon 2014 benchmark categories (``beauty``, ``sports``, ``toys``, also written
``amazon2014/beauty``) and Amazon 2023 content categories built by
tools/build_amazon2023_content.py: capped samples (``amazon2023/Appliances``, or
``amazon2023/all`` for the 8 held-out categories) and full categories (``amazon2023-full/Toys_and_Games``,
``amazon2023-full/products`` for every product category, ``amazon2023-full/broad`` for every
product category except those covering the three benchmarks).

Each run saves the tokenizer to models/tokenizers/<name>/ and the semantic IDs of the three 2014
categories to data/processed/amazon2014/<category>/semantic_ids/<name>.npy. It reports codebook
statistics for the training content and for each 2014 category, whether or not it was trained
on, to results/tokenizer/<name>.json. Needs the embed extra for 2014 embeddings not yet cached.
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

import numpy as np

from prism.data import amazon, amazon2023
from prism.tokenizer import encoder as encoder_module
from prism.tokenizer.rkmeans import FloatArray
from prism.tokenizer.semantic_ids import add_disambiguation, codebook_stats, collision_stats
from prism.tokenizer.store import EmbeddingStore
from prism.tokenizer.text import item_text
from prism.tokenizer.tokenizer import SemanticIDTokenizer, TokenizerConfig

ROOT = Path(__file__).resolve().parent.parent
DATA_2014 = ROOT / "data/processed/amazon2014"
DATA_2023 = {
    "amazon2023": ROOT / "data/processed/amazon2023",
    "amazon2023-full": ROOT / "data/processed/amazon2023-full",
}
GROUPS = {
    "amazon2023/all": ("amazon2023", amazon2023.CATEGORIES),
    "amazon2023-full/products": ("amazon2023-full", amazon2023.PRODUCT_CATEGORIES),
    "amazon2023-full/broad": ("amazon2023-full", amazon2023.BROAD_CATEGORIES),
}


def embeddings_2014(category: str, encoder: encoder_module.Encoder) -> FloatArray:
    cache = DATA_2014 / category / "embeddings.npy"
    meta = DATA_2014 / category / "embeddings.json"
    expected = {
        "model": encoder.model,
        "revision": encoder.revision,
        "max_length": encoder.max_length,
    }
    if cache.exists() and meta.exists() and json.loads(meta.read_text()) == expected:
        cached: FloatArray = np.load(cache)
        return cached
    items = amazon.load_items(DATA_2014 / category)
    start = time.time()
    vectors = encoder.encode([item_text(item) for item in items])
    print(f"{category}: encoded {len(items)} items in {time.time() - start:.0f}s")
    np.save(cache, vectors)
    meta.write_text(json.dumps(expected, indent=2) + "\n")
    return vectors


def expand(sources: list[str]) -> list[str]:
    out = []
    for source in sources:
        if source in amazon.CATEGORIES:
            out.append(f"amazon2014/{source}")
        elif source in GROUPS:
            dataset, categories = GROUPS[source]
            out += [f"{dataset}/{c}" for c in categories]
        else:
            out.append(source)
    for source in out:
        dataset, _, category = source.partition("/")
        known = amazon.CATEGORIES if dataset == "amazon2014" else amazon2023.ALL_CATEGORIES
        if dataset not in ("amazon2014", *DATA_2023) or category not in known:
            raise SystemExit(f"unknown source {source}")
    return out


def domain_in_training(category: str, sources: list[str]) -> bool:
    """Whether the tokenizer saw the benchmark itself or a 2023 category covering it."""
    covering = {f"{d}/{c}" for d in DATA_2023 for c in amazon2023.BENCHMARK_DOMAINS[category]}
    return f"amazon2014/{category}" in sources or bool(covering & set(sources))


def environment() -> dict[str, Any]:
    env: dict[str, Any] = {"python": platform.python_version(), "numpy": np.__version__}
    try:
        import torch
        import transformers

        env["torch"] = torch.__version__
        env["transformers"] = transformers.__version__
        if torch.cuda.is_available():
            env["gpu"] = torch.cuda.get_device_name(0)
            env["cuda"] = torch.version.cuda
    except ImportError:
        pass
    return env


def summary(tokenizer: SemanticIDTokenizer, codes: np.ndarray[Any, Any]) -> dict[str, Any]:
    return {
        "codebooks": codebook_stats(codes, tokenizer.config.codebook_size),
        "collisions": collision_stats(codes),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--name", required=True)
    parser.add_argument("--train", nargs="+", required=True)
    parser.add_argument("--levels", type=int, default=4)
    parser.add_argument("--codebook-size", type=int, default=256)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--projection-dim", type=int, default=64, help="0 keeps raw embeddings")
    parser.add_argument("--whiten", action="store_true")
    parser.add_argument("--fit-sample", type=int, help="fit codebooks on about this many items")
    args = parser.parse_args()
    sources = expand(args.train)

    encoder = encoder_module.Encoder()
    benchmark = {c: embeddings_2014(c, encoder) for c in amazon.CATEGORIES}

    def source_chunks(source: str) -> Callable[[], Iterable[FloatArray]]:
        dataset, _, category = source.partition("/")
        if dataset == "amazon2014":
            return lambda: [benchmark[category]]
        return EmbeddingStore(DATA_2023[dataset] / category / "embeddings").chunks

    readers = [source_chunks(s) for s in sources]

    def chunks() -> Iterable[FloatArray]:
        for read in readers:
            yield from read()

    config = TokenizerConfig(
        levels=args.levels,
        codebook_size=args.codebook_size,
        seed=args.seed,
        projection_dim=args.projection_dim or None,
        whiten=args.whiten,
        trained_on=sources,
    )
    start = time.time()
    tokenizer = SemanticIDTokenizer.fit_chunks(chunks, config, fit_sample=args.fit_sample)
    fit_seconds = time.time() - start
    tokenizer.save(ROOT / "models/tokenizers" / args.name)

    training_codes = np.concatenate([tokenizer.codes(c) for c in chunks()])
    report: dict[str, Any] = {
        "name": args.name,
        "config": config.__dict__,
        "fit_sample": args.fit_sample,
        "fit_seconds": round(fit_seconds, 1),
        "explained_variance_ratio": round(tokenizer.projection.explained_variance_ratio, 4),
        "environment": environment(),
        "training_content": {"items": len(training_codes), **summary(tokenizer, training_codes)},
        "categories": {},
    }
    c = report["training_content"]["collisions"]
    print(
        f"{args.name} / training content: {len(training_codes)} items, collision rate {c['collision_rate']}"
    )

    for category, vectors in benchmark.items():
        codes = tokenizer.codes(vectors)
        out = DATA_2014 / category / "semantic_ids" / f"{args.name}.npy"
        out.parent.mkdir(exist_ok=True)
        np.save(out, add_disambiguation(codes))
        report["categories"][category] = {
            "in_training_data": f"amazon2014/{category}" in sources,
            "domain_in_training": domain_in_training(category, sources),
            **summary(tokenizer, codes),
            "residual_mse": [round(m, 5) for m in tokenizer.residual_mse(vectors)],
        }
        c = report["categories"][category]["collisions"]
        used = [lvl["used_codes"] for lvl in report["categories"][category]["codebooks"]]
        print(
            f"{args.name} / {category}: used codes per level {used}, "
            f"collision rate {c['collision_rate']}, largest group {c['largest_group']}"
        )

    path = ROOT / "results/tokenizer" / f"{args.name}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2) + "\n")
    print(f"fit in {fit_seconds:.0f}s; wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
