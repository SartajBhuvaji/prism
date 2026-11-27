"""Train a residual k-means tokenizer on Amazon 2014 item text and report its codebook statistics.

    python tools/train_tokenizer.py --name all3 --train beauty sports toys
    python tools/train_tokenizer.py --name no-beauty --train sports toys
    python tools/train_tokenizer.py --name beauty-only --train beauty

Needs the embed extra and the processed data from tools/prepare_amazon.py. Item embeddings are
cached next to the processed data. Each run saves the tokenizer to models/tokenizers/<name>/,
the semantic IDs of every category to data/processed/amazon2014/<category>/semantic_ids/<name>.npy,
and the statistics for every category, including ones it was not trained on, to
results/tokenizer/<name>.json.
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from prism.data import amazon
from prism.tokenizer import encoder as encoder_module
from prism.tokenizer.semantic_ids import add_disambiguation, codebook_stats, collision_stats
from prism.tokenizer.text import item_text
from prism.tokenizer.tokenizer import SemanticIDTokenizer, TokenizerConfig

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data/processed/amazon2014"


def embeddings_for(category: str, encoder: encoder_module.Encoder) -> np.ndarray[Any, Any]:
    cache = DATA / category / "embeddings.npy"
    meta = DATA / category / "embeddings.json"
    expected = {
        "model": encoder.model,
        "revision": encoder.revision,
        "max_length": encoder.max_length,
    }
    if cache.exists() and meta.exists() and json.loads(meta.read_text()) == expected:
        cached: np.ndarray[Any, Any] = np.load(cache)
        return cached
    items = amazon.load_items(DATA / category)
    start = time.time()
    vectors = encoder.encode([item_text(item) for item in items])
    print(f"{category}: encoded {len(items)} items in {time.time() - start:.0f}s")
    np.save(cache, vectors)
    meta.write_text(json.dumps(expected, indent=2) + "\n")
    return vectors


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


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--name", required=True)
    parser.add_argument("--train", nargs="+", choices=list(amazon.CATEGORIES), required=True)
    parser.add_argument("--levels", type=int, default=3)
    parser.add_argument("--codebook-size", type=int, default=256)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--projection-dim", type=int, default=64, help="0 keeps raw embeddings")
    parser.add_argument("--whiten", action="store_true")
    args = parser.parse_args()

    encoder = encoder_module.Encoder()
    embeddings = {c: embeddings_for(c, encoder) for c in amazon.CATEGORIES}

    config = TokenizerConfig(
        levels=args.levels,
        codebook_size=args.codebook_size,
        seed=args.seed,
        projection_dim=args.projection_dim or None,
        whiten=args.whiten,
        trained_on=[f"amazon2014/{c}" for c in args.train],
    )
    start = time.time()
    tokenizer = SemanticIDTokenizer.fit(np.concatenate([embeddings[c] for c in args.train]), config)
    fit_seconds = time.time() - start
    tokenizer.save(ROOT / "models/tokenizers" / args.name)

    report: dict[str, Any] = {
        "name": args.name,
        "config": config.__dict__ | {"trained_on": config.trained_on},
        "fit_seconds": round(fit_seconds, 1),
        "explained_variance_ratio": round(tokenizer.projection.explained_variance_ratio, 4),
        "environment": environment(),
        "categories": {},
    }
    for category, vectors in embeddings.items():
        codes = tokenizer.codes(vectors)
        out = DATA / category / "semantic_ids" / f"{args.name}.npy"
        out.parent.mkdir(exist_ok=True)
        np.save(out, add_disambiguation(codes))
        report["categories"][category] = {
            "in_training_data": category in args.train,
            "codebooks": codebook_stats(codes, args.codebook_size),
            "collisions": collision_stats(codes),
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
