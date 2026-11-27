"""Compare projections before residual k-means: collisions and code usage per category.

    python tools/sweep_tokenizer_projection.py

Uses the cached embeddings from tools/train_tokenizer.py. Fits each variant on all three
categories together (3 levels of 256 codes, seed 0) and writes results/tokenizer/projection_sweep.json.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from prism.data import amazon
from prism.tokenizer.semantic_ids import codebook_stats, collision_stats
from prism.tokenizer.tokenizer import SemanticIDTokenizer, TokenizerConfig

ROOT = Path(__file__).resolve().parent.parent
VARIANTS: list[tuple[str, int | None, bool]] = [
    ("raw", None, False),
    ("pca-128", 128, False),
    ("pca-64", 64, False),
    ("pca-48", 48, False),
    ("pca-32", 32, False),
    ("whiten-64", 64, True),
    ("whiten-32", 32, True),
]


def main() -> int:
    data = ROOT / "data/processed/amazon2014"
    embeddings = {c: np.load(data / c / "embeddings.npy") for c in amazon.CATEGORIES}
    train = np.concatenate(list(embeddings.values()))
    results: dict[str, Any] = {"trained_on": list(embeddings), "variants": {}}
    for name, dim, whiten in VARIANTS:
        start = time.time()
        config = TokenizerConfig(projection_dim=dim, whiten=whiten)
        tokenizer = SemanticIDTokenizer.fit(train, config)
        row: dict[str, Any] = {
            "projection_dim": dim,
            "whiten": whiten,
            "explained_variance_ratio": round(tokenizer.projection.explained_variance_ratio, 4),
            "fit_seconds": round(time.time() - start, 1),
            "categories": {},
        }
        for category, vectors in embeddings.items():
            codes = tokenizer.codes(vectors)
            row["categories"][category] = {
                "collisions": collision_stats(codes),
                "perplexity": [lvl["perplexity"] for lvl in codebook_stats(codes, 256)],
            }
        results["variants"][name] = row
        rates = {c: v["collisions"]["collision_rate"] for c, v in row["categories"].items()}
        print(f"{name:10s} variance kept {row['explained_variance_ratio']:.3f}  collisions {rates}")

    path = ROOT / "results/tokenizer/projection_sweep.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(results, indent=2) + "\n")
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
