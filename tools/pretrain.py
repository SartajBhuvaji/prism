"""Pretrain one decoder-only generator across Amazon 2023 categories, then test it in domain and
zero-shot on the 2014 benchmarks.

    python tools/pretrain.py --config configs/pretrain/decoder-5m.yaml

Needs the embed extra, the pretraining data (tools/build_pretrain_data.py), and for the zero-shot
test the processed 2014 data with the v0.2 semantic IDs (a23-products-L4). Training streams
batches from the flat sequence arrays (prism.train.stream), checks validation Recall@10 on a
fixed sample of sequences every ``eval_every`` steps and keeps the best checkpoint.

Then, with the best checkpoint:

- In domain: Recall/NDCG on the test item of a seeded sample of sequences per category, against
  the full pretraining catalog.
- Zero-shot: Recall/NDCG on every test user of the 2014 Beauty, Sports and Toys benchmarks,
  against each benchmark's own catalog. Their categories were left out of pretraining. Their
  items carry the same four v0.2 codes; the fifth code separates collisions within the
  benchmark's catalog, as in pretraining.

Saves the checkpoint to models/pretrain/<name>/ and writes results/pretrain/<name>.json.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from prism import env as env_module
from prism.data import amazon
from prism.data import amazon2023_5core as fivecore
from prism.decode.beam import Catalog
from prism.models.decoder import build, save
from prism.models.tiger import count_parameters
from prism.models.vocab import SIDVocab
from prism.train.examples import encode, evaluation_examples
from prism.train.stream import SequenceExamples
from prism.train.tiger import TrainConfig, evaluate_prompts, train_batches

ROOT = Path(__file__).resolve().parent.parent
BENCHMARKS = ("beauty", "sports", "toys")
BENCHMARK_TOKENIZER = "a23-products-L4"


def sample_sequences(
    data: fivecore.Sequences, per_category: int, rng: np.random.Generator
) -> dict[int, np.ndarray]:
    out = {}
    for c in np.unique(data.category):
        members = np.flatnonzero(data.category == c)
        out[int(c)] = np.sort(rng.choice(members, min(per_category, len(members)), replace=False))
    return out


def main() -> int:
    import torch

    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--max-steps", type=int, help="override train.max_steps, for smoke tests")
    parser.add_argument(
        "--eval-users", type=int, help="test this many users per set only, for smoke tests"
    )
    parser.add_argument("--no-zero-shot", action="store_true", help="skip the 2014 benchmarks")
    args = parser.parse_args()
    sys.stdout.reconfigure(line_buffering=True)  # type: ignore[union-attr]
    cfg = yaml.safe_load(args.config.read_text())
    model_cfg = dict(cfg["model"])
    eval_cfg = cfg["eval"]

    data_dir = ROOT / "data/processed/amazon2023-5core" / cfg["data"]
    data = fivecore.load(data_dir, mmap=False)
    if data.stats["user_buckets"] != model_cfg["user_buckets"]:
        raise ValueError("the data's user buckets differ from the model's")
    vocab = SIDVocab(
        levels=data.stats["levels"],
        codebook_size=data.stats["codebook_size"],
        user_buckets=model_cfg["user_buckets"],
    )
    stream = SequenceExamples(data, vocab, cfg.get("max_history", 20))
    train_cfg = TrainConfig(**cfg["train"], seed=cfg["seed"])
    if args.max_steps:
        train_cfg = TrainConfig(**{**train_cfg.__dict__, "max_steps": args.max_steps})

    torch.manual_seed(cfg["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build(vocab, model_cfg).to(device)
    print(
        f"{cfg['name']}: {count_parameters(model):,} parameters, vocab {vocab.size}, "
        f"device {device}; {len(data):,} sequences, {len(stream):,} training examples, "
        f"{len(data.sids):,} items"
    )
    start = time.time()
    catalog = Catalog(data.sids.astype(np.int64), vocab)
    print(f"catalog built in {time.time() - start:.0f}s")

    rng = np.random.default_rng(cfg["seed"])
    valid_seqs = np.sort(rng.choice(len(data), min(train_cfg.eval_users, len(data)), replace=False))
    valid_prompts, valid_targets = stream.evaluation("valid", valid_seqs)
    batches = stream.epochs(
        np.random.default_rng(cfg["seed"] + 1),
        train_cfg.batch_size,
        length_buckets=cfg.get("length_buckets", 1),
    )
    start = time.time()
    model, history, curve = train_batches(
        model, batches, valid_prompts, valid_targets, catalog, train_cfg
    )
    batches.close()  # type: ignore[attr-defined]
    train_seconds = time.time() - start
    examples_seen = (history[-1]["step"] if history else 0) * train_cfg.batch_size

    beams, ks = eval_cfg["beams"], eval_cfg["ks"]
    per_category = args.eval_users or eval_cfg["users_per_category"]
    in_domain: dict[str, Any] = {}
    for c, seqs in sample_sequences(
        data, per_category, np.random.default_rng(cfg["seed"] + 2)
    ).items():
        name = data.stats["categories"][c]
        prompts, targets = stream.evaluation("test", seqs)
        in_domain[name] = evaluate_prompts(model, prompts, targets, catalog, beams, ks)
        m = in_domain[name]
        print(f"in-domain {name}: recall@10 {m['recall@10']:.4f} ndcg@10 {m['ndcg@10']:.4f}")
    weights = np.array([in_domain[n]["users"] for n in in_domain])
    in_domain_mean = {
        k: round(float(np.average([in_domain[n][k] for n in in_domain], weights=weights)), 6)
        for k in (*[f"recall@{k}" for k in ks], *[f"ndcg@{k}" for k in ks], "validity")
    }

    zero_shot: dict[str, Any] = {}
    if not args.no_zero_shot:
        for bench in BENCHMARKS:
            bench_dir = ROOT / "data/processed/amazon2014" / bench
            sequences = amazon.load_sequences(bench_dir)
            sids = np.load(bench_dir / "semantic_ids" / f"{BENCHMARK_TOKENIZER}.npy")
            test = evaluation_examples(sequences, "test")
            if args.eval_users:
                test = test[: args.eval_users]
            prompts = [encode(e, sids, vocab)[0] for e in test]
            targets = [e.target for e in test]
            zero_shot[bench] = evaluate_prompts(
                model, prompts, targets, Catalog(sids, vocab), beams, ks
            )
            m = zero_shot[bench]
            print(f"zero-shot {bench}: recall@10 {m['recall@10']:.4f} ndcg@10 {m['ndcg@10']:.4f}")

    out_dir = ROOT / "models/pretrain" / cfg["name"]
    save(model, out_dir)
    (out_dir / "prism_config.yaml").write_text(args.config.read_text())
    np.save(out_dir / "semantic_ids.npy", data.sids)
    report = {
        "name": cfg["name"],
        "config": cfg,
        "max_steps_override": args.max_steps,
        "eval_users_override": args.eval_users,
        "parameters": count_parameters(model),
        "vocab_size": vocab.size,
        "data": {k: v for k, v in data.stats.items() if k != "per_category"},
        "train_examples": len(stream),
        "examples_seen": examples_seen,
        "epochs_seen": round(examples_seen / len(stream), 3),
        "train_seconds": round(train_seconds),
        "environment": env_module.environment(ROOT),
        "history": history,
        "train_curve": curve,
        "in_domain_test": in_domain,
        "in_domain_test_mean": in_domain_mean,
        "zero_shot_test": zero_shot,
    }
    path = ROOT / "results/pretrain" / f"{cfg['name']}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2) + "\n")
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
