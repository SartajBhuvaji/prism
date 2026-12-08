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
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import yaml

from prism import env as env_module
from prism.bench.metrics import ndcg_at_k, recall_at_k
from prism.data import amazon
from prism.data import amazon2023_5core as fivecore
from prism.data.amazon2023 import BENCHMARK_DOMAINS
from prism.decode.beam import Catalog
from prism.models.decoder import build, save
from prism.models.tiger import count_parameters
from prism.models.vocab import SIDVocab
from prism.train.examples import encode, evaluation_examples
from prism.train.stream import SequenceExamples
from prism.train.tiger import TrainConfig, evaluate_prompts, train_batches

if TYPE_CHECKING:
    from transformers import PreTrainedModel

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
        "--accumulate",
        type=int,
        help="override train.accumulate: micro-batches per step (1 on a GPU with room for the "
        "whole batch). The batch size and the result are the same; only memory and speed change.",
    )
    parser.add_argument(
        "--eval-users", type=int, help="test this many users per set only, for smoke tests"
    )
    parser.add_argument("--no-zero-shot", action="store_true", help="skip the 2014 benchmarks")
    parser.add_argument(
        "--eval-only",
        action="store_true",
        help="test the saved checkpoint again and update the test sections of its results file",
    )
    args = parser.parse_args()
    sys.stdout.reconfigure(line_buffering=True)  # type: ignore[union-attr]
    cfg = yaml.safe_load(args.config.read_text())
    model_cfg = dict(cfg["model"])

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
    if args.accumulate:
        train_cfg = TrainConfig(**{**train_cfg.__dict__, "accumulate": args.accumulate})
        train_cfg.micro_batch_size()  # fails early if it does not divide the batch
    if args.max_steps:
        train_cfg = TrainConfig(**{**train_cfg.__dict__, "max_steps": args.max_steps})

    torch.manual_seed(cfg["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = ROOT / "models/pretrain" / cfg["name"]
    path = ROOT / "results/pretrain" / f"{cfg['name']}.json"
    if args.eval_only:
        from transformers import AutoModelForCausalLM

        model = AutoModelForCausalLM.from_pretrained(out_dir).to(device)
    else:
        model = build(vocab, model_cfg).to(device)
        if cfg.get("gradient_checkpointing", False):
            # Recompute each layer's activations in the backward pass: same result, less memory,
            # about a third slower. For a model whose activations do not fit at the batch size.
            model.gradient_checkpointing_enable()
    print(
        f"{cfg['name']}: {count_parameters(model):,} parameters, vocab {vocab.size}, "
        f"device {device}; {len(data):,} sequences, {len(stream):,} training examples, "
        f"{len(data.sids):,} items"
    )
    start = time.time()
    catalog = Catalog(data.sids.astype(np.int64), vocab)
    print(f"catalog built in {time.time() - start:.0f}s")

    if args.eval_only:
        report = json.loads(path.read_text())
        report["eval_environment"] = env_module.environment(ROOT)
    else:
        rng = np.random.default_rng(cfg["seed"])
        valid_seqs = np.sort(
            rng.choice(len(data), min(train_cfg.eval_users, len(data)), replace=False)
        )
        valid_prompts, valid_targets = stream.evaluation("valid", valid_seqs)
        batches = stream.epochs(
            np.random.default_rng(cfg["seed"] + 1),
            train_cfg.micro_batch_size(),
            length_buckets=cfg.get("length_buckets", 1) * train_cfg.accumulate,
        )
        start = time.time()
        model, history, curve = train_batches(
            model, batches, valid_prompts, valid_targets, catalog, train_cfg
        )
        batches.close()
        train_seconds = time.time() - start
        examples_seen = (history[-1]["step"] if history else 0) * train_cfg.batch_size
        save(model, out_dir)
        (out_dir / "prism_config.yaml").write_text(args.config.read_text())
        np.save(out_dir / "semantic_ids.npy", data.sids)
        report = {
            "name": cfg["name"],
            "config": cfg,
            "max_steps_override": args.max_steps,
            "accumulate_override": args.accumulate,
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
        }

    report |= test(model, data, stream, catalog, vocab, cfg, args.eval_users, args.no_zero_shot)
    report["eval_users_override"] = args.eval_users
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2) + "\n")
    print(f"wrote {path}")
    return 0


def popularity(ranked: list[int], targets: Sequence[int], ks: Sequence[int]) -> dict[str, float]:
    """Recall and NDCG of one fixed ranking for every user."""
    lists = [ranked] * len(targets)
    out = {f"recall@{k}": recall_at_k(lists, list(targets), k) for k in ks}
    return out | {f"ndcg@{k}": ndcg_at_k(lists, list(targets), k) for k in ks}


def top_items(items: np.ndarray, n_items: int, k: int) -> list[int]:
    counts = np.bincount(items, minlength=n_items)
    return [int(i) for i in np.argsort(-counts, kind="stable")[:k]]


def test(
    model: PreTrainedModel,
    data: fivecore.Sequences,
    stream: SequenceExamples,
    catalog: Catalog,
    vocab: SIDVocab,
    cfg: dict[str, Any],
    eval_users: int | None,
    no_zero_shot: bool,
) -> dict[str, Any]:
    """In-domain and zero-shot test results, each with a most-popular baseline.

    In domain, the baseline ranks the category's items by how often they appear in the training
    parts of its sequences. The zero-shot baseline ranks the benchmark's items by their counts
    in its own training parts, so unlike the model it has seen the benchmark. Zero-shot decoding
    runs both unconstrained and constrained to the benchmark's catalog: few benchmark items share
    their first three codes with any pretraining item, so unconstrained beams rarely land on one.
    """
    eval_cfg = cfg["eval"]
    beams, ks = eval_cfg["beams"], eval_cfg["ks"]
    per_category = eval_users or eval_cfg["users_per_category"]
    lengths = np.diff(data.offsets)
    seq_of = np.repeat(np.arange(len(data)), lengths)
    in_train = np.arange(len(data.items)) - data.offsets[seq_of] < lengths[seq_of] - 2
    in_domain: dict[str, Any] = {}
    baseline: dict[str, Any] = {}
    samples = sample_sequences(data, per_category, np.random.default_rng(cfg["seed"] + 2))
    for c, seqs in samples.items():
        name = data.stats["categories"][c]
        prompts, targets = stream.evaluation("test", seqs)
        in_domain[name] = evaluate_prompts(model, prompts, targets, catalog, beams, ks)
        rows = in_train & (data.category[seq_of] == c)
        baseline[name] = popularity(
            top_items(np.asarray(data.items)[rows], len(data.sids), max(ks)), targets, ks
        )
        m, b = in_domain[name], baseline[name]
        print(
            f"in-domain {name}: recall@10 {m['recall@10']:.4f} ndcg@10 {m['ndcg@10']:.4f} "
            f"(most popular: recall@10 {b['recall@10']:.4f})"
        )
    weights = np.array([in_domain[n]["users"] for n in in_domain])
    metric_names = (*[f"recall@{k}" for k in ks], *[f"ndcg@{k}" for k in ks])

    def mean(results: dict[str, Any], names: Sequence[str]) -> dict[str, float]:
        return {
            k: round(float(np.average([results[n][k] for n in results], weights=weights)), 6)
            for k in names
        }

    out: dict[str, Any] = {
        "in_domain_test": in_domain,
        "in_domain_test_mean": mean(in_domain, (*metric_names, "validity")),
        "in_domain_most_popular": baseline,
        "in_domain_most_popular_mean": mean(baseline, metric_names),
    }
    seen = [c for d in BENCHMARK_DOMAINS.values() for c in d if c in data.stats["categories"]]
    if no_zero_shot or seen:
        # A model pretrained on a benchmark's domain is not zero-shot on it, and the 2023 release
        # holds many of the 2014 benchmarks' reviews, so the test would leak.
        if seen and not no_zero_shot:
            print(f"no zero-shot test: pretrained on {', '.join(seen)}")
        return out
    zero_shot: dict[str, Any] = {}
    for bench in BENCHMARKS:
        bench_dir = ROOT / "data/processed/amazon2014" / bench
        sequences = amazon.load_sequences(bench_dir)
        sids = np.load(bench_dir / "semantic_ids" / f"{BENCHMARK_TOKENIZER}.npy")
        test_examples = evaluation_examples(sequences, "test")
        if eval_users:
            test_examples = test_examples[:eval_users]
        prompts = [encode(e, sids, vocab)[0] for e in test_examples]
        targets = [e.target for e in test_examples]
        bench_catalog = Catalog(sids, vocab)
        train_items = np.concatenate(
            [np.asarray(v[:-2], dtype=np.int64) for v in sequences.values()]
        )
        zero_shot[bench] = {
            "unconstrained": evaluate_prompts(model, prompts, targets, bench_catalog, beams, ks),
            "constrained": evaluate_prompts(
                model, prompts, targets, bench_catalog, beams, ks, constrained=True
            ),
            "most_popular": popularity(top_items(train_items, len(sids), max(ks)), targets, ks),
        }
        z = zero_shot[bench]
        print(
            f"zero-shot {bench}: recall@10 unconstrained {z['unconstrained']['recall@10']:.4f}, "
            f"constrained {z['constrained']['recall@10']:.4f}, "
            f"most popular {z['most_popular']['recall@10']:.4f}"
        )
    out["zero_shot_test"] = zero_shot
    return out


if __name__ == "__main__":
    sys.exit(main())
