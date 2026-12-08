"""Train and evaluate a generator from a config file: TIGER-style T5, or the decoder-only
model when the config's model section says ``arch: qwen3``.

    python tools/train_tiger.py --config configs/tiger-beauty.yaml
    python tools/train_tiger.py --config configs/decoder-beauty.yaml

Needs the embed extra, the processed Amazon data (tools/prepare_amazon.py) and the semantic IDs
of the configured tokenizer (tools/train_tokenizer.py). Saves the best checkpoint to
models/tiger/<name>/ (models/decoder/<name>/ for the decoder) and writes results/baselines/<name>.json: training history, then validation
and test metrics on all users with the best checkpoint, both unconstrained (TIGER's setup, invalid
IDs dropped) and constrained to real items.

``--seed N`` reruns a config with another seed, as <name>-seed<N>. A config may set
``results_dir`` (default results/baselines) to keep a sweep's results apart.

With ``init: models/pretrain/<name>`` the model starts from a pretrained checkpoint
(tools/pretrain.py) instead of random weights. The model section must then give the checkpoint's
shape, and ``levels`` and ``codebook_size`` so the vocabulary matches it.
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
from prism.decode.beam import Catalog
from prism.models.decoder import build, save
from prism.models.tiger import count_parameters
from prism.models.vocab import SIDVocab
from prism.train.examples import evaluation_examples, training_examples
from prism.train.tiger import TrainConfig, evaluate, train

ROOT = Path(__file__).resolve().parent.parent

# TIGER (arXiv 2305.05065v3), Table 1.
TIGER_TABLE1: dict[str, dict[str, float]] = {
    "beauty": {"recall@5": 0.0454, "ndcg@5": 0.0321, "recall@10": 0.0648, "ndcg@10": 0.0384},
    "sports": {"recall@5": 0.0264, "ndcg@5": 0.0181, "recall@10": 0.0400, "ndcg@10": 0.0225},
    "toys": {"recall@5": 0.0521, "ndcg@5": 0.0371, "recall@10": 0.0712, "ndcg@10": 0.0432},
}


def environment() -> dict[str, Any]:
    return env_module.environment(ROOT)


def main() -> int:
    import torch

    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--max-steps", type=int, help="override train.max_steps, for smoke tests")
    parser.add_argument(
        "--eval-users", type=int, help="evaluate on this many users only, for smoke tests"
    )
    parser.add_argument("--seed", type=int, help="override seed; the run is named <name>-seed<N>")
    args = parser.parse_args()
    sys.stdout.reconfigure(line_buffering=True)  # type: ignore[union-attr]
    cfg = yaml.safe_load(args.config.read_text())
    if args.seed is not None:
        cfg = {**cfg, "seed": args.seed, "name": f"{cfg['name']}-seed{args.seed}"}

    data_dir = ROOT / "data/processed/amazon2014" / cfg["dataset"]
    sequences = amazon.load_sequences(data_dir)
    sids = np.load(data_dir / "semantic_ids" / f"{cfg['tokenizer']}.npy")
    model_cfg = dict(cfg["model"])
    vocab = SIDVocab(
        levels=model_cfg.pop("levels", sids.shape[1]),
        codebook_size=model_cfg.pop("codebook_size", max(256, int(sids.max()) + 1)),
        user_buckets=model_cfg["user_buckets"],
    )
    catalog = Catalog(sids, vocab)
    train_cfg = TrainConfig(**cfg["train"], seed=cfg["seed"])
    if args.max_steps:
        train_cfg = TrainConfig(**{**train_cfg.__dict__, "max_steps": args.max_steps})

    torch.manual_seed(cfg["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build(vocab, model_cfg)
    if cfg.get("init"):
        from transformers import AutoModelForCausalLM

        pretrained = AutoModelForCausalLM.from_pretrained(ROOT / cfg["init"])
        model.load_state_dict(pretrained.state_dict())
        print(f"initialised from {cfg['init']}")
    model = model.to(device)
    print(
        f"{cfg['name']}: {count_parameters(model):,} parameters, vocab {vocab.size}, device {device}"
    )

    train_examples = training_examples(sequences)
    valid = evaluation_examples(sequences, "valid")
    test = evaluation_examples(sequences, "test")
    print(f"{len(train_examples):,} training examples, {len(valid):,} validation and test users")

    start = time.time()
    model, history, curve = train(model, train_examples, valid, sids, vocab, catalog, train_cfg)
    train_seconds = time.time() - start

    beams, ks = cfg["eval"]["beams"], cfg["eval"]["ks"]
    final: dict[str, Any] = {}
    if args.eval_users:
        valid, test = valid[: args.eval_users], test[: args.eval_users]
    # Unconstrained decoding with invalid IDs dropped is TIGER's setup. Constrained decoding runs a
    # Python check per beam per step here, which is far too slow for every user; it waits for the
    # GPU bitmask version planned for phase 3, and only runs if the config asks for it.
    modes = (False, True) if cfg["eval"].get("constrained", False) else (False,)
    for split, examples in (("valid", valid), ("test", test)):
        for constrained in modes:
            key = f"{split}_{'constrained' if constrained else 'unconstrained'}"
            final[key] = evaluate(
                model, examples, sids, vocab, catalog, beams, ks, constrained=constrained
            )
            m = final[key]
            print(
                f"{key}: recall@5 {m['recall@5']:.4f} recall@10 {m['recall@10']:.4f} ndcg@10 {m['ndcg@10']:.4f} validity {m['validity']:.3f}"
            )

    family = "decoder" if model_cfg.get("arch") == "qwen3" else "tiger"
    out_dir = ROOT / "models" / family / cfg["name"]
    save(model, out_dir)
    # The config as run, with any seed override applied.
    (out_dir / "prism_config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    # The IDs the model was trained on: rebuilding them on another GPU can move a few items.
    np.save(out_dir / "semantic_ids.npy", sids)

    paper = TIGER_TABLE1[cfg["dataset"]]
    report = {
        "name": cfg["name"],
        "config": cfg,
        "max_steps_override": args.max_steps,
        "eval_users_override": args.eval_users,
        "seed_override": args.seed,
        "parameters": count_parameters(model),
        "vocab_size": vocab.size,
        "train_examples": len(train_examples),
        "train_seconds": round(train_seconds),
        "environment": environment(),
        "history": history,
        "train_curve": curve,
        **final,
        "tiger_table1": paper,
        "test_unconstrained_minus_tiger": {
            k: round(final["test_unconstrained"][k] - v, 4) for k, v in paper.items()
        },
    }
    path = ROOT / cfg.get("results_dir", "results/baselines") / f"{cfg['name']}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2) + "\n")
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
