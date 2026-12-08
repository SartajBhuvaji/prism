"""Fine-tune a pretrained generator on someone's own interaction logs.

The inputs are a log of interactions (user, item, time) and the semantic IDs of the catalog's
items from ``prism tokenize``. Each user's interactions, in time order, form one sequence, split
leave-one-out as in the benchmarks: the last item is the test target, the one before it the
validation target, and every earlier item after the first is a training example. Training starts
from the pretrained weights, keeps the checkpoint with the best validation Recall@10 and stops
when it stops improving. The output folder holds the fine-tuned model, the catalog it serves and
its test results next to a most-popular baseline, so the gain over recommending best sellers is
visible at once.

Examples are held in memory as Python objects, which suits logs of up to a few tens of millions
of interactions. The pretraining code streams larger data (``prism.train.stream``).
"""

from __future__ import annotations

import csv
import json
import time
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from numpy.typing import NDArray

from prism.bench.metrics import ndcg_at_k, recall_at_k
from prism.models.vocab import SIDVocab
from prism.train.examples import MAX_HISTORY, Example, evaluation_examples, training_examples

LOG_COLUMNS = ("user_id", "item_id", "timestamp")
MIN_ITEMS = 3  # a training item, the validation target and the test target


@dataclass(frozen=True)
class FinetuneConfig:
    """The fine-tuning recipe. The learning rate and dropout are the ones the 100M fine-tuning
    sweep picked on validation, the best for both the pretrained and the from-scratch start
    (``results/finetune/recipe.json``)."""

    lr: float = 1e-4
    dropout: float = 0.2
    batch_size: int = 256
    warmup_steps: int = 1000
    weight_decay: float = 0.01
    max_steps: int = 50_000
    eval_every: int = 1000
    eval_users: int = 2000  # validation users checked during training
    patience: int = 8  # checks without improvement before stopping
    beams: int = 20
    test_users: int = 10_000  # users in the final validation and test; 0 for all
    # Users decoded at once in evaluation, each with ``beams`` sequences: by default 256 on a GPU
    # and 16 on a CPU, where a large batch's KV cache would take gigabytes.
    eval_batch_size: int | None = None
    # Micro-batches per step, whose gradients are summed: the same batch in less memory. By
    # default 1 on a GPU; on a CPU, enough for micro-batches of at most 16 rows
    # (``cpu_accumulate``), because attention there keeps its full weights and dropout masks for
    # the backward pass: a micro-batch of 64 full-length rows peaks near 2 GB.
    accumulate: int | None = None
    max_history: int = MAX_HISTORY
    seed: int = 0
    compile: bool = False


@dataclass(frozen=True)
class Catalog:
    ids: list[str]  # item ID per row
    sids: NDArray[np.int64]  # semantic IDs, one row per item

    @property
    def index(self) -> dict[str, int]:
        return {item: i for i, item in enumerate(self.ids)}


def cpu_accumulate(batch_size: int, rows: int = 16) -> int:
    """Micro-batches per step so that each holds at most ``rows`` rows and divides the batch."""
    micro = min(rows, batch_size)
    while batch_size % micro:
        micro -= 1
    return batch_size // micro


def read_semantic_ids(path: Path) -> Catalog:
    """The ``prism tokenize`` output: a CSV of ``id`` and ``semantic_id`` (codes joined by -)."""
    ids: list[str] = []
    rows: list[list[int]] = []
    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames or not {"id", "semantic_id"} <= set(reader.fieldnames):
            raise ValueError(f"{path} needs id and semantic_id columns (see prism tokenize)")
        for row in reader:
            ids.append(row["id"])
            rows.append([int(code) for code in row["semantic_id"].split("-")])
    if not rows:
        raise ValueError(f"{path} has no items")
    if len({len(r) for r in rows}) != 1:
        raise ValueError(f"{path}: every semantic ID must have the same number of codes")
    if len(set(ids)) != len(ids):
        raise ValueError(f"{path}: item IDs must be unique")
    return Catalog(ids, np.asarray(rows, dtype=np.int64))


def read_logs(path: Path, event_type: str | None = None) -> list[tuple[str, str, str]]:
    """(user, item, timestamp) rows from a CSV or Parquet file with columns user_id, item_id and
    timestamp, and optionally event_type. With ``event_type``, only rows of that type are kept."""
    if path.suffix == ".parquet":
        try:
            import pyarrow.parquet as pq  # type: ignore[import-not-found,import-untyped,unused-ignore]
        except ImportError as e:  # pragma: no cover - depends on the environment
            raise ImportError("reading Parquet needs pyarrow: pip install pyarrow") from e
        table = pq.read_table(path)
        columns = {name: table.column(name).to_pylist() for name in table.column_names}
        records: list[dict[str, Any]] = [
            dict(zip(columns, values, strict=True))
            for values in zip(*columns.values(), strict=True)
        ]
        names = list(columns)
    else:
        with path.open(newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            names = list(reader.fieldnames or [])
            records = list(reader)
    missing = [c for c in LOG_COLUMNS if c not in names]
    if missing:
        raise ValueError(f"{path} is missing columns: {', '.join(missing)}")
    if event_type is not None:
        if "event_type" not in names:
            raise ValueError(f"{path} has no event_type column to filter on")
        records = [r for r in records if str(r["event_type"]) == event_type]
    return [(str(r["user_id"]), str(r["item_id"]), str(r["timestamp"])) for r in records]


def _time_key(values: Sequence[str]) -> Callable[[str], Any]:
    """Sort timestamps as numbers when they all are, else as text (ISO 8601 sorts correctly)."""
    try:
        for v in values:
            float(v)
    except ValueError:
        return str
    return float


def build_sequences(
    rows: Sequence[tuple[str, str, str]], index: Mapping[str, int], min_items: int = MIN_ITEMS
) -> tuple[dict[str, list[int]], dict[str, int]]:
    """Each user's items in time order (ties keep the log's order), as catalog rows. Items not in
    the catalog are dropped, then users with fewer than ``min_items`` items."""
    key = _time_key([t for _, _, t in rows])
    by_user: dict[str, list[tuple[Any, int, int]]] = defaultdict(list)
    unknown = 0
    for position, (user, item, when) in enumerate(rows):
        row = index.get(item)
        if row is None:
            unknown += 1
            continue
        by_user[user].append((key(when), position, row))
    sequences = {
        user: [row for _, _, row in sorted(events)]
        for user, events in by_user.items()
        if len(events) >= min_items
    }
    stats = {
        "interactions": len(rows),
        "unknown_items": unknown,
        "users": len(by_user),
        "users_kept": len(sequences),
        "interactions_kept": sum(len(s) for s in sequences.values()),
    }
    return sequences, stats


def resolve(model: str, revision: str | None = None) -> Path:
    """A local checkpoint folder, or a Hugging Face repo ID downloaded to the cache."""
    path = Path(model)
    if path.is_dir():
        return path
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(repo_id=model, revision=revision))


def vocabulary(model_dir: Path, levels: int) -> SIDVocab:
    """The vocabulary of a pretrained checkpoint, for semantic IDs with ``levels`` codes."""
    prism_cfg = yaml.safe_load((model_dir / "prism_config.yaml").read_text())
    vocab_size = json.loads((model_dir / "config.json").read_text())["vocab_size"]
    buckets = prism_cfg["model"]["user_buckets"]
    probe = SIDVocab(levels=levels, codebook_size=1, user_buckets=buckets)
    codes = vocab_size - probe.code_offset
    if codes <= 0 or codes % levels:
        raise ValueError(
            f"{model_dir} has a vocabulary of {vocab_size} tokens, which does not fit semantic "
            f"IDs of {levels} codes; tokenize the catalog with the tokenizer the model was "
            "pretrained with"
        )
    return SIDVocab(levels=levels, codebook_size=codes // levels, user_buckets=buckets)


def popularity(
    sequences: Mapping[str, Sequence[int]], examples: Sequence[Example], n_items: int, k: int
) -> dict[str, float]:
    """Recall and NDCG of recommending the items most often seen in training to everyone."""
    train = [i for items in sequences.values() for i in items[:-2]]
    counts = np.bincount(np.asarray(train, dtype=np.int64), minlength=n_items)
    ranked = [int(i) for i in np.argsort(-counts, kind="stable")[:k]]
    lists = [ranked] * len(examples)
    targets = [e.target for e in examples]
    out = {f"recall@{n}": recall_at_k(lists, targets, n) for n in (5, k)}
    return out | {f"ndcg@{n}": ndcg_at_k(lists, targets, n) for n in (5, k)}


def _sample(examples: list[Example], n: int, seed: int) -> list[Example]:
    if n <= 0 or len(examples) <= n:
        return examples
    rows = np.sort(np.random.default_rng(seed).choice(len(examples), n, replace=False))
    return [examples[i] for i in rows]


def finetune(
    logs: Path,
    semantic_ids: Path,
    model: str,
    out: Path,
    config: FinetuneConfig = FinetuneConfig(),
    event_type: str | None = None,
    revision: str | None = None,
    log: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Fine-tune ``model`` on ``logs`` and write the result to ``out``; returns the metrics."""
    import torch
    from transformers import AutoModelForCausalLM

    from prism.decode.beam import Catalog as BeamCatalog
    from prism.models.decoder import build, save
    from prism.train.tiger import TrainConfig, evaluate, train

    catalog = read_semantic_ids(semantic_ids)
    sequences, data_stats = build_sequences(read_logs(logs, event_type), catalog.index)
    if not sequences:
        raise ValueError(f"no user in {logs} has {MIN_ITEMS} or more items from the catalog")
    log(
        f"{data_stats['users_kept']:,} of {data_stats['users']:,} users with {MIN_ITEMS}+ items; "
        f"{data_stats['unknown_items']:,} of {data_stats['interactions']:,} interactions name "
        "items not in the catalog"
    )

    model_dir = resolve(model, revision)
    vocab = vocabulary(model_dir, catalog.sids.shape[1])
    largest = int(np.max(catalog.sids))
    if largest >= vocab.codebook_size:
        raise ValueError(
            f"a code of {largest} does not fit the model's {vocab.codebook_size} codes per level: "
            "more items share one semantic ID than the uniqueness code can tell apart"
        )
    pretrained_cfg = yaml.safe_load((model_dir / "prism_config.yaml").read_text())
    model_cfg = {
        **pretrained_cfg["model"],
        "dropout": config.dropout,
        "attention_dropout": config.dropout,
    }

    torch.manual_seed(config.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # Built from the config, then given the pretrained weights, so training gets the dropout
    # hooks; the saved model is a plain checkpoint.
    net = build(vocab, model_cfg)
    net.load_state_dict(AutoModelForCausalLM.from_pretrained(model_dir).state_dict())
    net = net.to(device)
    bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    eval_batch = config.eval_batch_size or (256 if device.type == "cuda" else 16)
    accumulate = config.accumulate or (
        1 if device.type == "cuda" else cpu_accumulate(config.batch_size)
    )
    train_cfg = TrainConfig(
        batch_size=config.batch_size,
        lr=config.lr,
        weight_decay=config.weight_decay,
        warmup_steps=config.warmup_steps,
        max_steps=config.max_steps,
        eval_every=config.eval_every,
        eval_users=config.eval_users,
        patience=config.patience,
        eval_beams=config.beams,
        eval_batch_size=eval_batch,
        accumulate=accumulate,
        amp=device.type == "cuda",
        amp_dtype="bfloat16" if bf16 else "float16",
        compile=config.compile,
        seed=config.seed,
    )
    beam_catalog = BeamCatalog(catalog.sids, vocab)
    train_examples = training_examples(sequences, config.max_history)
    valid = evaluation_examples(sequences, "valid", config.max_history)
    test = evaluation_examples(sequences, "test", config.max_history)
    log(f"{len(train_examples):,} training examples, {len(catalog.ids):,} items, device {device}")

    start = time.time()
    net, history, curve = train(
        net, train_examples, valid, catalog.sids, vocab, beam_catalog, train_cfg, log=log
    )
    train_seconds = time.time() - start

    results: dict[str, Any] = {}
    for split, examples in (("valid", valid), ("test", test)):
        examples = _sample(examples, config.test_users, config.seed + 1)
        results[split] = evaluate(
            net, examples, catalog.sids, vocab, beam_catalog, config.beams, batch_size=eval_batch
        )
        results[f"{split}_most_popular"] = popularity(sequences, examples, len(catalog.ids), 10)
        m, p = results[split], results[f"{split}_most_popular"]
        log(
            f"{split}: recall@10 {m['recall@10']:.4f} ndcg@10 {m['ndcg@10']:.4f} "
            f"(most popular: recall@10 {p['recall@10']:.4f})"
        )

    out.mkdir(parents=True, exist_ok=True)
    save(net, out)
    np.save(out / "semantic_ids.npy", catalog.sids)
    (out / "items.txt").write_text("\n".join(catalog.ids) + "\n", encoding="utf-8")
    effective = {
        "base_model": model,
        "base_revision": revision,
        "model": model_cfg,
        "levels": vocab.levels,
        "codebook_size": vocab.codebook_size,
        "finetune": asdict(config),
        "event_type": event_type,
    }
    (out / "prism_config.yaml").write_text(yaml.safe_dump(effective, sort_keys=False))
    report = {
        "data": data_stats,
        "items": len(catalog.ids),
        "train_examples": len(train_examples),
        "train_seconds": round(train_seconds),
        "history": history,
        "train_curve": curve,
        **results,
    }
    (out / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    log(f"wrote {out}")
    return report
