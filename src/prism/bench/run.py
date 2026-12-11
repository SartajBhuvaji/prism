"""Run a benchmark config: quality and speed for each model, engine and beam width.

See docs/design/benchmark-harness.md for what is measured and why.
"""

from __future__ import annotations

import copy
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from prism.bench.bids import synthetic_bids
from prism.bench.engines import UnsupportedModel, build_engine
from prism.bench.exact import exact_topk
from prism.bench.metrics import ndcg_at_k, recall_at_k, revenue_weighted_recall, topk_overlap
from prism.bench.timing import collate, largest_batch, measure
from prism.data import amazon
from prism.decode.beam import Catalog
from prism.env import environment
from prism.models.vocab import SIDVocab
from prism.train.examples import encode, evaluation_examples

STAGES = ("all", "quality", "speed")


def _load(name: str, models_dir: Path, data_dir: Path) -> dict[str, Any]:
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForSeq2SeqLM

    checkpoint = models_dir / name
    cfg = yaml.safe_load((checkpoint / "prism_config.yaml").read_text())
    dataset = data_dir / cfg["dataset"]
    if (checkpoint / "semantic_ids.npy").exists():
        sids, source = np.load(checkpoint / "semantic_ids.npy"), "checkpoint"
    else:
        sids, source = np.load(dataset / "semantic_ids" / f"{cfg['tokenizer']}.npy"), "data"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    seq2seq = AutoConfig.from_pretrained(checkpoint).is_encoder_decoder
    auto = AutoModelForSeq2SeqLM if seq2seq else AutoModelForCausalLM
    model = auto.from_pretrained(checkpoint).to(device).eval()
    # The vocabulary is 2 special tokens, the user tokens, then one block of codes per level; read
    # the block size back from the checkpoint rather than guessing it.
    users = cfg["model"]["user_buckets"]
    levels = sids.shape[1]
    codebook_size, rest = divmod(model.config.vocab_size - 2 - users, levels)
    if rest or codebook_size <= int(sids.max()):
        raise ValueError(f"{name}: vocabulary {model.config.vocab_size} does not fit the IDs")
    vocab = SIDVocab(levels=levels, codebook_size=codebook_size, user_buckets=users)
    return {
        "cfg": cfg,
        "sids": sids,
        "ids_source": source,
        "vocab": vocab,
        "catalog": Catalog(sids, vocab),
        "model": model,
        "test": evaluation_examples(amazon.load_sequences(dataset), "test"),
    }


class _Cutoffs:
    """The K values a config scores at. ``all`` in ks scores every item the beam returns (K = beam
    width): retrieval hands a candidate set, not a top 10, to ranking, and that set is what a
    wider beam enlarges."""

    def __init__(self, ks_cfg: list[Any]) -> None:
        self.ks: list[int] = [k for k in ks_cfg if k != "all"]
        self.keep_all = "all" in ks_cfg
        if not self.ks:
            raise ValueError("ks needs at least one number")

    def top_k(self, beams: int) -> int:
        return beams if self.keep_all else max(self.ks)

    def __call__(self, beams: int) -> list[tuple[int, str]]:
        return [(k, str(k)) for k in self.ks] + ([(beams, "all")] if self.keep_all else [])


def run(
    config: dict[str, Any],
    root: Path,
    log: Callable[[str], None] = print,
    done: dict[str, Any] | None = None,
    save: Callable[[dict[str, Any]], None] | None = None,
    stage: str = "all",
    measured: dict[str, Any] | None = None,
    models: list[str] | None = None,
) -> dict[str, Any]:
    """Benchmark every model in ``config``, or only those in ``models``.

    ``done`` holds models already measured (from an earlier, interrupted run); they are kept and
    skipped. ``save`` is called with the report after each model, so a crash loses one model at
    most.

    ``stage`` splits the work. ``quality`` runs the exact search and every engine's quality pass
    and leaves each result's ``speed`` empty; it times nothing, so several can share a GPU.
    ``speed`` takes those results from ``measured`` (model name to entry) and only times the
    engines, which needs the GPU to itself. ``all`` does both, model by model.
    """
    if stage not in STAGES:
        raise ValueError(f"unknown stage {stage!r}")
    if stage == "speed" and measured is None:
        raise ValueError("the speed stage needs the quality results in measured")
    cutoffs = _Cutoffs(config.get("ks", [5, 10]))
    speed_cfg = config.get("speed", {})
    seed = config.get("seed", 0)
    models_dir = root / config.get("models_dir", "models/tiger")
    data_dir = root / config.get("data_dir", "data/processed/amazon2014")

    report: dict[str, Any] = {
        "name": config["name"],
        "config": config,
        "environment": environment(root),
        "models": dict(done or {}),
    }
    for name in models or config["models"]:
        if name in report["models"]:
            log(f"{name}: already measured, skipped")
            continue
        loaded = _load(name, models_dir, data_dir)
        test = loaded["test"]
        order = np.random.default_rng(seed).permutation(len(test))
        if stage == "speed":
            assert measured is not None
            entry = copy.deepcopy(measured[name])
            if entry["ids_source"] != loaded["ids_source"] or entry["items"] != len(loaded["sids"]):
                raise ValueError(f"{name}: its quality results were measured with other IDs")
        else:
            entry = _quality(name, loaded, config, order, cutoffs, log)
        if stage != "quality" and speed_cfg:
            requests = [
                encode(test[i], loaded["sids"], loaded["vocab"])[0]
                for i in order[: speed_cfg["requests"]]
            ]
            # speed.engines, if given, limits timing to those engines: an engine that only
            # simulates a format (a rounded KV cache) has a quality but no meaningful speed.
            timed = speed_cfg.get("engines", config["engines"])
            for result in entry["results"]:
                if result["engine"] in config["engines"] and result["engine"] in timed:
                    result["speed"] = _speed(
                        name, result, loaded, requests, speed_cfg, cutoffs, log
                    )
        report["models"][name] = entry
        if save:
            save(report)
    return report


def _release_cached_memory() -> None:
    """Return the GPU memory PyTorch keeps cached to the device, so that quality passes running
    side by side (``prism bench --jobs``) are not refused memory another process holds idle."""
    import torch

    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _quality(
    name: str,
    loaded: dict[str, Any],
    config: dict[str, Any],
    order: np.ndarray,
    cutoffs: _Cutoffs,
    log: Callable[[str], None],
) -> dict[str, Any]:
    """The exact search and every engine's quality pass for one model, with ``speed`` empty."""
    sids, vocab, catalog, model = (
        loaded["sids"],
        loaded["vocab"],
        loaded["catalog"],
        loaded["model"],
    )
    beams_list: list[int] = config["beams"]
    ks = cutoffs.ks
    quality_cfg = config.get("quality", {})
    bid_cfg = config.get("bids", {"sigma": 1.0, "seed": 0})
    budget = quality_cfg.get("batch_sequences", 16384)
    reference_name = config.get("reference")

    bids = synthetic_bids(len(sids), bid_cfg.get("sigma", 1.0), bid_cfg.get("seed", 0))
    test = loaded["test"]
    users = quality_cfg.get("users", "all")
    quality_idx = order if users == "all" else order[: int(users)]
    examples = [test[i] for i in quality_idx]
    sources = [encode(e, sids, vocab)[0] for e in examples]
    targets = [e.target for e in examples]
    exact_n = min(int(quality_cfg.get("exact_users", 0)), len(examples))

    entry: dict[str, Any] = {
        "dataset": loaded["cfg"]["dataset"],
        "tokenizer": loaded["cfg"]["tokenizer"],
        "items": len(sids),
        "quality_users": len(examples),
        "ids_source": loaded["ids_source"],
        "results": [],
    }
    exact: list[list[int]] = []
    if exact_n:
        start = time.time()
        exact_k = min(max(beams_list) if cutoffs.keep_all else max(ks), len(sids))
        exact = exact_topk(model, [collate([s]) for s in sources[:exact_n]], sids, vocab, exact_k)
        entry["exact"] = {
            "users": exact_n,
            **{f"recall@{k}": recall_at_k(exact, targets[:exact_n], k) for k in ks},
            "seconds": round(time.time() - start, 1),
        }
        log(f"{name}: exact top-{exact_k} on {exact_n} users in {entry['exact']['seconds']}s")

    extra = [reference_name] if reference_name else []
    engine_names = list(dict.fromkeys([*config["engines"], *extra]))
    reference_ranked: dict[int, list[list[int]]] = {}
    quality: dict[tuple[str, int], dict[str, Any]] = {}
    for engine_name in engine_names:
        # One config can list engines for both architectures; each model gets those it can run.
        try:
            engine = build_engine(engine_name, model, catalog)
        except UnsupportedModel as err:
            log(f"{name} {engine_name}: skipped ({err})")
            continue
        # A reference that is only there for overlap runs on the first reference_users users.
        n = len(sources)
        if engine_name == reference_name and engine_name not in config["engines"]:
            n = min(n, int(quality_cfg.get("reference_users", n)))
        for beams in beams_list:
            batch = max(1, budget // beams)
            start = time.time()
            ranked: list[list[int]] = []
            valid = total = 0
            for i in range(0, n, batch):
                got = engine.retrieve(
                    collate(sources[i : min(i + batch, n)]), beams, cutoffs.top_k(beams)
                )
                ranked += got.ranked
                valid += got.valid
                total += got.total
            users_targets = targets[:n]
            q: dict[str, Any] = {"users": n}
            q |= {f"recall@{c}": recall_at_k(ranked, users_targets, k) for k, c in cutoffs(beams)}
            q |= {f"ndcg@{k}": ndcg_at_k(ranked, users_targets, k) for k in ks}
            q["validity"] = valid / total
            q |= {
                f"revenue_recall@{c}": revenue_weighted_recall(ranked, users_targets, bids, k)
                for k, c in cutoffs(beams)
            }
            if exact and n >= exact_n:
                q |= {
                    f"overlap@{c}_exact": topk_overlap(ranked[:exact_n], exact, k)
                    for k, c in cutoffs(beams)
                }
            q["seconds"] = round(time.time() - start, 1)
            if engine_name == reference_name:
                reference_ranked[beams] = ranked
            quality[(engine_name, beams)] = {"ranked": ranked, "metrics": q}
            _release_cached_memory()
            shown = " ".join(f"recall@{c} {q[f'recall@{c}']:.4f}" for _, c in cutoffs(beams))
            log(
                f"{name} {engine_name} beams {beams}: {shown} "
                f"validity {q['validity']:.3f} ({q['seconds']}s)"
            )

    for (engine_name, beams), value in quality.items():
        q = value["metrics"]
        if beams in reference_ranked:
            ref = reference_ranked[beams]
            for k, c in cutoffs(beams):
                q[f"overlap@{c}_reference"] = topk_overlap(value["ranked"][: len(ref)], ref, k)
        entry["results"].append(
            {
                "engine": engine_name,
                "beams": beams,
                "reference": engine_name == reference_name,
                "quality": q,
                "speed": [],
            }
        )
    return entry


def _speed(
    name: str,
    result: dict[str, Any],
    loaded: dict[str, Any],
    requests: list[list[int]],
    speed_cfg: dict[str, Any],
    cutoffs: _Cutoffs,
    log: Callable[[str], None],
) -> list[dict[str, Any]]:
    """Latency and throughput of one engine at one beam width, per batch size."""
    engine_name, beams = result["engine"], result["beams"]
    engine = build_engine(engine_name, loaded["model"], loaded["catalog"])
    top_k = cutoffs.top_k(beams)
    # Sequences (requests x beams) an engine may run at once: engines differ in memory, and on
    # some systems running out of it kills the process instead of raising.
    cap = speed_cfg.get("max_sequences", {}).get(engine_name)
    out = []
    for size in speed_cfg.get("batch_sizes", [1]):
        if cap is not None and size != "max" and int(size) * beams > cap:
            log(f"{name} {engine_name} beams {beams} batch {size}: skipped (max_sequences)")
            continue
        if size == "max":
            most = speed_cfg.get("max_batch", 512)
            if cap is not None:
                most = min(most, max(1, cap // beams))
            size = largest_batch(engine, requests, beams, top_k, most)
        s = measure(
            engine,
            requests,
            beams,
            top_k,
            int(size),
            speed_cfg.get("warmup", 0),
            speed_cfg.get("min_batches", 0),
            speed_cfg.get("p99_min_tail", 10),
        )
        out.append(s)
        p99 = f"{s['p99_ms']}ms" if s["p99_ms"] is not None else "n/a"
        log(
            f"{name} {engine_name} beams {beams} batch {s['batch_size']}: "
            f"p50 {s['p50_ms']}ms p99 {p99} ({s['batches']} batches) "
            f"{s['requests_per_second']} req/s"
        )
    return out
