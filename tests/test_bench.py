import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml
from typer.testing import CliRunner

from prism.bench.bids import synthetic_bids
from prism.bench.metrics import revenue_weighted_recall, topk_overlap
from prism.models.vocab import SIDVocab

VOCAB = SIDVocab(levels=3, codebook_size=4, user_buckets=5)
SIDS = np.array([[0, 1, 0], [0, 1, 1], [2, 3, 0], [3, 0, 0], [1, 2, 0], [2, 2, 0]])


def tiny_model() -> Any:
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from prism.models.tiger import TigerConfig, build_model

    torch.manual_seed(0)
    config = TigerConfig(
        d_model=16, d_kv=8, num_heads=2, d_ff=32, num_layers=1, num_decoder_layers=1
    )
    return build_model(VOCAB, config).eval()


def test_synthetic_bids_are_seeded_heavy_tailed_and_mean_one() -> None:
    bids = synthetic_bids(10_000, sigma=1.0, seed=0)
    assert bids.mean() == pytest.approx(1.0)
    assert (bids > 0).all()
    assert np.median(bids) < 1.0  # log-normal: most bids below the mean
    np.testing.assert_array_equal(bids, synthetic_bids(10_000, sigma=1.0, seed=0))


def test_overlap_and_revenue_recall() -> None:
    assert topk_overlap([[1, 2, 3], [4, 5, 6]], [[3, 2, 9], [7, 8, 9]], 3) == pytest.approx(2 / 6)
    # Short reference lists (invalid IDs dropped) are scored against what they hold.
    assert topk_overlap([[1, 2, 3], []], [[1], []], 3) == pytest.approx(1.0)
    assert topk_overlap([[1, 2, 3]], [[]], 3) == 0.0
    bids = [1.0, 3.0, 0.5, 0.5]
    # User 1 hits its target (bid 3), user 2 misses (bid 1): 3 / 4.
    assert revenue_weighted_recall([[1, 2], [2, 3]], [1, 0], bids, 2) == pytest.approx(0.75)
    with pytest.raises(ValueError):
        topk_overlap([[1]], [], 1)


def test_exact_scores_match_the_model_loss() -> None:
    torch = pytest.importorskip("torch")
    from prism.bench.exact import item_scores
    from prism.train.examples import Example, encode

    model = tiny_model()
    source, _ = encode(Example("u", (0, 2), 3), SIDS, VOCAB)
    ids = torch.tensor([source])
    scores = item_scores(model, ids, SIDS, VOCAB, chunk=4)
    for item in range(len(SIDS)):
        _, target = encode(Example("u", (0, 2), item), SIDS, VOCAB)
        with torch.no_grad():
            loss = model(input_ids=ids, labels=torch.tensor([target])).loss
        assert scores[item].item() == pytest.approx(-loss.item() * len(target), rel=1e-4)


def test_beam_search_ranks_items_by_the_exact_score() -> None:
    torch = pytest.importorskip("torch")
    from prism.bench.engines import build_engine
    from prism.bench.exact import item_scores
    from prism.decode.beam import Catalog, generate
    from prism.train.examples import Example, encode

    model = tiny_model()
    catalog = Catalog(SIDS, VOCAB)
    source, _ = encode(Example("u", (1, 3), 0), SIDS, VOCAB)
    ids = torch.tensor([source])
    # Constrained, so an untrained model still finishes on real items. The constraint masks
    # log-probabilities after the softmax, so beams are ranked by the same sum as the exact score.
    ranked, _, _ = generate(
        model, ids, torch.ones_like(ids), catalog, beams=6, top_k=6, constrained=True, half=False
    )
    scores = item_scores(model, ids, SIDS, VOCAB)
    found = [scores[i].item() for i in ranked[0]]
    assert len(found) == len(SIDS)
    assert found == sorted(found, reverse=True)
    with pytest.raises(ValueError):
        build_engine("nope", model, catalog)


def test_measure_reports_latency_and_throughput() -> None:
    pytest.importorskip("torch")
    from prism.bench.engines import build_engine
    from prism.bench.timing import largest_batch, measure
    from prism.decode.beam import Catalog

    engine = build_engine("hf-generate-fp32", tiny_model(), Catalog(SIDS, VOCAB))
    requests = [[2, 7, 12, 15, 1], [3, 9, 14, 15, 7, 12, 15, 1]]
    s = measure(engine, requests * 3, beams=4, top_k=3, batch_size=4, warmup=2)
    assert s["requests"] == 6 and s["batch_size"] == 4 and s["batches"] == 2
    # Two batches cannot support a P99: it is left out rather than reported from one batch.
    assert s["p99_ms"] is None and s["p99_tail_batches"] == 0
    assert s["p50_ms"] > 0
    assert s["requests_per_second"] > 0
    s = measure(
        engine, requests, beams=4, top_k=3, batch_size=1, warmup=0, min_batches=200, min_tail=2
    )
    assert s["batches"] == 200 and s["requests"] == 200 and s["p99_tail_batches"] == 2
    assert 0 < s["p50_ms"] <= s["p99_ms"]
    s = measure(engine, requests, beams=4, top_k=3, batch_size=4, warmup=0)
    assert s["requests"] == 4 and s["batches"] == 1
    assert largest_batch(engine, requests, beams=4, top_k=3, cap=4) == 4


def write_fixture(root: Path) -> None:
    """A checkpoint and a dataset laid out as the harness expects."""
    model = tiny_model()
    checkpoint = root / "models/tiger/tiny"
    model.save_pretrained(checkpoint)
    np.save(checkpoint / "semantic_ids.npy", SIDS)
    cfg = {"name": "tiny", "dataset": "toy", "tokenizer": "t", "model": {"user_buckets": 5}}
    (checkpoint / "prism_config.yaml").write_text(yaml.safe_dump(cfg))
    data = root / "data/processed/amazon2014/toy"
    data.mkdir(parents=True)
    rng = np.random.default_rng(0)
    rows = [{"user": f"u{i}", "items": rng.integers(0, len(SIDS), 6).tolist()} for i in range(12)]
    (data / "sequences.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))


def test_bench_command_end_to_end(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("torch")
    from prism.cli import app

    write_fixture(tmp_path)
    config = {
        "name": "t",
        "models": ["tiny"],
        "engines": ["hf-generate-fp32"],
        "reference": "hf-generate-fp16",
        "beams": [4, 8],
        "ks": [1, 3],
        "quality": {"users": "all", "reference_users": 6, "exact_users": 5, "batch_sequences": 64},
        "speed": {
            "requests": 6,
            "warmup": 2,
            "batch_sizes": [1, 2, "max"],
            "max_batch": 4,
            # At 8 beams a batch of 2 is 16 sequences: skipped.
            "max_sequences": {"hf-generate-fp32": 8},
        },
        "bids": {"sigma": 1.0, "seed": 0},
        "seed": 0,
    }
    (tmp_path / "bench.yaml").write_text(yaml.safe_dump(config))
    monkeypatch.chdir(tmp_path)
    result = CliRunner().invoke(app, ["bench", "--config", "bench.yaml"])
    assert result.exit_code == 0, result.output

    report = json.loads((tmp_path / "results/bench/t.json").read_text())
    model = report["models"]["tiny"]
    assert model["ids_source"] == "checkpoint"
    assert model["quality_users"] == 12
    assert model["exact"]["users"] == 5
    engines = [(r["engine"], r["beams"], r["reference"]) for r in model["results"]]
    assert engines == [
        ("hf-generate-fp32", 4, False),
        ("hf-generate-fp32", 8, False),
        ("hf-generate-fp16", 4, True),
        ("hf-generate-fp16", 8, True),
    ]
    for r in model["results"]:
        q = r["quality"]
        assert q["users"] == (6 if r["reference"] else 12)
        assert 0 <= q["validity"] <= 1
        assert 0 <= q["overlap@3_reference"] <= 1
        assert 0 <= q["overlap@3_exact"] <= 1
        assert "revenue_recall@3" in q
        # The cap also bounds the largest batch: 2 at 4 beams, 1 at 8.
        sizes = [1, 2, 2] if r["beams"] == 4 else [1, 1]
        assert [s["batch_size"] for s in r["speed"]] == ([] if r["reference"] else sizes)
    reference = [r for r in model["results"] if r["reference"]]
    assert all(r["quality"]["overlap@3_reference"] == 1.0 for r in reference)
    assert "git_commit" in report["environment"]


def test_bench_scores_every_returned_candidate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("torch")
    from prism.cli import app

    write_fixture(tmp_path)
    config = {
        "name": "a",
        "models": ["tiny"],
        "engines": ["hf-generate-fp32"],
        "reference": "hf-generate-fp16",
        "beams": [2, 4],
        "ks": [1, "all"],
        "quality": {"users": "all", "reference_users": 6, "exact_users": 5},
    }
    (tmp_path / "bench.yaml").write_text(yaml.safe_dump(config))
    monkeypatch.chdir(tmp_path)
    result = CliRunner().invoke(app, ["bench", "--config", "bench.yaml"])
    assert result.exit_code == 0, result.output
    assert "recall@all" in result.output

    report = json.loads((tmp_path / "results/bench/a.json").read_text())
    for r in report["models"]["tiny"]["results"]:
        q = r["quality"]
        # "all" is K = the beam width: every candidate the beam returns.
        assert q["recall@all"] >= q["recall@1"]
        assert "ndcg@all" not in q
        for key in ("revenue_recall@all", "overlap@all_exact", "overlap@all_reference"):
            assert 0 <= q[key] <= 1


def test_bench_saves_each_model_and_resumes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("torch")
    from prism.cli import app

    write_fixture(tmp_path)
    config = {
        "name": "r",
        "models": ["tiny"],
        "engines": ["hf-generate-fp32"],
        "beams": [4],
        "ks": [1],
        "quality": {"users": 4, "exact_users": 0},
    }
    (tmp_path / "bench.yaml").write_text(yaml.safe_dump(config))
    monkeypatch.chdir(tmp_path)
    runner = CliRunner()
    assert runner.invoke(app, ["bench", "--config", "bench.yaml"]).exit_code == 0
    path = tmp_path / "results/bench/r.json"
    first = json.loads(path.read_text())
    assert first["complete"] is True

    # A finished model is kept as it is, not measured again.
    result = runner.invoke(app, ["bench", "--config", "bench.yaml", "--resume"])
    assert result.exit_code == 0, result.output
    assert "already measured" in result.output
    assert json.loads(path.read_text())["models"] == first["models"]

    # So would resuming a file written at another commit.
    report = json.loads(path.read_text())
    report["environment"]["git_commit"] = "0" * 40
    path.write_text(json.dumps(report))
    assert runner.invoke(app, ["bench", "--config", "bench.yaml", "--resume"]).exit_code != 0
    path.write_text(json.dumps(first))

    # Resuming with a different config would mix two benchmarks in one file.
    (tmp_path / "bench.yaml").write_text(yaml.safe_dump({**config, "beams": [8]}))
    assert runner.invoke(app, ["bench", "--config", "bench.yaml", "--resume"]).exit_code != 0


def test_bench_skips_engines_a_model_cannot_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("torch")
    from prism.cli import app

    write_fixture(tmp_path)  # a T5 checkpoint
    config = {
        "name": "s",
        "models": ["tiny"],
        "engines": ["hf-generate-fp32", "prism-shared-fp32"],
        "beams": [4],
        "ks": [1],
        "quality": {"users": 4, "exact_users": 0},
        "speed": {"requests": 4, "warmup": 0, "batch_sizes": [1]},
    }
    (tmp_path / "bench.yaml").write_text(yaml.safe_dump(config))
    monkeypatch.chdir(tmp_path)
    result = CliRunner().invoke(app, ["bench", "--config", "bench.yaml"])
    assert result.exit_code == 0, result.output
    assert "prism-shared-fp32: skipped" in result.output
    report = json.loads((tmp_path / "results/bench/s.json").read_text())
    assert [r["engine"] for r in report["models"]["tiny"]["results"]] == ["hf-generate-fp32"]


def test_bench_jobs_run_quality_in_parallel_with_the_same_numbers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("torch")
    import shutil

    from prism.cli import app

    write_fixture(tmp_path)
    shutil.copytree(tmp_path / "models/tiger/tiny", tmp_path / "models/tiger/tiny2")
    config = {
        "name": "p",
        "models": ["tiny", "tiny2"],
        "engines": ["hf-generate-fp32"],
        "reference": "hf-generate-fp16",
        "beams": [4],
        "ks": [1, "all"],
        "quality": {"users": "all", "reference_users": 6, "exact_users": 5},
        "speed": {"requests": 4, "warmup": 0, "batch_sizes": [1]},
    }
    (tmp_path / "bench.yaml").write_text(yaml.safe_dump(config))
    monkeypatch.chdir(tmp_path)
    runner = CliRunner()
    serial = runner.invoke(app, ["bench", "--config", "bench.yaml", "--out", "serial.json"])
    assert serial.exit_code == 0, serial.output
    result = runner.invoke(app, ["bench", "--config", "bench.yaml", "--jobs", "2"])
    assert result.exit_code == 0, result.output
    assert "tiny2: quality done" in result.output

    one = json.loads((tmp_path / "serial.json").read_text())
    two = json.loads((tmp_path / "results/bench/p.json").read_text())
    assert two["complete"] is True and two["quality_jobs"] == 2
    for name in ("tiny", "tiny2"):
        a, b = one["models"][name], two["models"][name]
        assert a["exact"]["recall@1"] == b["exact"]["recall@1"]
        for ra, rb in zip(a["results"], b["results"], strict=True):
            assert (ra["engine"], ra["beams"]) == (rb["engine"], rb["beams"])
            drop = {"seconds"}
            assert {k: v for k, v in ra["quality"].items() if k not in drop} == {
                k: v for k, v in rb["quality"].items() if k not in drop
            }
            # Timed in the speed stage, alone, as in a serial run.
            assert len(rb["speed"]) == (0 if rb["reference"] else 1)
    # The quality files are kept outside results/, so a rerun skips finished models.
    assert (tmp_path / "runs/bench/p-quality/tiny2.json").exists()
    again = runner.invoke(
        app, ["bench", "--config", "bench.yaml", "--jobs", "2", "--out", "b.json"]
    )
    assert again.exit_code == 0, again.output
    assert "quality already measured at this commit, kept" in again.output

    # --jobs needs the whole run; a quality-only run is one process.
    bad = runner.invoke(
        app, ["bench", "--config", "bench.yaml", "--jobs", "2", "--stage", "quality"]
    )
    assert bad.exit_code != 0


def test_speed_engines_limits_timing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("torch")
    from prism.cli import app

    write_fixture(tmp_path)
    config = {
        "name": "s",
        "models": ["tiny"],
        "engines": ["hf-generate-fp32", "hf-generate-fp16"],
        "reference": "hf-generate-fp32",
        "beams": [4],
        "ks": [1],
        "quality": {"users": "all", "reference_users": 6, "exact_users": 0},
        "speed": {"requests": 4, "warmup": 0, "batch_sizes": [1], "engines": ["hf-generate-fp16"]},
        "bids": {"sigma": 1.0, "seed": 0},
        "seed": 0,
    }
    (tmp_path / "bench.yaml").write_text(yaml.safe_dump(config))
    monkeypatch.chdir(tmp_path)
    result = CliRunner().invoke(app, ["bench", "--config", "bench.yaml"])
    assert result.exit_code == 0, result.output
    report = json.loads((tmp_path / "results/bench/s.json").read_text())
    timed = {r["engine"]: len(r["speed"]) for r in report["models"]["tiny"]["results"]}
    assert timed == {"hf-generate-fp32": 0, "hf-generate-fp16": 1}
