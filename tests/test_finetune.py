"""prism finetune: reading the inputs, building sequences, matching the pretrained vocabulary, and
an end-to-end run on a tiny model."""

import json
from pathlib import Path

import numpy as np
import pytest
import yaml
from typer.testing import CliRunner

from prism.cli import app
from prism.models.vocab import SIDVocab
from prism.train import finetune as ft

MODEL_CFG = {
    "arch": "qwen3",
    "hidden_size": 16,
    "intermediate_size": 32,
    "num_layers": 1,
    "num_heads": 2,
    "num_kv_heads": 1,
    "head_dim": 8,
    "attention_dropout": 0.0,
    "dropout": 0.0,
    "user_buckets": 10,
}
VOCAB = SIDVocab(levels=3, codebook_size=16, user_buckets=10)


def _write(path: Path, header: str, rows: list[str]) -> Path:
    path.write_text("\n".join([header, *rows]) + "\n", encoding="utf-8")
    return path


def test_cpu_accumulate_caps_micro_batches_at_16_rows() -> None:
    assert ft.cpu_accumulate(256) == 16
    assert ft.cpu_accumulate(8) == 1
    assert ft.cpu_accumulate(24) == 2  # micro-batches of 12
    assert ft.cpu_accumulate(17) == 17  # prime: micro-batches of 1


def test_read_semantic_ids(tmp_path: Path) -> None:
    good = _write(tmp_path / "ids.csv", "id,semantic_id", ["a,1-2-0", "b,1-2-1"])
    catalog = ft.read_semantic_ids(good)
    assert catalog.ids == ["a", "b"]
    assert catalog.sids.tolist() == [[1, 2, 0], [1, 2, 1]]
    assert catalog.index == {"a": 0, "b": 1}
    with pytest.raises(ValueError, match="id and semantic_id"):
        ft.read_semantic_ids(_write(tmp_path / "x.csv", "item,sid", ["a,1-2"]))
    with pytest.raises(ValueError, match="same number of codes"):
        ft.read_semantic_ids(_write(tmp_path / "y.csv", "id,semantic_id", ["a,1-2", "b,1-2-0"]))
    with pytest.raises(ValueError, match="unique"):
        ft.read_semantic_ids(_write(tmp_path / "z.csv", "id,semantic_id", ["a,1-2", "a,1-3"]))


def test_read_logs_checks_columns_and_filters_events(tmp_path: Path) -> None:
    logs = _write(
        tmp_path / "logs.csv",
        "user_id,item_id,timestamp,event_type",
        ["u,a,1,click", "u,b,2,purchase", "v,a,3,purchase"],
    )
    assert len(ft.read_logs(logs)) == 3
    assert ft.read_logs(logs, "purchase") == [("u", "b", "2"), ("v", "a", "3")]
    with pytest.raises(ValueError, match="missing columns: timestamp"):
        ft.read_logs(_write(tmp_path / "bad.csv", "user_id,item_id", ["u,a"]))
    with pytest.raises(ValueError, match="no event_type column"):
        ft.read_logs(_write(tmp_path / "n.csv", "user_id,item_id,timestamp", ["u,a,1"]), "click")


def test_build_sequences_sorts_by_time_and_drops_what_cannot_be_used() -> None:
    index = {"a": 0, "b": 1, "c": 2, "d": 3}
    rows = [
        ("u", "c", "10"),  # numeric times: 10 sorts after 9, not before
        ("u", "a", "9"),
        ("u", "zz", "1"),  # not in the catalog
        ("u", "b", "9"),  # same time as a: keeps the log's order
        ("v", "a", "1"),
        ("v", "b", "2"),  # v has two known items: dropped
    ]
    sequences, stats = ft.build_sequences(rows, index)
    assert sequences == {"u": [0, 1, 2]}
    assert stats == {
        "interactions": 6,
        "unknown_items": 1,
        "users": 2,
        "users_kept": 1,
        "interactions_kept": 3,
    }
    iso = [("u", "a", "2024-03-02T10:00"), ("u", "b", "2024-03-01"), ("u", "c", "2024-03-03")]
    assert ft.build_sequences(iso, index)[0] == {"u": [1, 0, 2]}


def _pretrained(tmp_path: Path) -> Path:
    pytest.importorskip("torch")
    from prism.models.decoder import build, save

    out = tmp_path / "pretrained"
    save(build(VOCAB, MODEL_CFG), out)
    (out / "prism_config.yaml").write_text(yaml.safe_dump({"name": "tiny", "model": MODEL_CFG}))
    return out


def test_vocabulary_matches_the_checkpoint(tmp_path: Path) -> None:
    model = _pretrained(tmp_path)
    assert ft.vocabulary(model, 3) == VOCAB
    with pytest.raises(ValueError, match="does not fit semantic IDs of 5 codes"):
        ft.vocabulary(model, 5)


def test_finetune_end_to_end(tmp_path: Path) -> None:
    model = _pretrained(tmp_path)
    rng = np.random.default_rng(0)
    items = [f"item{i}" for i in range(12)]
    ids = _write(
        tmp_path / "ids.csv",
        "id,semantic_id",
        [f"{item},{i % 4}-{i // 4}-0" for i, item in enumerate(items)],
    )
    rows = []
    for u in range(30):
        start = int(rng.integers(0, 12))
        for t in range(int(rng.integers(3, 8))):  # users walk the catalog in order
            rows.append(f"user{u},{items[(start + t) % 12]},{t}")
    rows.append("user0,unknown,99")
    rng.shuffle(rows)  # the log's order must not matter
    logs = _write(tmp_path / "logs.csv", "user_id,item_id,timestamp", rows)
    out = tmp_path / "out"

    result = CliRunner().invoke(
        app,
        [
            "finetune", str(logs), "--semantic-ids", str(ids), "--model", str(model),
            "--out", str(out), "--max-steps", "6", "--eval-every", "3", "--batch-size", "8",
            "--test-users", "10",
        ],
    )  # fmt: skip
    assert result.exit_code == 0, result.output
    assert "30 of 30 users" in result.output and "wrote" in result.output

    metrics = json.loads((out / "metrics.json").read_text())
    assert metrics["data"]["unknown_items"] == 1
    assert metrics["data"]["users_kept"] == 30
    for split in ("valid", "test"):
        assert metrics[split]["users"] == 10
        assert set(metrics[f"{split}_most_popular"]) >= {"recall@10", "ndcg@10"}
    assert (out / "items.txt").read_text().split() == items
    assert np.load(out / "semantic_ids.npy").shape == (12, 3)
    saved = yaml.safe_load((out / "prism_config.yaml").read_text())
    assert saved["base_model"] == str(model)
    assert saved["finetune"]["max_steps"] == 6
    assert (saved["levels"], saved["codebook_size"]) == (3, 16)

    from transformers import AutoModelForCausalLM

    reloaded = AutoModelForCausalLM.from_pretrained(out)
    assert reloaded.config.vocab_size == VOCAB.size


def test_finetune_reports_bad_inputs(tmp_path: Path) -> None:
    model = _pretrained(tmp_path)
    ids = _write(tmp_path / "ids.csv", "id,semantic_id", ["a,1-1-0", "b,1-1-1"])
    logs = _write(tmp_path / "logs.csv", "user_id,item_id,timestamp", ["u,a,1", "u,b,2"])
    args = ["finetune", str(logs), "--semantic-ids", str(ids), "--model", str(model)]
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 1
    assert "no user" in result.output


def test_defaults_are_the_sweeps_choice() -> None:
    path = Path(__file__).resolve().parent.parent / "results/finetune/recipe.json"
    recipe = json.loads(path.read_text())["selection"]
    for start in ("pretrained", "scratch"):
        assert (recipe[start]["lr"], recipe[start]["dropout"]) == (
            ft.FinetuneConfig.lr,
            ft.FinetuneConfig.dropout,
        )
