import json
import sys
import types
from pathlib import Path
from typing import Any

import hf_upload
import numpy as np
import pytest

from prism.tokenizer.tokenizer import FILES, SemanticIDTokenizer, TokenizerConfig

ROOT = Path(__file__).resolve().parent.parent


def saved_tokenizer(directory: Path) -> SemanticIDTokenizer:
    x = np.random.default_rng(0).normal(size=(64, 6)).astype(np.float32)
    tokenizer = SemanticIDTokenizer.fit(
        x, TokenizerConfig(levels=2, codebook_size=4, projection_dim=3)
    )
    tokenizer.save(directory)
    return tokenizer


def test_from_pretrained_reads_a_local_directory(tmp_path: Path) -> None:
    saved = saved_tokenizer(tmp_path / "tok")
    loaded = SemanticIDTokenizer.from_pretrained(str(tmp_path / "tok"))
    np.testing.assert_array_equal(loaded.quantizer.codebooks, saved.quantizer.codebooks)


def test_from_pretrained_downloads_only_tokenizer_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    saved_tokenizer(tmp_path / "snapshot")
    calls = []

    def snapshot_download(repo_id: str, revision: str | None, allow_patterns: list[str]) -> str:
        calls.append((repo_id, revision, allow_patterns))
        return str(tmp_path / "snapshot")

    monkeypatch.setitem(
        sys.modules, "huggingface_hub", types.SimpleNamespace(snapshot_download=snapshot_download)
    )
    SemanticIDTokenizer.from_pretrained("someone/prism-tokenizer", revision="v0")
    assert calls == [("someone/prism-tokenizer", "v0", list(FILES))]


def report() -> dict[str, object]:
    stats = {
        "collisions": {"items": 1200, "collision_rate": 0.2055, "largest_group": 23},
        "codebooks": [{"used_codes": 93}, {"used_codes": 232}, {"used_codes": 232}],
    }
    return {
        "config": {
            **TokenizerConfig().__dict__,
            "trained_on": ["amazon2023/Appliances", "amazon2023/Video_Games"],
        },
        "explained_variance_ratio": 0.568,
        "training_content": {"items": 231578, **stats},
        "categories": {
            "beauty": {"in_training_data": False, **stats},
            "toys": {"in_training_data": True, **stats},
        },
    }


def test_card_is_filled_from_the_report() -> None:
    card = hf_upload.render_card(report(), "someone/prism-tokenizer", "other", "results/x.json")
    assert "{{" not in card
    assert "license: other" in card
    assert "64 principal components (56.8% of the variance)" in card
    assert "- `amazon2023/Appliances`" in card
    assert "231,578 items in total." in card
    assert "| Amazon 2014 beauty | no | 1,200 | 0.2055 | 23 | 93 / 232 / 232 |" in card
    assert "tokenizer.safetensors" in card
    assert "Retrieval.** Not measured yet." in card
    assert "@misc{bhuvaji2026prismtokenizer" in card
    assert "github.com/SartajBhuvaji/prism" not in card  # the code repository is private


def run_main(monkeypatch: pytest.MonkeyPatch, args: list[str]) -> int:
    monkeypatch.setattr(sys, "argv", ["hf_upload.py", *args])
    return hf_upload.main()


def test_dry_run_writes_the_card_and_uploads_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    saved_tokenizer(tmp_path / "tok")
    (tmp_path / "report.json").write_text(json.dumps(report()))
    monkeypatch.setitem(sys.modules, "huggingface_hub", None)  # any import would fail
    args = ["--tokenizer", str(tmp_path / "tok"), "--report", str(tmp_path / "report.json")]
    assert run_main(monkeypatch, [*args, "--repo", "someone/prism-tokenizer"]) == 0
    assert (tmp_path / "tok" / "README.md").read_text().startswith("---\nlicense: other")


def test_upload_needs_a_licence_and_a_token(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    saved_tokenizer(tmp_path / "tok")
    (tmp_path / "report.json").write_text(json.dumps(report()))
    args = [
        "--tokenizer",
        str(tmp_path / "tok"),
        "--report",
        str(tmp_path / "report.json"),
        "--repo",
        "someone/prism-tokenizer",
        "--upload",
    ]
    with pytest.raises(SystemExit, match="--license"):
        run_main(monkeypatch, args)
    monkeypatch.delenv("HF_TOKEN", raising=False)
    with pytest.raises(SystemExit, match="HF_TOKEN"):
        run_main(monkeypatch, [*args, "--license", "mit"])


def test_template_exists() -> None:
    assert (ROOT / "model_cards/tokenizer.md").exists()


def test_card_without_a_licence_says_educational_use_only() -> None:
    card = hf_upload.render_card(report(), "someone/prism-tokenizer", "none", "results/x.json")
    header = card.split("---")[1]
    assert "license" not in header
    assert "No licence. This tokenizer is published for educational use only" in card
    assert "states no licence" in card
    assert "{{" not in card


def test_card_reports_retrieval_against_per_catalog_ids() -> None:
    def run(dataset: str, recall: float, ndcg: float) -> dict[str, object]:
        return {
            "config": {"dataset": dataset, "train": {"max_steps": 50_000}},
            "test_unconstrained": {"recall@10": recall, "ndcg@10": ndcg},
        }

    pairs = [
        hf_upload.Comparison(
            run("beauty", 0.0541, 0.0280), run("beauty", 0.0428, 0.0218), ["a.json", "b.json"]
        ),
        hf_upload.Comparison(
            run("toys", 0.0482, 0.0238), run("toys", 0.0336, 0.0173), ["c.json", "d.json"]
        ),
    ]
    card = hf_upload.render_card(
        report(), "someone/prism-tokenizer", "none", "r.json", "0.1", pairs
    )
    assert "| Beauty | 50k | 0.0541 | 0.0428 | -21% | 0.0280 | 0.0218 |" in card
    assert "21% to 30% lower Recall@10" in card
    assert "`a.json`, `b.json`, `c.json`, `d.json`" in card
    assert "This is version 0.1." in card


def test_card_for_a_tokenizer_that_saw_the_catalogs_categories() -> None:
    def run(dataset: str, recall: float) -> dict[str, object]:
        return {
            "config": {"dataset": dataset, "train": {"max_steps": 50_000}},
            "test_unconstrained": {"recall@10": recall, "ndcg@10": recall / 2},
            "history": [{"step": 1, "recall@10": 0.2}, {"step": 2, "recall@10": 0.1}],
        }

    r: dict[str, Any] = report()
    r["config"]["trained_on"] = ["amazon2023-full/All_Beauty", "amazon2023-full/Toys_and_Games"]
    r["categories"] = {
        name: {**stats, "in_training_data": False, "domain_in_training": True}
        for name, stats in r["categories"].items()
    }
    overlap = {"benchmarks": {"beauty": {"share": 0.5114}, "toys": {"share": 0.5959}}}
    comparisons = [
        hf_upload.Comparison(run(d, a), run(d, b), [f"{d}.json"], run(d, p))
        for d, a, b, p in (("beauty", 0.0541, 0.0513, 0.0428), ("toys", 0.0482, 0.0409, 0.0336))
    ]
    card = hf_upload.render_card(
        r, "someone/prism-tokenizer", "none", "r.json", "0.2", comparisons, overlap, "0.1"
    )
    assert "includes the product categories these catalogs come from" in card
    assert "at least 51% to 60% of their items" in card
    assert "None of these catalogs" not in card
    assert "| Beauty | 50k | 0.0541 | 0.0428 | 0.0513 | -5% |" in card
    assert "5% to 15% lower Recall@10" in card
    assert "Against v0.1, Recall@10 is 20% to 22% higher." in card
    assert "still improving" not in card
    assert "every item with a title in each category. Books" in card
    assert "| Amazon 2014 beauty | its category |" in card
