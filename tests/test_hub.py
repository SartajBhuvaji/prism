import json
import sys
import types
from pathlib import Path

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
    assert "held-out check" in card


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
