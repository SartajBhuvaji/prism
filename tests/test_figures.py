import json
from pathlib import Path

import make_figures
import pytest


def fake_report(peak: float) -> dict[str, object]:
    return {
        "history": [{"step": s, "recall@10": peak * s / 50_000} for s in (5_000, 25_000, 50_000)]
    }


def test_validation_curves(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("matplotlib")
    monkeypatch.setattr(make_figures, "RESULTS", tmp_path / "results")
    monkeypatch.setattr(make_figures, "FIGURES", tmp_path / "figures")
    (tmp_path / "results").mkdir()
    assert make_figures.validation_curves() is False  # nothing to plot yet

    for a, b in make_figures.TOKENIZER_PAIRS.values():
        (tmp_path / "results" / f"{a}.json").write_text(json.dumps(fake_report(0.05)))
        (tmp_path / "results" / f"{b}.json").write_text(json.dumps(fake_report(0.06)))
    make_figures._style()
    assert make_figures.validation_curves() is True
    assert (tmp_path / "figures" / "validation_curves.pdf").stat().st_size > 0
