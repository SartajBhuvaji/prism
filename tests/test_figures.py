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

    for runs in make_figures.TOKENIZER_RUNS.values():
        for i, name in enumerate(runs):
            report = json.dumps(fake_report(0.05 + 0.01 * i))
            (tmp_path / "results" / f"{name}.json").write_text(report)
    make_figures._style()
    assert make_figures.validation_curves() is True
    assert (tmp_path / "figures" / "validation_curves.pdf").stat().st_size > 0


def test_code_sunburst(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("matplotlib")
    monkeypatch.setattr(make_figures, "CODES", tmp_path / "codes.json")
    monkeypatch.setattr(make_figures, "FIGURES", tmp_path / "figures")
    assert make_figures.code_sunburst() is False  # no codes report yet

    groups = {"Fashion": ["Amazon_Fashion"], "Home and garden": ["Home_and_Kitchen"]}
    level1 = [
        {
            "code": c,
            "items": 100,
            "by_group": [90 - c, 10 + c],
            "level2_sizes": [60, 30],
            "level2_rest": 10,
            "level2_codes": 5,
        }
        for c in range(4)
    ]
    report = {"items": 400, "groups": groups, "level1": level1}
    (tmp_path / "codes.json").write_text(json.dumps(report))
    make_figures._style()
    assert make_figures.code_sunburst() is True
    assert (tmp_path / "figures" / "code_sunburst.pdf").stat().st_size > 0
