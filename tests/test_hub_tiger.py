"""The baseline generator's model card (tools/hf_upload_tiger.py), from committed results."""

import ast
import json
import re
from pathlib import Path

import hf_upload_tiger as tiger
import pytest

ROOT = Path(__file__).resolve().parent.parent


@pytest.mark.parametrize("name", ["tiger-beauty", "tiger-sports-120k", "tiger-toys"])
def test_card_is_filled_from_the_results(name: str) -> None:
    result = json.loads((ROOT / f"results/baselines/{name}.json").read_text())
    dataset = result["config"]["dataset"]
    card = tiger.render_card(name, f"sartajbhuvaji/prism-tiger-{dataset}", "none", "0", result, 100)
    assert "{{" not in card
    assert "license:" not in card
    assert "educational use only" in card
    assert f"{result['test_unconstrained']['recall@10']:.4f}" in card
    assert f"results/baselines/{name}.json" in card
    assert card.count("\n| 1024 |") == 1  # one row per beam width from the benchmark
    # The usage snippet is valid Python.
    snippet = re.search(r"```python\n(.*?)```", card, re.S)
    assert snippet is not None
    ast.parse(snippet.group(1))


def test_card_with_a_licence_declares_it() -> None:
    result = json.loads((ROOT / "results/baselines/tiger-toys.json").read_text())
    card = tiger.render_card("tiger-toys", "user/repo", "mit", "0", result, 100)
    assert card.startswith("---\nlicense: mit\n")


def test_comparison_says_above_or_below() -> None:
    tiger_paper = {"recall@10": 0.07}
    assert "1% above GenRec" in tiger._comparison({"recall@10": 0.0482}, tiger_paper, (0, 0.0477))
    assert "6% below GenRec" in tiger._comparison({"recall@10": 0.0321}, tiger_paper, (0, 0.0342))
