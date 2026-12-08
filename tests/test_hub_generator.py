"""The pretrained generator's model card (tools/hf_upload_generator.py), from committed results."""

import ast
import json
import re
from pathlib import Path

import hf_upload_generator as gen

ROOT = Path(__file__).resolve().parent.parent
RESULT = json.loads((ROOT / "results/pretrain/decoder-100m-release.json").read_text())


def test_card_is_filled_from_the_results() -> None:
    card = gen.render_card(
        "sartajbhuvaji/prism-ads-semantic-id-generative-retrieval-100m", "none", "0", RESULT
    )
    assert "{{" not in card
    assert "license:" not in card
    assert "educational use only" in card
    assert f"{RESULT['in_domain_test_mean']['recall@10']:.4f}" in card
    assert "results/pretrain/decoder-100m-release.json" in card
    assert "results/finetune/recipe.json" in card
    # One row per category, then the mean, and one row per fine-tuning benchmark.
    assert card.count("\n| Video Games |") == 1
    assert card.count("\n| **Mean** |") == 1
    assert all(card.count(f"\n| {b} |") == 1 for b in ("Beauty", "Sports", "Toys"))
    snippets = re.findall(r"```python\n(.*?)```", card, re.S)
    assert len(snippets) == 2  # the example, then the one-category continuation
    ast.parse("\n".join(snippets))
    assert "sartajbhuvaji/prism-ads-semantic-id-generative-retrieval-100m" in snippets[0]
    assert card.count("](https://github.com/") == 3


def test_card_with_a_licence_declares_it() -> None:
    card = gen.render_card("user/repo", "mit", "0", RESULT)
    assert card.startswith("---\nlicense: mit\n")
