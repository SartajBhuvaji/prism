import json
from pathlib import Path

import build_amazon2023_content as build
import pytest
import train_tokenizer

from prism.data import amazon2023


def test_expand_groups_and_domains() -> None:
    products = train_tokenizer.expand(["amazon2023-full/products"])
    broad = train_tokenizer.expand(["amazon2023-full/broad"])
    assert len(products) == len(amazon2023.PRODUCT_CATEGORIES)
    assert "amazon2023-full/Toys_and_Games" in products
    assert "amazon2023-full/Toys_and_Games" not in broad
    assert train_tokenizer.expand(["beauty", "amazon2023/Appliances"]) == [
        "amazon2014/beauty",
        "amazon2023/Appliances",
    ]
    with pytest.raises(SystemExit):
        train_tokenizer.expand(["amazon2023-full/Nope"])

    assert train_tokenizer.domain_in_training("toys", products)
    assert not train_tokenizer.domain_in_training("toys", broad)
    assert train_tokenizer.domain_in_training("beauty", ["amazon2023/All_Beauty"])
    assert train_tokenizer.domain_in_training("sports", ["amazon2014/sports"])


def test_read_stage_keeps_everything_or_a_seeded_sample(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    raw = tmp_path / "raw"
    raw.mkdir()
    rows = [{"parent_asin": f"A{i:02d}", "title": f"Item {i}"} for i in range(20)]
    rows.append({"parent_asin": "B00", "title": ""})  # untitled, dropped
    (raw / amazon2023.filename("Toys_and_Games")).write_text(
        "".join(json.dumps(r) + "\n" for r in rows)
    )
    monkeypatch.setattr(amazon2023, "download", lambda c, d: d / amazon2023.filename(c))

    full = build.read("Toys_and_Games", raw, tmp_path / "full", cap=0, seed=0, drop_raw=False)
    assert (full["items_with_title"], full["sampled"]) == (20, 20)
    asins = (tmp_path / "full/asins.txt").read_text().split()
    assert asins == [f"A{i:02d}" for i in range(20)]  # file order

    capped = build.read("Toys_and_Games", raw, tmp_path / "cap", cap=5, seed=0, drop_raw=False)
    assert capped["sampled"] == 5
    assert (tmp_path / "cap/asins.txt").read_text().split() == sorted(
        r["asin"]
        for r in amazon2023.sample(amazon2023.iter_items(raw / "meta_Toys_and_Games.jsonl"), 5)
    )

    # A finished read is reused; a different cap reads again.
    assert build.read("Toys_and_Games", raw, tmp_path / "full", 0, 0, False) == full
    build.read("Toys_and_Games", raw, tmp_path / "full", cap=3, seed=0, drop_raw=True)
    assert len((tmp_path / "full/asins.txt").read_text().split()) == 3
    assert not (raw / "meta_Toys_and_Games.jsonl").exists()

    batches = list(build.text_batches(tmp_path / "full/items.jsonl", 2))
    assert [len(b) for b in batches] == [2, 1]
