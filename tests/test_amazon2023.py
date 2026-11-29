import json
from pathlib import Path

import numpy as np
import pytest

from prism.data import amazon2023
from prism.tokenizer.store import EmbeddingStore
from prism.tokenizer.text import item_text


def record(asin: str, **fields: object) -> dict[str, object]:
    return {"parent_asin": asin, "title": f"Item {asin}", **fields}


def test_normalise_maps_2023_fields() -> None:
    item = amazon2023.normalise(
        record(
            "A1",
            store="Acme",
            categories=["Office Products", "Paper"],
            description=["Bright white.", "500 sheets."],
            features=["ignored when there is a description"],
        )
    )
    assert item == {
        "asin": "A1",
        "title": "Item A1",
        "brand": "Acme",
        "categories": [["Office Products", "Paper"]],
        "description": "Bright white. 500 sheets.",
    }
    assert item_text(item) == (
        "Title: Item A1; Brand: Acme; Category: Office Products > Paper; "
        "Description: Bright white. 500 sheets."
    )


def test_normalise_falls_back_to_features_brand_detail_and_main_category() -> None:
    item = amazon2023.normalise(
        record(
            "A2",
            store=None,
            details={"Brand": "Zed"},
            main_category="Appliances",
            features=["Quiet."],
        )
    )
    assert item["brand"] == "Zed"
    assert item["categories"] == [["Appliances"]]
    assert item["description"] == "Quiet."


def test_iter_items_skips_untitled(tmp_path: Path) -> None:
    path = tmp_path / "meta.jsonl"
    path.write_text(
        "\n".join(json.dumps(r) for r in [record("A"), {"parent_asin": "B", "title": ""}]) + "\n"
    )
    assert [i["asin"] for i in amazon2023.iter_items(path)] == ["A"]


def test_sample_is_seeded_and_ignores_file_order() -> None:
    items = [{"asin": f"A{i}"} for i in range(100)]
    a = amazon2023.sample(iter(items), cap=10, seed=0)
    b = amazon2023.sample(iter(reversed(items)), cap=10, seed=0)
    assert a == b
    assert len(a) == 10
    assert [i["asin"] for i in a] == sorted(i["asin"] for i in a)
    assert amazon2023.sample(iter(items), cap=10, seed=1) != a
    assert len(amazon2023.sample(iter(items), cap=None)) == 100


def fake_encode(texts: object) -> np.ndarray:
    rows = [[float(len(t)), 1.0, 2.0] for t in texts]  # type: ignore[attr-defined]
    return np.asarray(rows, dtype=np.float32)


def test_store_writes_shards_and_resumes(tmp_path: Path) -> None:
    store = EmbeddingStore(tmp_path / "emb")
    texts = [f"text {i}" * (i + 1) for i in range(7)]
    calls: list[int] = []

    def encode(batch: object) -> np.ndarray:
        calls.append(len(batch))  # type: ignore[arg-type]
        return fake_encode(batch)

    store.write(texts, encode, {"model": "m"}, shard_size=3)
    assert [p.name for p in store.shards] == [
        "shard_00000.npy",
        "shard_00001.npy",
        "shard_00002.npy",
    ]
    assert calls == [3, 3, 1]
    assert len(store) == 7
    stacked = np.concatenate(list(store.chunks()))
    assert stacked.dtype == np.float32
    np.testing.assert_array_equal(stacked, fake_encode(texts))

    store.shards[1].unlink()
    store.write(texts, encode, {"model": "m"}, shard_size=3)
    assert calls == [3, 3, 1, 3]

    store.write(texts, encode, {"model": "other"}, shard_size=3)
    assert calls == [3, 3, 1, 3, 3, 3, 1]


def test_category_groups() -> None:
    assert len(set(amazon2023.ALL_CATEGORIES)) == len(amazon2023.ALL_CATEGORIES) == 34
    assert set(amazon2023.NOT_PRODUCTS) <= set(amazon2023.ALL_CATEGORIES)
    assert set(amazon2023.CATEGORIES) <= set(amazon2023.BROAD_CATEGORIES)
    assert "Books" not in amazon2023.PRODUCT_CATEGORIES
    covering = {c for d in amazon2023.BENCHMARK_DOMAINS.values() for c in d}
    assert covering <= set(amazon2023.PRODUCT_CATEGORIES)
    assert not covering & set(amazon2023.BROAD_CATEGORIES)
    assert set(amazon2023.BROAD_CATEGORIES) | covering == set(amazon2023.PRODUCT_CATEGORIES)


def test_store_writes_batches_without_holding_every_text(tmp_path: Path) -> None:
    texts = [f"text {i}" * (i + 1) for i in range(7)]
    whole, streamed = EmbeddingStore(tmp_path / "a"), EmbeddingStore(tmp_path / "b")
    whole.write(texts, fake_encode, {"model": "m"}, shard_size=3)
    streamed.write_batches(
        iter([texts[:3], texts[3:6], texts[6:]]), 7, fake_encode, {"model": "m"}, shard_size=3
    )
    np.testing.assert_array_equal(
        np.concatenate(list(whole.chunks())), np.concatenate(list(streamed.chunks()))
    )
    assert json.loads((tmp_path / "a/meta.json").read_text()) == json.loads(
        (tmp_path / "b/meta.json").read_text()
    )
    with pytest.raises(ValueError, match="expected 3"):
        EmbeddingStore(tmp_path / "c").write_batches(
            iter([texts[:2], texts[2:5]]), 5, fake_encode, {}, shard_size=3
        )
    with pytest.raises(ValueError, match="expected 6"):
        EmbeddingStore(tmp_path / "d").write_batches(
            iter([texts[:3], texts[3:6], texts[6:]]), 6, fake_encode, {}, shard_size=3
        )
