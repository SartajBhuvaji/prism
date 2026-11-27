import gzip
import json
from pathlib import Path

import pytest

from prism.data import amazon


def write_gz(path: Path, lines: list[str]) -> None:
    with gzip.open(path, "wt", encoding="utf-8") as f:
        f.writelines(line + "\n" for line in lines)


def review(user: str, item: str, time: int) -> str:
    return json.dumps({"reviewerID": user, "asin": item, "unixReviewTime": time, "overall": 5.0})


def test_sequences_sort_by_time_and_keep_file_order_on_ties() -> None:
    reviews = [
        amazon.Review("u", "c", 3),
        amazon.Review("u", "a", 1),
        amazon.Review("u", "b2", 2),
        amazon.Review("u", "b1", 2),
        amazon.Review("u", "d", 4),
    ]
    assert amazon.build_sequences(reviews) == {"u": ["a", "b2", "b1", "c", "d"]}


def test_short_sequences_are_dropped() -> None:
    reviews = [amazon.Review("short", str(i), i) for i in range(4)]
    reviews += [amazon.Review("long", str(i), i) for i in range(5)]
    assert list(amazon.build_sequences(reviews)) == ["long"]


def test_leave_one_out() -> None:
    split = amazon.leave_one_out(list(range(25)), max_history=20)
    assert split.train == list(range(23))
    assert split.valid == amazon.Example(history=list(range(3, 23)), target=23)
    assert split.test == amazon.Example(history=list(range(4, 24)), target=24)


def test_leave_one_out_needs_three_items() -> None:
    with pytest.raises(ValueError):
        amazon.leave_one_out([1, 2])


def test_stats() -> None:
    stats = amazon.sequence_stats({"a": [0, 1, 2, 3, 4], "b": [1, 2, 3, 4, 5, 6, 7]})
    assert stats == {
        "users": 2,
        "items": 8,
        "interactions": 12,
        "mean_sequence_length": 6.0,
        "median_sequence_length": 6.0,
    }


def test_meta_is_parsed_as_literals_not_code(tmp_path: Path) -> None:
    path = tmp_path / "meta.json.gz"
    write_gz(path, ["{'asin': 'x', 'title': \"It's here\", 'price': 9.5}"])
    assert list(amazon.iter_meta(path)) == [{"asin": "x", "title": "It's here", "price": 9.5}]

    write_gz(path, ["__import__('os').getcwd()"])
    with pytest.raises(ValueError):
        list(amazon.iter_meta(path))


def test_prepare(tmp_path: Path) -> None:
    raw, out = tmp_path / "raw", tmp_path / "out"
    raw.mkdir()
    rows = [review("u1", f"B{i}", 100 + i) for i in range(5)]
    rows += [review("u2", f"B{i}", 200 - i) for i in range(1, 6)]
    rows += [review("u3", "B0", 1)]  # dropped: one review
    write_gz(raw / amazon.reviews_filename("beauty"), rows)
    write_gz(
        raw / amazon.meta_filename("beauty"),
        [
            "{'asin': 'B0', 'title': 'Soap', 'brand': 'Acme', 'categories': [['Beauty', 'Bath']], 'salesRank': {'Beauty': 1}}",
            "{'asin': 'B1', 'price': 3.0}",
            "{'asin': 'Z9', 'title': 'Not in any sequence'}",
        ],
    )

    stats = amazon.prepare("beauty", raw, out)

    assert stats["users"] == 2
    assert stats["items"] == 6
    assert stats["interactions"] == 10
    assert stats["items_without_meta"] == 4
    assert stats["items_without_title"] == 5
    assert len(stats["reviews_sha256"]) == 64

    items = amazon.load_items(out)
    assert [i["asin"] for i in items] == ["B0", "B1", "B2", "B3", "B4", "B5"]
    assert items[0] == {
        "index": 0,
        "asin": "B0",
        "title": "Soap",
        "brand": "Acme",
        "categories": [["Beauty", "Bath"]],
    }
    assert amazon.load_sequences(out) == {"u1": [0, 1, 2, 3, 4], "u2": [5, 4, 3, 2, 1]}
    assert json.loads((out / "stats.json").read_text()) == stats
