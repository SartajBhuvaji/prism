"""Titles and rating counts for the catalog (tools/build_item_titles.py), without the network."""

import gzip
import json
from pathlib import Path

import build_item_titles as bt
import numpy as np


def test_clean_makes_one_line() -> None:
    assert bt.clean("  Switch\tPro\n Controller ") == "Switch Pro Controller"
    assert bt.clean(None) == ""


def test_titles_from_lines_keeps_only_wanted_items() -> None:
    lines = [
        json.dumps({"parent_asin": "A1", "title": "Dock\n", "rating_number": 12}).encode(),
        b"",
        json.dumps({"parent_asin": "A2", "title": "Other", "rating_number": 5}).encode(),
        json.dumps({"parent_asin": "A3", "title": None, "rating_number": None}).encode(),
    ]
    assert bt.titles_from_lines(lines, {"A1", "A3"}) == {"A1": (12, "Dock"), "A3": (0, "")}


def test_fetch_skips_a_finished_category(tmp_path: Path) -> None:
    (tmp_path / "Software.tsv").write_text("A1\t3\tGame\n", encoding="utf-8")
    assert bt.fetch_category("Software", ["A1", "A2"], tmp_path) == ("Software", 1, 2)


def test_assemble_writes_catalog_order(tmp_path: Path) -> None:
    (tmp_path / "Toys.tsv").write_text("B2\t7\tPuzzle\n", encoding="utf-8")
    (tmp_path / "Games.tsv").write_text("B1\t40\tController\tBlack\n", encoding="utf-8")
    assert bt.assemble(["B1", "B9", "B2"], tmp_path, ["Games", "Toys"]) == (2, 3)
    with gzip.open(tmp_path / "item_titles.txt.gz", "rt", encoding="utf-8") as f:
        assert f.read().split("\n") == ["Controller\tBlack", "", "Puzzle", ""]
    assert np.load(tmp_path / "item_ratings.npy").tolist() == [40, 0, 7]
