"""The Space demo's logic (spaces/generator_demo/recommender.py), on a small made-up catalog."""

import gzip
from pathlib import Path

import hf_upload_space
import numpy as np
import pytest
import recommender as rec
from recommender import CODE, LEVELS, SIZE, Catalog


def make_catalog() -> Catalog:
    sids = np.array(
        [
            [1, 2, 3, 4, 0],
            [1, 2, 3, 5, 0],
            [1, 2, 9, 9, 0],
            [7, 7, 7, 7, 0],
            [7, 7, 7, 7, 1],
        ]
    )
    return Catalog(
        sids,
        ["A0", "A1", "A2", "A3", "A4"],
        ["Video_Games", "Toys_and_Games"],
        np.array([0, 0, 0, 1, 1]),
        [
            "Wireless Controller for Switch",
            "Switch Pro Controller, Black",
            "Charging Dock",
            "Wooden Puzzle \u2013 500 Pieces",
            "",
        ],
        np.array([10, 500, 3, 40, 0]),
    )


def tokens(codes: list[int]) -> list[int]:
    return [CODE + level * SIZE + c for level, c in enumerate(codes)] + [rec.EOS]


def test_lookup_finds_items_by_their_codes() -> None:
    catalog = make_catalog()
    for item, codes in enumerate(catalog.sids):
        assert catalog.lookup(codes) == item
    assert catalog.lookup(np.array([1, 2, 3, 4, 1])) is None


def test_search_needs_every_word_and_ranks_by_ratings() -> None:
    catalog = make_catalog()
    assert catalog.search("controller switch") == [1, 0]  # 500 ratings before 10
    assert catalog.search("PRO controller") == [1]
    assert catalog.search("controller", category=1) == []
    assert catalog.search("puzzle") == [3]
    assert catalog.search("\u2013") == [3]  # non-ASCII titles are searchable (an en dash)
    assert catalog.search("   ") == []
    assert catalog.search("controller", limit=1) == [1]


def test_prompt_is_user_codes_and_eos() -> None:
    catalog = make_catalog()
    prompt = catalog.prompt([0, 3])
    assert prompt[0] == rec.user_token("demo")
    assert prompt[1:] == tokens([1, 2, 3, 4, 0])[:-1] + tokens([7, 7, 7, 7, 0])
    long = catalog.prompt([0] * 25)
    assert len(long) == 1 + rec.MAX_HISTORY * LEVELS + 1


def test_pick_drops_invalid_seen_and_other_categories() -> None:
    catalog = make_catalog()
    beams = [
        tokens([1, 2, 3, 4, 0]),  # item 0: in the history
        tokens([1, 2, 3, 4, 3]),  # no such item
        tokens([7, 7, 7, 7, 0]),  # item 3, another category
        tokens([1, 2, 3, 5, 0]),  # item 1
        tokens([1, 2, 3, 5, 0]),  # item 1 again
        tokens([1, 2, 9, 9, 0]),  # item 2
    ]
    result = catalog.pick(beams, history=[0], count=10)
    assert [r.item for r in result.recommendations] == [3, 1, 2]
    assert [r.shared for r in result.recommendations] == [0, 3, 2]
    assert (result.beams, result.valid, result.in_history, result.outside) == (6, 5, 1, 0)
    probabilities = [0.5, 0.2, 0.1, 0.05, 0.04, 0.01]
    with_p = catalog.pick(beams, history=[0], count=10, probabilities=probabilities)
    assert [r.probability for r in with_p.recommendations] == [0.1, 0.05, 0.01]
    in_games = catalog.pick(beams, history=[0], count=10, category=0)
    assert [r.item for r in in_games.recommendations] == [1, 2]
    assert (in_games.in_history, in_games.outside) == (1, 1)
    assert [r.item for r in catalog.pick(beams, [0], count=1).recommendations] == [3]


def test_pick_ignores_beams_that_end_early_or_leave_the_codebook() -> None:
    catalog = make_catalog()
    short = [CODE, rec.EOS]
    outside = [CODE + level * SIZE + c for level, c in enumerate([1, 2, 3, 4, 0])]
    outside[2] = 5  # a user token where a code should be
    result = catalog.pick([short, outside], history=[3], count=10)
    assert (result.recommendations, result.valid) == ([], 0)


def test_catalog_rejects_mismatched_arrays() -> None:
    catalog = make_catalog()
    asins = [catalog.asin(i) for i in range(len(catalog))]
    with pytest.raises(ValueError, match="differ"):
        Catalog(catalog.sids, asins[:-1], [], catalog.item_category, [""] * 5, catalog.ratings)
    with pytest.raises(ValueError, match="differ"):
        Catalog(catalog.sids, asins, [], catalog.item_category, ["a"] * 4, catalog.ratings)


def test_titles_and_asins_read_back() -> None:
    catalog = make_catalog()
    assert len(catalog) == 5
    assert catalog.title(3) == "Wooden Puzzle \u2013 500 Pieces"
    assert catalog.title(4) == ""
    assert catalog.asin(2) == "A2"
    assert catalog.find("A3") == 3
    assert catalog.find("B9") is None
    # The file form: titles joined by newlines, ending in one, as build_item_titles.py writes.
    blob = "".join(catalog.title(i) + "\n" for i in range(5)).encode()
    from_file = Catalog(
        catalog.sids,
        ["A0", "A1", "A2", "A3", "A4"],
        [],
        catalog.item_category,
        blob,
        catalog.ratings,
    )
    assert [from_file.title(i) for i in range(5)] == [catalog.title(i) for i in range(5)]
    assert from_file.search("puzzle") == [3]


def test_shared_prefix_and_format() -> None:
    a, b = np.array([1, 2, 3, 4, 0]), np.array([1, 2, 9, 4, 0])
    assert rec.shared_prefix(a, b) == 2
    assert rec.shared_prefix(a, a) == LEVELS
    assert rec.format_sid(a) == "1-2-3-4-0"


def test_upload_checks_titles_fit_the_catalog(tmp_path: Path) -> None:
    with gzip.open(tmp_path / "item_titles.txt.gz", "wt", encoding="utf-8") as f:
        f.write("Switch Pro Controller\n\nCharging Dock\n")
    np.save(tmp_path / "item_ratings.npy", np.array([500, 0, 3], dtype=np.int32))
    assert hf_upload_space.check_titles(tmp_path, 3) == 2
    with pytest.raises(SystemExit, match="for 4 items"):
        hf_upload_space.check_titles(tmp_path, 4)
    out = tmp_path / "out"
    files = hf_upload_space.stage(tmp_path, out)
    assert sorted(p.name for p in out.iterdir()) == sorted(files)
    assert "app_file: app.py" in (out / "README.md").read_text()


def test_funnel_narrows_to_one_item() -> None:
    catalog = make_catalog()
    steps = catalog.funnel(catalog.sids[1])
    assert [s.count for s in steps] == [5, 3, 3, 2, 1, 1]
    assert [s.code for s in steps] == [None, 1, 2, 3, 5, 0]
    assert steps[0].example == 1  # the most rated item overall
    assert (steps[1].top_category, steps[1].top_share) == (0, 1.0)
    assert steps[0].top_share == 3 / 5
    assert steps[-1].example == 1
