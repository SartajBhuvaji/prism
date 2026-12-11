import json
from pathlib import Path
from typing import Any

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


def test_release_categories_add_the_benchmark_domains() -> None:
    from prism.data import amazon2023_5core as fivecore

    assert len(fivecore.RELEASE_CATEGORIES) == 21
    added = set(fivecore.RELEASE_CATEGORIES) - set(fivecore.PRETRAIN_CATEGORIES)
    assert added == {c for d in amazon2023.BENCHMARK_DOMAINS.values() for c in d}


def test_committed_sweep_configs_are_current(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import make_finetune_sweep as sweep

    monkeypatch.setattr(sweep, "OUT", tmp_path)
    sweep.main()
    committed = sweep.ROOT / "configs/finetune"
    written = sorted(p.name for p in tmp_path.glob("*.yaml"))
    assert written == sorted(p.name for p in committed.glob("*.yaml"))
    assert len(written) == 36
    for name in written:
        assert (tmp_path / name).read_text() == (committed / name).read_text()


def _report(
    dataset: str, start: str, lr: float, dropout: float, valid: float, **extra: object
) -> dict[str, Any]:
    cfg: dict[str, Any] = {"dataset": dataset, "train": {"lr": lr}, "model": {"dropout": dropout}}
    if start == "pretrained":
        cfg["init"] = "models/pretrain/decoder-100m"
    name = f"ft-100m-{dataset}-{start}-{lr}-{dropout}"
    return {
        "name": name,
        "config": cfg,
        "seed_override": None,
        "valid_unconstrained": {"recall@10": valid},
        "test_unconstrained": {"recall@10": valid / 2},
        **extra,
    }


def test_pick_finetune_recipe_weighs_benchmarks_equally() -> None:
    import pick_finetune_recipe as pick

    reports = [
        # Recipe A wins big on beauty, recipe B wins on both other benchmarks by a little.
        _report("beauty", "pretrained", 1e-4, 0.1, 0.10),
        _report("toys", "pretrained", 1e-4, 0.1, 0.050),
        _report("sports", "pretrained", 1e-4, 0.1, 0.030),
        _report("beauty", "pretrained", 3e-5, 0.2, 0.08),
        _report("toys", "pretrained", 3e-5, 0.2, 0.052),
        _report("sports", "pretrained", 3e-5, 0.2, 0.031),
        # Scratch: one complete recipe and one missing a benchmark, which is ignored.
        _report("beauty", "scratch", 3e-4, 0.1, 0.06),
        _report("toys", "scratch", 3e-4, 0.1, 0.04),
        _report("sports", "scratch", 3e-4, 0.1, 0.02),
        _report("beauty", "scratch", 1e-4, 0.2, 0.09),
    ]
    chosen = pick.choose(reports)
    # A: mean(1, 50/52, 30/31) = 0.9752; B: mean(0.8, 1, 1) = 0.9333.
    assert (chosen["pretrained"]["lr"], chosen["pretrained"]["dropout"]) == (1e-4, 0.1)
    assert len(chosen["pretrained"]["runs"]) == 3
    assert (chosen["scratch"]["lr"], chosen["scratch"]["dropout"]) == (3e-4, 0.1)
    assert len(chosen["scratch"]["all"]) == 1
    # Seed runs are not part of the selection, and the summary waits for every seed.
    assert pick.summarize(reports, chosen) is None
    seeds = []
    for r in reports:
        if r["name"] in chosen["pretrained"]["runs"] + chosen["scratch"]["runs"]:
            for s in (1, 2):
                seeds.append({**r, "name": f"{r['name']}-seed{s}", "seed_override": s})
    assert pick.choose(reports + seeds) == chosen
    table = pick.summarize(reports + seeds, chosen)
    assert table is not None
    assert table["beauty"]["pretrained"]["mean"] == 0.05
    assert table["beauty"]["gain"] == round(0.05 / 0.03 - 1, 4)


def test_check_gpu_fails_clearly_without_a_gpu(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    torch = pytest.importorskip("torch")
    import check_gpu

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert check_gpu.main([]) == 1
    assert "no CUDA GPU" in capsys.readouterr().err


def test_check_quant_fails_clearly_without_a_gpu(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    import check_quant

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert check_quant.main(["--checkpoint", str(tmp_path)]) == 1
    assert "no CUDA GPU" in capsys.readouterr().err


def test_quant_table_names_formats_and_orders_by_overlap() -> None:
    import quant_table

    ref = "prism-shared-fp32"
    assert quant_table.label(ref, ref) == "Full precision"
    assert quant_table.label(f"{ref}-wint4-kvfp8", ref) == "INT4 weights, FP8 cache"
    assert quant_table.label(f"{ref}-kvint4", ref) == "INT4 cache"

    def result(engine: str, overlap: float) -> dict[str, object]:
        quality = {m: overlap for m in quant_table.MEASURES}
        return {"engine": engine, "quality": quality}

    report = {
        "config": {"reference": ref},
        "models": {
            "ft-100m-toys-x": {
                "quality_users": 300,
                "results": [
                    result(f"{ref}-wnvfp4", 0.7),
                    result(ref, 1.0),
                    result(f"{ref}-wfp8", 0.9),
                ],
            }
        },
    }
    lines = quant_table.tables(report).splitlines()
    assert lines[2] == "| Format | Toys | Mean |"
    assert [line.split(" | ")[0] for line in lines[4:7]] == [
        "| Full precision",
        "| FP8 weights",
        "| NVFP4 weights",
    ]
