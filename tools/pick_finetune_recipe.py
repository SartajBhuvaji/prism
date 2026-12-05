"""Pick the 100M fine-tuning recipe from the sweep, and summarise its seeds.

    python tools/pick_finetune_recipe.py              # writes results/finetune/recipe.json
    python tools/pick_finetune_recipe.py --configs    # also prints the chosen configs' paths

For each start (pretrained, scratch) the recipe is the learning rate and dropout with the best
validation Recall@10 relative to that start's best run on each benchmark, averaged over the
benchmarks, so each benchmark counts equally. Only validation is used; test results are read
only to summarise the chosen recipes. Once the chosen configs have run with --seed 1 and 2, the
summary gives each start's test Recall@10 per benchmark over seeds 0-2 and the gain of the
pretrained start over the scratch one.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results/finetune"
SEEDS = (0, 1, 2)


def load(results: Path) -> list[dict[str, Any]]:
    return [json.loads(p.read_text()) for p in sorted(results.glob("ft-100m-*.json"))]


def recipe_key(report: dict[str, Any]) -> tuple[str, float, float]:
    cfg = report["config"]
    start = "pretrained" if cfg.get("init") else "scratch"
    return start, float(cfg["train"]["lr"]), float(cfg["model"]["dropout"])


def choose(reports: list[dict[str, Any]]) -> dict[str, Any]:
    """The chosen recipe per start, with every complete recipe's score."""
    sweep = [r for r in reports if r.get("seed_override") is None]
    valid: dict[tuple[str, float, float], dict[str, float]] = {}
    for r in sweep:
        valid.setdefault(recipe_key(r), {})[r["config"]["dataset"]] = r["valid_unconstrained"][
            "recall@10"
        ]
    benchmarks = sorted({b for scores in valid.values() for b in scores})
    out: dict[str, Any] = {}
    for start in ("pretrained", "scratch"):
        keys = [k for k in valid if k[0] == start and set(valid[k]) == set(benchmarks)]
        if not keys:
            continue
        best = {b: max(valid[k][b] for k in keys) for b in benchmarks}
        scores = {k: statistics.mean(valid[k][b] / best[b] for b in benchmarks) for k in keys}
        top = max(keys, key=lambda k: scores[k])
        out[start] = {
            "lr": top[1],
            "dropout": top[2],
            "score": round(scores[top], 4),
            "runs": sorted(r["name"] for r in sweep if recipe_key(r) == top),
            "all": [
                {
                    "lr": k[1],
                    "dropout": k[2],
                    "score": round(scores[k], 4),
                    "valid_recall@10": valid[k],
                }
                for k in sorted(keys, key=lambda k: -scores[k])
            ],
        }
    return out


def summarize(reports: list[dict[str, Any]], chosen: dict[str, Any]) -> dict[str, Any] | None:
    """Test Recall@10 over seeds for each chosen recipe, once every seed has run."""
    by_name = {r["name"]: r for r in reports}
    table: dict[str, dict[str, Any]] = {}
    for start, pick in chosen.items():
        for run in pick["runs"]:
            names = [run if s == 0 else f"{run}-seed{s}" for s in SEEDS]
            if not all(n in by_name for n in names):
                return None
            recalls = [by_name[n]["test_unconstrained"]["recall@10"] for n in names]
            dataset = by_name[run]["config"]["dataset"]
            table.setdefault(dataset, {})[start] = {
                "runs": names,
                "test_recall@10": recalls,
                "mean": round(statistics.mean(recalls), 4),
                "sd": round(statistics.stdev(recalls), 4),
            }
    for row in table.values():
        if "pretrained" in row and "scratch" in row:
            row["gain"] = round(row["pretrained"]["mean"] / row["scratch"]["mean"] - 1, 4)
    return table


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--results", type=Path, default=RESULTS)
    parser.add_argument("--configs", action="store_true", help="print the chosen configs' paths")
    args = parser.parse_args()

    reports = load(args.results)
    chosen = choose(reports)
    if set(chosen) != {"pretrained", "scratch"}:
        raise SystemExit("the sweep is incomplete: some recipe is missing a benchmark")
    out = {"selection": chosen, "test": summarize(reports, chosen)}
    (args.results / "recipe.json").write_text(json.dumps(out, indent=2) + "\n")
    for start, pick in chosen.items():
        print(
            f"{start}: lr {pick['lr']:g}, dropout {pick['dropout']:g} "
            f"(relative validation score {pick['score']})",
            file=sys.stderr,
        )
    if args.configs:
        for pick in chosen.values():
            for run in pick["runs"]:
                print(f"configs/finetune/{run}.yaml")
    if out["test"] is not None:
        for dataset, row in out["test"].items():
            print(f"{dataset}: {json.dumps(row)}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
