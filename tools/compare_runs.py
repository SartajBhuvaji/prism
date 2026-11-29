"""Print tokenizer and retrieval results side by side, as Markdown tables.

    python tools/compare_runs.py --tokenizers a23-8-L4 a23-broad-L4 a23-products-L4 \\
        --runs tiger-beauty tiger-beauty-universal tiger-beauty-broad tiger-beauty-products

Tokenizers are read from results/tokenizer/<name>.json and runs from results/baselines/<name>.json.
For each run the table shows test Recall@10 and NDCG@10, and the change against the first run of
the same dataset in the list, so list the reference run first.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent


def load(kind: str, name: str) -> dict[str, Any]:
    path = ROOT / "results" / kind / f"{name}.json"
    if not path.exists():
        raise SystemExit(f"missing {path.relative_to(ROOT)}")
    report: dict[str, Any] = json.loads(path.read_text())
    return report


def tokenizer_table(names: list[str]) -> list[str]:
    lines = [
        "| Tokenizer | Training items | Fit sample | Benchmark | Domain seen | Collision rate | Largest group |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for name in names:
        r = load("tokenizer", name)
        items = r["training_content"]["items"]
        for category, stats in r["categories"].items():
            seen = stats.get("domain_in_training", stats["in_training_data"])
            c = stats["collisions"]
            lines.append(
                f"| {name} | {items:,} | {r['fit_sample'] or 'all'} | {category} | "
                f"{'yes' if seen else 'no'} | {c['collision_rate']:.4f} | {c['largest_group']} |"
            )
    return lines


def runs_table(names: list[str]) -> list[str]:
    lines = [
        "| Run | Dataset | Tokenizer | Steps (best) | Test Recall@10 | vs first | Test NDCG@10 | Validity | GPU |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    reference: dict[str, float] = {}
    for name in names:
        r = load("baselines", name)
        test = r["test_unconstrained"]
        dataset = r["config"]["dataset"]
        recall = test["recall@10"]
        reference.setdefault(dataset, recall)
        change = recall / reference[dataset] - 1
        best = max(r["history"], key=lambda h: h["recall@10"])["step"] if r["history"] else "-"
        lines.append(
            f"| {name} | {dataset} | {r['config']['tokenizer']} | {best} | {recall:.4f} | "
            f"{change:+.1%} | {test['ndcg@10']:.4f} | {test['validity']:.3f} | "
            f"{r['environment'].get('gpu', 'cpu')} |"
        )
    return lines


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--tokenizers", nargs="*", default=[])
    parser.add_argument("--runs", nargs="*", default=[])
    args = parser.parse_args()
    if args.tokenizers:
        print("\n".join(tokenizer_table(args.tokenizers)) + "\n")
    if args.runs:
        print("\n".join(runs_table(args.runs)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
