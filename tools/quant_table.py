"""Print the quantization quality study as markdown tables, for the runbook.

    python tools/quant_table.py [results/quant/quality-cpu.json]

One table per measure: overlap@10 and overlap@all with the full-precision engine (the share of
its results, user by user, the format still returns), then recall@10 and recall@all. A row per
format, a column per benchmark, rows ordered by mean overlap@10.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
DEFAULT = ROOT / "results/quant/quality-cpu.json"
SHORT = {"beauty": "Beauty", "sports": "Sports", "toys": "Toys"}
NAMES = {"fp8": "FP8", "int4": "INT4", "nvfp4": "NVFP4"}
MEASURES = ["overlap@10_reference", "overlap@all_reference", "recall@10", "recall@all"]


def label(engine: str, reference: str) -> str:
    """'prism-shared-fp32-wint4-kvfp8' -> 'INT4 weights, FP8 cache'."""
    rest = engine.removeprefix(reference)
    parts = []
    for piece in rest.split("-")[1:]:
        kind, fmt = ("weights", piece[1:]) if piece.startswith("w") else ("cache", piece[2:])
        parts.append(f"{NAMES[fmt]} {kind}")
    return ", ".join(parts) or "Full precision"


def tables(report: dict[str, Any]) -> str:
    reference = report["config"]["reference"]
    benchmarks = []
    rows: dict[str, dict[str, dict[str, float]]] = {}
    for model, entry in report["models"].items():
        bench = next(v for k, v in SHORT.items() if f"-{k}" in model)
        benchmarks.append(bench)
        for result in entry["results"]:
            rows.setdefault(label(result["engine"], reference), {})[bench] = result["quality"]

    def mean(name: str, measure: str) -> float:
        return sum(rows[name][b][measure] for b in benchmarks) / len(benchmarks)

    order = sorted(rows, key=lambda name: -mean(name, MEASURES[0]))
    out = []
    for measure in MEASURES:
        out.append(f"**{measure.removesuffix('_reference')}**\n")
        out.append("| Format | " + " | ".join(benchmarks) + " | Mean |")
        out.append("| --- |" + " ---: |" * (len(benchmarks) + 1))
        for name in order:
            cells = [f"{rows[name][b][measure]:.3f}" for b in benchmarks]
            out.append(f"| {name} | " + " | ".join(cells) + f" | {mean(name, measure):.3f} |")
        out.append("")
    users = {e["quality_users"] for e in report["models"].values()}
    out.append(f"Users per benchmark: {', '.join(map(str, sorted(users)))}.")
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    path = Path(args[0]) if args else DEFAULT
    print(tables(json.loads(path.read_text())))
    return 0


if __name__ == "__main__":
    sys.exit(main())
