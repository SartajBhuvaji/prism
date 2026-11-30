"""Generate the paper's figures from the results files.

    python tools/make_figures.py

Writes PDFs to docs/latex/figures/. Never edit those by hand; rerun this script. A figure whose
results files are missing is skipped with a message. Needs matplotlib (the notebook extra).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, cast

ROOT = Path(__file__).resolve().parent.parent
FIGURES = ROOT / "docs/latex/figures"
RESULTS = ROOT / "results/baselines"
CODES = ROOT / "results/tokenizer/a23-products-L4-codes.json"


# Validated categorical palette, light surface, in slot order; text and grid tokens.
PALETTE = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
BLUE, ORANGE, AQUA = PALETTE[:3]
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e7e7e7"

TOKENIZER_RUNS = {
    "Beauty": ("tiger-beauty", "tiger-beauty-universal", "tiger-beauty-products"),
    "Sports": ("tiger-sports-120k", "tiger-sports-universal-120k", "tiger-sports-products-120k"),
    "Toys": ("tiger-toys", "tiger-toys-universal", "tiger-toys-products"),
}
RUN_LABELS = (
    "Per-dataset IDs (3+1)",
    "Tokenizer v0.1, 8 categories (4+1)",
    "Tokenizer v0.2, all products (4+1)",
)


def _style() -> None:
    import matplotlib as mpl

    mpl.rcParams.update(
        {
            "font.size": 8,
            "axes.edgecolor": TEXT_2,
            "axes.labelcolor": TEXT,
            "axes.linewidth": 0.6,
            "xtick.color": TEXT_2,
            "ytick.color": TEXT_2,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.6,
            "grid.linestyle": "-",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "legend.frameon": False,
            "pdf.fonttype": 42,
        }
    )


def _load(name: str) -> dict[str, Any] | None:
    path = RESULTS / f"{name}.json"
    return json.loads(path.read_text()) if path.exists() else None


def validation_curves() -> bool:
    """Validation Recall@10 over training: per-dataset IDs against tokenizers v0.1 and v0.2."""
    import matplotlib.pyplot as plt

    runs = {dataset: tuple(_load(n) for n in names) for dataset, names in TOKENIZER_RUNS.items()}
    missing = [d for d, reports in runs.items() if any(r is None for r in reports)]
    if missing:
        print(f"skipping validation_curves: results missing for {', '.join(missing)}")
        return False

    fig, axes = plt.subplots(1, 3, figsize=(6.75, 1.9), sharey=False)
    for ax, (dataset, pair) in zip(axes, runs.items(), strict=True):
        for report, color, label in zip(pair, (BLUE, ORANGE, AQUA), RUN_LABELS, strict=True):
            assert report is not None
            steps = [h["step"] / 1000 for h in report["history"]]
            recall = [h["recall@10"] for h in report["history"]]
            ax.plot(
                steps, recall, color=color, linewidth=1.5, marker="o", markersize=3, label=label
            )
        ax.set_title(dataset, fontsize=8, color=TEXT)
        ax.set_xlabel("Training steps (thousands)")
    axes[0].set_ylabel("Validation Recall@10")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.1))
    fig.tight_layout()
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / "validation_curves.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {FIGURES / 'validation_curves.pdf'}")
    return True


def _tint(color: str, amount: float) -> tuple[float, float, float]:
    """Mix a colour with white; amount 0 keeps it, 1 gives white."""
    rgb = [int(color[i : i + 2], 16) / 255 for i in (1, 3, 5)]
    return (
        rgb[0] + (1 - rgb[0]) * amount,
        rgb[1] + (1 - rgb[1]) * amount,
        rgb[2] + (1 - rgb[2]) * amount,
    )


def code_sunburst() -> bool:
    """Tokenizer v0.2's first two code levels over all 27.4M items, by product group."""
    import math

    import matplotlib.pyplot as plt

    path = CODES
    if not path.exists():
        print("skipping code_sunburst: results/tokenizer/a23-products-L4-codes.json missing")
        return False
    report = json.loads(path.read_text())
    groups = list(report["groups"])
    total = report["items"]

    def dominant(code: dict[str, Any]) -> int:
        counts: list[int] = code["by_group"]
        return counts.index(max(counts))

    codes = sorted(report["level1"], key=lambda c: (dominant(c), -c["items"]))
    codes = [c for c in codes if c["items"] > 0]
    gap = 2 * math.pi * 0.002  # surface gap between groups
    span = 2 * math.pi - gap * len(groups)

    fig = plt.figure(figsize=(3.25, 3.25))
    from matplotlib.projections.polar import PolarAxes

    ax = cast(PolarAxes, fig.add_subplot(projection="polar"))
    ax.set_theta_zero_location("N")
    ax.set_theta_direction(-1)
    ax.axis("off")
    theta = 0.0
    blocks: dict[int, list[float]] = {}
    previous = None
    for code in codes:
        group = dominant(code)
        if previous is not None and group != previous:
            theta += gap
        previous = group
        width = span * code["items"] / total
        color = PALETTE[group]
        ax.bar(
            theta,
            0.45,
            width=width,
            bottom=0.35,
            align="edge",
            color=color,
            edgecolor="white",
            linewidth=0.15,
        )
        inner = theta
        # Alternate two tints so neighbouring level-2 codes stay apart without white edges.
        for i, size in enumerate(code["level2_sizes"]):
            w = width * size / code["items"]
            ax.bar(
                inner,
                0.32,
                width=w,
                bottom=0.82,
                align="edge",
                color=_tint(color, 0.3 if i % 2 == 0 else 0.55),
                linewidth=0,
            )
            inner += w
        if code["level2_rest"]:
            ax.bar(
                inner,
                0.32,
                width=width * code["level2_rest"] / code["items"],
                bottom=0.82,
                align="edge",
                color=GRID,
                linewidth=0,
            )
        blocks.setdefault(group, [theta, theta])[1] = theta + width
        theta += width

    for group, (start, end) in blocks.items():
        middle = (start + end) / 2
        x = math.sin(middle)
        label = (
            groups[group].replace(" and ", "\nand ", 1)
            if len(groups[group]) > 11
            else groups[group]
        )
        ax.text(
            middle,
            1.24,
            label,
            ha="left" if x > 0.15 else "right" if x < -0.15 else "center",
            va="center",
            fontsize=6,
            color=TEXT,
            linespacing=1.0,
        )
    ax.text(0, 0, f"{total / 1e6:.1f}M\nitems", ha="center", va="center", fontsize=7, color=TEXT)
    ax.set_ylim(0, 1.3)
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / "code_sunburst.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {FIGURES / 'code_sunburst.pdf'}")
    return True


def main() -> int:
    _style()
    validation_curves()
    code_sunburst()
    return 0


if __name__ == "__main__":
    sys.exit(main())
