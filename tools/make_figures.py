"""Generate the paper's figures from the results files.

    python tools/make_figures.py

Writes PDFs to docs/latex/figures/. Never edit those by hand; rerun this script. A figure whose
results files are missing is skipped with a message. Needs matplotlib (the notebook extra).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
FIGURES = ROOT / "docs/latex/figures"
RESULTS = ROOT / "results/baselines"

# Validated categorical slots 1 and 2 (light surface); text and grid tokens.
BLUE, ORANGE = "#257de0", "#f47230"
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e7e7e7"

TOKENIZER_PAIRS = {
    "Beauty": ("tiger-beauty", "tiger-beauty-universal"),
    "Sports": ("tiger-sports-120k", "tiger-sports-universal-120k"),
    "Toys": ("tiger-toys", "tiger-toys-universal"),
}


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
    """Validation Recall@10 over training, per-dataset IDs against the universal tokenizer."""
    import matplotlib.pyplot as plt

    runs = {dataset: (_load(a), _load(b)) for dataset, (a, b) in TOKENIZER_PAIRS.items()}
    missing = [d for d, (a, b) in runs.items() if a is None or b is None]
    if missing:
        print(f"skipping validation_curves: results missing for {', '.join(missing)}")
        return False

    fig, axes = plt.subplots(1, 3, figsize=(6.75, 1.9), sharey=False)
    for ax, (dataset, pair) in zip(axes, runs.items(), strict=True):
        for report, color, label in zip(
            pair,
            (BLUE, ORANGE),
            ("Per-dataset IDs (3+1)", "Universal tokenizer (4+1)"),
            strict=True,
        ):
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
    fig.legend(handles, labels, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.08))
    fig.tight_layout()
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / "validation_curves.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {FIGURES / 'validation_curves.pdf'}")
    return True


def main() -> int:
    _style()
    validation_curves()
    return 0


if __name__ == "__main__":
    sys.exit(main())
