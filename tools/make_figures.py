"""Generate the paper's figures from the results files.

    python tools/make_figures.py

Writes PDFs to docs/latex/figures/, light and dark PNGs of the benchmark figure to
results/bench/ for the README, and light and dark PNGs of the Phase 3 engine comparison to
docs/design/figures/. Never edit those by hand; rerun this script. A figure whose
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
BENCH = ROOT / "results/bench/baseline.json"
PHASE3 = ROOT / "results/bench/phase3.json"
DESIGN_FIGURES = ROOT / "docs/design/figures"


# Validated categorical palette, light surface, in slot order; text and grid tokens.
PALETTE = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
BLUE, ORANGE, AQUA = PALETTE[:3]
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e7e7e7"
# The same roles stepped for a dark surface (validated separately; used for README images).
THEMES = {
    "light": {
        "surface": "#ffffff",
        "text": TEXT,
        "text_2": TEXT_2,
        "grid": GRID,
        "series": PALETTE[:3],
    },
    "dark": {
        "surface": "#191919",
        "text": "#efefef",
        "text_2": "#9c9c9c",
        "grid": "#303030",
        "series": ("#338ced", "#e76624", "#00a888"),
    },
}
PRETRAIN = ROOT / "results/pretrain"
FINETUNE = ROOT / "results/finetune"
PRETRAIN_RUNS = {
    "100M": "decoder-100m",
    "100M release": "decoder-100m-release",
}
FINETUNE_BENCHMARKS = {"Beauty": "beauty", "Sports": "sports-120k", "Toys": "toys"}
# (start, recipe) -> (label, colour, line style): colour is the start, line style the recipe.
FINETUNE_SERIES = {
    ("pre", "lr1e-4-d20"): ("Pretrained, tuned recipe", BLUE, "-"),
    ("scratch", "lr1e-4-d20"): ("Scratch, tuned recipe", ORANGE, "-"),
    ("pre", "lr3e-4-d10"): ("Pretrained, inherited recipe", BLUE, "--"),
    ("scratch", "lr3e-4-d10"): ("Scratch, inherited recipe", ORANGE, "--"),
}
BENCH_MODELS = {"Beauty": "tiger-beauty", "Sports": "tiger-sports-120k", "Toys": "tiger-toys"}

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


def _json(path: Path) -> dict[str, Any] | None:
    return json.loads(path.read_text()) if path.exists() else None


def pretraining_curves() -> bool:
    """Validation Recall@10 over pretraining for the 100M generator and the release generator."""
    import matplotlib.pyplot as plt

    runs = {label: _json(PRETRAIN / f"{name}.json") for label, name in PRETRAIN_RUNS.items()}
    if any(r is None for r in runs.values()):
        print("skipping pretraining_curves: results missing")
        return False
    fig, ax = plt.subplots(figsize=(3.25, 2.0))
    for (label, report), color in zip(runs.items(), (BLUE, ORANGE), strict=True):
        assert report is not None
        steps = [h["step"] / 1000 for h in report["history"]]
        recall = [h["recall@10"] for h in report["history"]]
        ax.plot(steps, recall, color=color, linewidth=1.5, label=label)
        best = max(report["history"], key=lambda h: h["recall@10"])
        ax.plot(
            best["step"] / 1000,
            best["recall@10"],
            "o",
            color=color,
            markersize=4,
            markeredgecolor="white",
            markeredgewidth=0.8,
        )
        ax.annotate(
            label,
            (steps[-1], recall[-1]),
            xytext=(4, 0),
            textcoords="offset points",
            va="center",
            fontsize=7,
            color=TEXT,
        )
    ax.set_xlabel("Training steps (thousands)")
    ax.set_ylabel("Validation Recall@10")
    ax.set_xlim(0, 240)
    ax.set_ylim(bottom=0)
    ax.legend(loc="lower right", fontsize=7)
    fig.tight_layout()
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / "pretraining_curves.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {FIGURES / 'pretraining_curves.pdf'}")
    return True


def finetune_curves() -> bool:
    """Validation Recall@10 over fine-tuning the 100M model, pretrained against from scratch,
    with the tuned recipe and the one inherited from the 5M model (seed 0, checks every 1,000)."""
    import matplotlib.pyplot as plt

    runs = {
        title: {
            key: _json(FINETUNE / f"ft-100m-{bench}-{key[0]}-{key[1]}.json")
            for key in FINETUNE_SERIES
        }
        for title, bench in FINETUNE_BENCHMARKS.items()
    }
    if any(r is None for series in runs.values() for r in series.values()):
        print("skipping finetune_curves: results missing")
        return False
    fig, axes = plt.subplots(1, 3, figsize=(6.75, 1.9))
    for ax, (title, series) in zip(axes, runs.items(), strict=True):
        for key, report in series.items():
            assert report is not None
            label, color, style = FINETUNE_SERIES[key]
            steps = [h["step"] / 1000 for h in report["history"]]
            recall = [h["recall@10"] for h in report["history"]]
            ax.plot(steps, recall, color=color, linestyle=style, linewidth=1.3, label=label)
            best = max(report["history"], key=lambda h: h["recall@10"])
            ax.plot(
                best["step"] / 1000,
                best["recall@10"],
                "o",
                color=color,
                markersize=4,
                markeredgecolor="white",
                markeredgewidth=0.8,
            )
        ax.set_title(title, fontsize=8, color=TEXT)
        ax.set_xlabel("Training steps (thousands)")
        ax.set_ylim(bottom=0)
    axes[0].set_ylabel("Validation Recall@10")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.1))
    fig.tight_layout()
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / "finetune_curves.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {FIGURES / 'finetune_curves.pdf'}")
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


def _bench_points() -> dict[str, list[tuple[int, float, float]]] | None:
    """(beams, requests per second at the largest batch, Recall@all) per dataset, float16."""
    if not BENCH.exists():
        return None
    models = json.loads(BENCH.read_text())["models"]
    points = {}
    for dataset, name in BENCH_MODELS.items():
        rows = []
        for result in models[name]["results"]:
            if not result["engine"].endswith("fp16"):
                continue
            largest = max(result["speed"], key=lambda s: s["batch_size"])
            rows.append(
                (result["beams"], largest["requests_per_second"], result["quality"]["recall@all"])
            )
        points[dataset] = sorted(rows)
    return points


def recall_throughput(theme: str = "light", out: Path | None = None) -> bool:
    """Recall over every returned candidate against throughput, one line per dataset, one point
    per beam width."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FixedLocator, NullLocator

    points = _bench_points()
    if points is None:
        print("skipping recall_throughput: results/bench/baseline.json missing")
        return False
    t = THEMES[theme]
    with plt.rc_context(
        {
            "axes.edgecolor": t["text_2"],
            "axes.labelcolor": t["text"],
            "xtick.color": t["text_2"],
            "ytick.color": t["text_2"],
            "grid.color": t["grid"],
            "figure.facecolor": t["surface"],
            "axes.facecolor": t["surface"],
            "savefig.facecolor": t["surface"],
        }
    ):
        fig, ax = plt.subplots(figsize=(3.4, 2.4))
        ax.set_xscale("log")
        ax.set_xlim(45, 1400)
        ax.set_ylim(0, 0.55)
        ends = {}
        for (dataset, rows), color in zip(points.items(), t["series"], strict=True):
            _, rps, recall = zip(*rows, strict=True)
            ax.plot(
                rps,
                recall,
                color=color,
                linewidth=1.5,
                marker="o",
                markersize=4,
                markeredgecolor=t["surface"],
                markeredgewidth=0.8,
                label=dataset,
            )
            ends[dataset] = (rps[0], recall[0])
        # Name each line at its 128-beam end, pushed apart so the names never overlap.
        gap, last = 8.0, None
        for dataset, (x, y) in sorted(ends.items(), key=lambda e: -e[1][1]):
            y_pt = ax.transData.transform((x, y))[1] * 72 / fig.dpi
            shift = 0.0 if last is None else min(0.0, last - gap - y_pt)
            last = y_pt + shift
            ax.annotate(
                dataset,
                (x, y),
                xytext=(6, shift),
                textcoords="offset points",
                va="center",
                color=t["text"],
                fontsize=7,
            )
        # Beam widths under the bottom line only: every line has points at the same widths.
        bottom = min(points.values(), key=lambda rows: rows[-1][2])
        for beams, x, y in bottom:
            ax.annotate(
                f"{beams}",
                (x, y),
                xytext=(0, -11),
                textcoords="offset points",
                ha="center",
                color=t["text_2"],
                fontsize=6.5,
            )
        ticks = [50, 100, 200, 500, 1000]
        ax.xaxis.set_major_locator(FixedLocator(ticks))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_xticklabels([str(v) for v in ticks])
        ax.set_xlabel("Requests per second at the largest batch (log scale)")
        ax.set_ylabel("Recall over all returned candidates")
        ax.text(
            0.0,
            1.02,
            "Numbers under points: beam width",
            transform=ax.transAxes,
            color=t["text_2"],
            fontsize=6.5,
        )
        ax.legend(loc="lower left", fontsize=7, labelcolor=t["text"])
        fig.tight_layout()
        if out is None:
            FIGURES.mkdir(parents=True, exist_ok=True)
            out = FIGURES / "recall_throughput.pdf"
        fig.savefig(out, bbox_inches="tight", dpi=200)
        plt.close(fig)
    print(f"wrote {out}")
    return True


# Decoder engines in the Phase 3 comparison, in a fixed colour order: a filter never repaints them.
ENGINE_NAMES = {
    "hf-generate-fp16": "Decoder, generate",
    "prism-shared-fp16": "Decoder, shared history",
    "prism-graph-fp16": "Decoder, shared history + CUDA graphs",
}
PHASE3_DECODER = "decoder/decoder-beauty-dropout"
PHASE3_T5 = "tiger/tiger-beauty"


def engine_speed(theme: str = "light", out: Path | None = None) -> bool:
    """Throughput against batch size at 128 and 1024 beams, and batch-1 latency, per decoder
    engine on Beauty, with the T5 under generate as a reference, from the Phase 3 run."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

    if not PHASE3.exists():
        print(f"skipping engine_speed: {PHASE3.relative_to(ROOT)} missing")
        return False
    report = json.loads(PHASE3.read_text())
    runs = {
        (r["engine"], r["beams"]): r
        for r in report["models"][PHASE3_DECODER]["results"]
        if not r["reference"]
    }
    t5 = {
        r["beams"]: r
        for r in report["models"][PHASE3_T5]["results"]
        if r["engine"] == "hf-generate-fp16"
    }
    widths = [b for b in (128, 1024) if any(k[1] == b for k in runs)]
    t = THEMES[theme]
    colors = dict(zip(ENGINE_NAMES, t["series"], strict=True))
    with plt.rc_context(
        {
            "axes.edgecolor": t["text_2"],
            "axes.labelcolor": t["text"],
            "xtick.color": t["text_2"],
            "ytick.color": t["text_2"],
            "grid.color": t["grid"],
            "figure.facecolor": t["surface"],
            "axes.facecolor": t["surface"],
            "savefig.facecolor": t["surface"],
        }
    ):
        fig, axes = plt.subplots(1, len(widths) + 1, figsize=(7.2, 2.5))
        for ax, beams in zip(axes, widths, strict=False):
            ax.set_xscale("log", base=2)
            ax.set_yscale("log")
            sizes: set[int] = set()
            for engine, label in ENGINE_NAMES.items():
                run = runs.get((engine, beams))
                if run is None:
                    continue
                speed = sorted(run["speed"], key=lambda s: s["batch_size"])
                x = [s["batch_size"] for s in speed]
                y = [s["requests_per_second"] for s in speed]
                sizes.update(x)
                ax.plot(
                    x,
                    y,
                    color=colors[engine],
                    linewidth=1.5,
                    marker="o",
                    markersize=3.5,
                    markeredgecolor=t["surface"],
                    markeredgewidth=0.8,
                    label=label,
                )
            if beams in t5:
                speed = sorted(t5[beams]["speed"], key=lambda s: s["batch_size"])
                x = [s["batch_size"] for s in speed]
                ax.plot(
                    x,
                    [s["requests_per_second"] for s in speed],
                    color=t["text_2"],
                    linewidth=1.0,
                    linestyle="--",
                    marker="o",
                    markersize=2.5,
                    label="T5, generate",
                )
                sizes.update(x)
            # Powers of 8 rather than the measured sizes, whose labels collide at the top end.
            ticks = [8**i for i in range(5) if 8**i <= 2 * max(sizes)]
            ax.xaxis.set_major_locator(FixedLocator(ticks))
            ax.xaxis.set_minor_locator(NullLocator())
            ax.set_xticklabels([f"{v:,}" for v in ticks], fontsize=6.5)
            ax.yaxis.set_major_locator(FixedLocator([10, 30, 100, 300, 1000, 3000, 10000]))
            ax.yaxis.set_minor_locator(NullLocator())
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
            ax.tick_params(axis="y", labelsize=6.5)
            ax.set_xlabel("Batch size (requests)")
            ax.set_title(f"{beams} beams", fontsize=8, color=t["text"])
            ax.grid(True, which="major", linewidth=0.5)
        axes[0].set_ylabel("Requests per second")
        # Batch-1 latency: one group per beam width, one bar per engine.
        ax = axes[-1]
        bar = 0.8 / len(ENGINE_NAMES)
        for j, engine in enumerate(ENGINE_NAMES):
            for i, beams in enumerate(widths):
                run = runs.get((engine, beams))
                one = [s for s in run["speed"] if s["batch_size"] == 1] if run else []
                if not one:
                    continue
                pos = i + (j - (len(ENGINE_NAMES) - 1) / 2) * bar
                ax.bar(pos, one[0]["p50_ms"], width=bar * 0.9, color=colors[engine])
                ax.annotate(
                    f"{one[0]['p50_ms']:.0f}",
                    (pos, one[0]["p50_ms"]),
                    xytext=(0, 2),
                    textcoords="offset points",
                    ha="center",
                    fontsize=6,
                    color=t["text_2"],
                )
        ax.set_xticks(range(len(widths)))
        ax.set_xticklabels([f"{b} beams" for b in widths], fontsize=6.5)
        ax.set_ylabel("Batch-1 P50 latency (ms)")
        ax.set_title("One request at a time", fontsize=8, color=t["text"])
        ax.grid(True, axis="y", linewidth=0.5)
        ax.set_axisbelow(True)
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(
            handles,
            labels,
            loc="upper center",
            ncol=len(labels),
            fontsize=7,
            frameon=False,
            labelcolor=t["text"],
            bbox_to_anchor=(0.5, 1.07),
        )
        gpu = report["environment"].get("gpu", "GPU")
        fig.text(
            0.0,
            -0.04,
            f"{gpu}, float16, Amazon Beauty. Batch sizes: 1, 8, 32 and the largest that fits.",
            color=t["text_2"],
            fontsize=6,
        )
        fig.tight_layout()
        if out is None:
            DESIGN_FIGURES.mkdir(parents=True, exist_ok=True)
            out = DESIGN_FIGURES / f"engine_speed_{theme}.png"
        fig.savefig(out, bbox_inches="tight", dpi=200)
        plt.close(fig)
    print(f"wrote {out}")
    return True


def main() -> int:
    _style()
    validation_curves()
    pretraining_curves()
    finetune_curves()
    code_sunburst()
    if recall_throughput():
        for theme in ("light", "dark"):
            recall_throughput(theme, BENCH.with_name(f"recall_throughput_{theme}.png"))
    if engine_speed(out=FIGURES / "engine_speed.pdf"):
        for theme in ("light", "dark"):
            engine_speed(theme)
    return 0


if __name__ == "__main__":
    sys.exit(main())
