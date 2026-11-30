"""Command-line entry point: ``prism tokenize | finetune | serve | bench``.

Commands not built yet exit with a message naming the phase that builds them.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Annotated, Any

import typer

app = typer.Typer(help="Generative ad retrieval with semantic IDs.", no_args_is_help=True)


def _not_ready(command: str, phase: int) -> None:
    typer.echo(f"`prism {command}` is not implemented yet (planned for phase {phase}).", err=True)
    raise typer.Exit(code=1)


CATALOG_FIELDS = ("title", "brand", "category", "description")


@app.command()
def tokenize(
    catalog: Annotated[
        Path, typer.Argument(help="CSV with an id column and any of: " + ", ".join(CATALOG_FIELDS))
    ],
    tokenizer: Annotated[
        str, typer.Option(help="Directory of a saved tokenizer, or a Hugging Face repo ID.")
    ],
    out: Annotated[Path, typer.Option(help="Output CSV of id and semantic_id.")] = Path(
        "semantic_ids.csv"
    ),
    revision: Annotated[
        str | None, typer.Option(help="Hub revision (branch, tag or commit) to load.")
    ] = None,
) -> None:
    """Map an item catalog to semantic IDs."""
    from prism.tokenizer.tokenizer import SemanticIDTokenizer

    with catalog.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows or "id" not in rows[0]:
        typer.echo(f"{catalog} needs a header row with an id column", err=True)
        raise typer.Exit(code=1)
    if not any(field in rows[0] for field in CATALOG_FIELDS):
        typer.echo(f"{catalog} needs at least one of: {', '.join(CATALOG_FIELDS)}", err=True)
        raise typer.Exit(code=1)

    items = [{**row, "categories": row.get("category") or ""} for row in rows]
    ids = SemanticIDTokenizer.from_pretrained(tokenizer, revision=revision).tokenize(items)
    with out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "semantic_id"])
        for row, sid in zip(rows, ids.tolist(), strict=True):
            writer.writerow([row["id"], "-".join(map(str, sid))])
    typer.echo(f"wrote {len(rows)} semantic IDs to {out}")


@app.command()
def finetune() -> None:
    """Fine-tune the pretrained generator on interaction logs."""
    _not_ready("finetune", 6)


@app.command()
def serve() -> None:
    """Serve constrained beam search over HTTP."""
    _not_ready("serve", 6)


@app.command()
def bench(
    config: Annotated[
        Path, typer.Option(help="Benchmark config, e.g. configs/bench/baseline.yaml.")
    ],
    out: Annotated[
        Path | None,
        typer.Option(help="Results file. Default: the config's out, or results/bench/<name>.json."),
    ] = None,
    resume: Annotated[
        bool,
        typer.Option(help="Keep the models already in the results file and run only the rest."),
    ] = False,
) -> None:
    """Run the recall and latency benchmark: quality and speed per model, engine and beam width."""
    import json

    import yaml

    from prism.bench.run import run
    from prism.env import environment

    cfg = yaml.safe_load(config.read_text())
    root = Path.cwd()
    path = out or root / cfg.get("out", f"results/bench/{cfg['name']}.json")
    done = None
    if resume and path.exists():
        previous = json.loads(path.read_text())
        if previous["config"] != cfg:
            raise typer.BadParameter(
                f"{path} was written with a different config", param_hint="--resume"
            )
        # One results file records one commit, so it may not hold models measured by two.
        if previous["environment"].get("git_commit") != environment(root).get("git_commit"):
            raise typer.BadParameter(
                f"{path} was written at another commit; rerun from scratch", param_hint="--resume"
            )
        done = previous["models"]

    def save(report: dict[str, Any]) -> None:
        # A file saved mid-run says so, so a partial result is never read as the whole benchmark.
        report["complete"] = all(name in report["models"] for name in cfg["models"])
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report, indent=2) + "\n")

    report = run(cfg, root, log=typer.echo, done=done, save=save)
    save(report)
    typer.echo(f"wrote {path}")
