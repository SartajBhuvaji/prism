"""Command-line entry point: ``prism tokenize | finetune | serve | bench``.

Commands not built yet exit with a message naming the phase that builds them.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Annotated, Any

import typer

# Only the recipe's defaults; the module imports torch only when a run starts.
from prism.train.finetune import FinetuneConfig as FinetuneDefaults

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
def finetune(
    logs: Annotated[
        Path,
        typer.Argument(
            help="CSV or Parquet of interactions with columns user_id, item_id and timestamp "
            "(numbers, or ISO 8601 text), and optionally event_type."
        ),
    ],
    semantic_ids: Annotated[
        Path, typer.Option(help="The catalog's semantic IDs, as written by prism tokenize.")
    ],
    model: Annotated[
        str, typer.Option(help="Pretrained checkpoint: a local folder or a Hugging Face repo ID.")
    ],
    out: Annotated[Path, typer.Option(help="Folder for the fine-tuned model.")] = Path(
        "prism-finetuned"
    ),
    event_type: Annotated[
        str | None, typer.Option(help="Keep only interactions with this event_type.")
    ] = None,
    revision: Annotated[
        str | None, typer.Option(help="Hub revision of the pretrained model.")
    ] = None,
    lr: Annotated[float, typer.Option(help="Peak learning rate.")] = FinetuneDefaults.lr,
    dropout: Annotated[float, typer.Option()] = FinetuneDefaults.dropout,
    batch_size: Annotated[int, typer.Option()] = FinetuneDefaults.batch_size,
    max_steps: Annotated[int, typer.Option()] = FinetuneDefaults.max_steps,
    eval_every: Annotated[
        int, typer.Option(help="Steps between validation checks.")
    ] = FinetuneDefaults.eval_every,
    patience: Annotated[
        int, typer.Option(help="Checks without improvement before stopping.")
    ] = FinetuneDefaults.patience,
    test_users: Annotated[
        int, typer.Option(help="Users in the final validation and test (0 for all).")
    ] = FinetuneDefaults.test_users,
    eval_batch_size: Annotated[
        int | None,
        typer.Option(
            help="Users decoded at once in evaluation (default 256 on a GPU, 16 on a CPU). "
            "Lower it, and --batch-size, if memory runs out."
        ),
    ] = FinetuneDefaults.eval_batch_size,
    accumulate: Annotated[
        int | None,
        typer.Option(
            help="Split each batch into this many micro-batches: the same training in less "
            "memory (default 1 on a GPU; on a CPU, micro-batches of at most 16 rows)."
        ),
    ] = FinetuneDefaults.accumulate,
    seed: Annotated[int, typer.Option()] = FinetuneDefaults.seed,
    compile: Annotated[
        bool, typer.Option(help="torch.compile the training step (faster on a GPU).")
    ] = FinetuneDefaults.compile,
) -> None:
    """Fine-tune the pretrained generator on interaction logs."""
    from prism.train.finetune import FinetuneConfig
    from prism.train.finetune import finetune as run

    config = FinetuneConfig(
        lr=lr,
        dropout=dropout,
        batch_size=batch_size,
        max_steps=max_steps,
        eval_every=eval_every,
        patience=patience,
        test_users=test_users,
        eval_batch_size=eval_batch_size,
        accumulate=accumulate,
        seed=seed,
        compile=compile,
    )
    try:
        run(logs, semantic_ids, model, out, config, event_type, revision, log=typer.echo)
    except ValueError as e:
        typer.echo(str(e), err=True)
        raise typer.Exit(code=1) from e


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
    jobs: Annotated[
        int,
        typer.Option(
            help="Run the quality passes (nothing timed) of this many models at once, each in its "
            "own process on the same GPU, then time every model alone, one after another."
        ),
    ] = 1,
    stage: Annotated[
        str,
        typer.Option(help="all, or quality: only the quality passes, with no timing."),
    ] = "all",
    model: Annotated[
        list[str] | None, typer.Option(help="Run only this model (repeatable).")
    ] = None,
) -> None:
    """Run the recall and latency benchmark: quality and speed per model, engine and beam width."""
    import json

    import yaml

    from prism.bench.run import run
    from prism.env import environment

    cfg = yaml.safe_load(config.read_text())
    if stage not in ("all", "quality"):
        raise typer.BadParameter("all or quality", param_hint="--stage")
    if jobs < 1 or (jobs > 1 and stage != "all"):
        raise typer.BadParameter("a positive count, with --stage all", param_hint="--jobs")
    unknown = set(model or []) - set(cfg["models"])
    if unknown:
        raise typer.BadParameter(f"not in the config: {sorted(unknown)}", param_hint="--model")
    root = Path.cwd()
    path = out or root / cfg.get("out", f"results/bench/{cfg['name']}.json")
    commit = environment(root).get("git_commit")
    done = None
    if resume and path.exists():
        previous = json.loads(path.read_text())
        if previous["config"] != cfg:
            raise typer.BadParameter(
                f"{path} was written with a different config", param_hint="--resume"
            )
        # One results file records one commit, so it may not hold models measured by two.
        if previous["environment"].get("git_commit") != commit:
            raise typer.BadParameter(
                f"{path} was written at another commit; rerun from scratch", param_hint="--resume"
            )
        done = previous["models"]

    def save(report: dict[str, Any]) -> None:
        # A file saved mid-run says so, so a partial result is never read as the whole benchmark.
        report["complete"] = all(name in report["models"] for name in cfg["models"])
        if stage != "all":
            report["stage"] = stage
        if jobs > 1:
            report["quality_jobs"] = jobs
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report, indent=2) + "\n")

    todo = [m for m in (model or cfg["models"]) if m not in (done or {})]
    if jobs > 1 and todo:
        measured = _parallel_quality(config, cfg, root, commit, todo, jobs)
        report = run(
            cfg,
            root,
            log=typer.echo,
            done=done,
            save=save,
            stage="speed",
            measured=measured,
            models=model,
        )
    else:
        report = run(cfg, root, log=typer.echo, done=done, save=save, stage=stage, models=model)
    save(report)
    typer.echo(f"wrote {path}")


def _parallel_quality(
    config: Path, cfg: dict[str, Any], root: Path, commit: str | None, todo: list[str], jobs: int
) -> dict[str, Any]:
    """Run each model's quality stage in its own process, ``jobs`` at a time, on the same GPU.

    Nothing in this stage is timed, so the processes may share the GPU; each writes its own file
    under runs/bench/<name>-quality/, kept so a rerun at the same commit skips finished models. A
    model whose process fails (most likely out of GPU memory) is run again alone afterwards.
    """
    import json
    import os
    import subprocess
    import sys
    from concurrent.futures import ThreadPoolExecutor

    parts = root / "runs/bench" / f"{cfg['name']}-quality"
    parts.mkdir(parents=True, exist_ok=True)

    def part(name: str) -> Path:
        return parts / (name.replace("/", "__") + ".json")

    def finished(name: str) -> dict[str, Any] | None:
        if not part(name).exists():
            return None
        report = json.loads(part(name).read_text())
        same = report["config"] == cfg and report["environment"].get("git_commit") == commit
        return report["models"].get(name) if same else None

    env = dict(os.environ)
    # Python and the CPU side of each process: share the cores rather than oversubscribe them.
    env.setdefault("OMP_NUM_THREADS", str(max(1, (os.cpu_count() or 1) // jobs)))
    env["PYTHONUNBUFFERED"] = "1"  # each model's log shows its progress as it happens

    def work(name: str) -> int:
        if finished(name) is not None:
            typer.echo(f"{name}: quality already measured at this commit, kept")
            return 0
        command = [
            sys.executable, "-c", "from prism.cli import app; app()", "bench",
            "--config", str(config), "--stage", "quality", "--model", name,
            "--out", str(part(name)),
        ]  # fmt: skip
        typer.echo(f"{name}: quality started")
        with part(name).with_suffix(".log").open("w") as log:
            code = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, env=env).returncode
        typer.echo(f"{name}: quality {'done' if code == 0 else f'failed ({code})'}")
        return code

    with ThreadPoolExecutor(jobs) as pool:
        codes = dict(zip(todo, pool.map(work, todo), strict=True))
    for name in [m for m, c in codes.items() if c != 0]:
        typer.echo(f"{name}: running its quality stage again, alone")
        if work(name) != 0:
            typer.echo(f"{name}: quality failed again; see {part(name).with_suffix('.log')}")
            raise typer.Exit(code=1)
    measured = {}
    for name in todo:
        entry = finished(name)
        if entry is None:
            raise typer.BadParameter(f"{part(name)} has no quality results for {name}")
        measured[name] = entry
    return measured
