"""Command-line entry point: ``prism tokenize | finetune | serve | bench``.

The commands are placeholders until the phase that builds each one.
"""

from __future__ import annotations

import typer

app = typer.Typer(help="Generative ad retrieval with semantic IDs.", no_args_is_help=True)


def _not_ready(command: str, phase: int) -> None:
    typer.echo(f"`prism {command}` is not implemented yet (planned for phase {phase}).", err=True)
    raise typer.Exit(code=1)


@app.command()
def tokenize() -> None:
    """Map an item catalog to semantic IDs."""
    _not_ready("tokenize", 1)


@app.command()
def finetune() -> None:
    """Fine-tune the pretrained generator on interaction logs."""
    _not_ready("finetune", 6)


@app.command()
def serve() -> None:
    """Serve constrained beam search over HTTP."""
    _not_ready("serve", 6)


@app.command()
def bench() -> None:
    """Run the recall and latency benchmark."""
    _not_ready("bench", 2)
