import importlib

import pytest
from typer.testing import CliRunner

from prism.cli import app

SUBPACKAGES = ["data", "tokenizer", "models", "train", "decode", "quant", "serve", "bench"]


def test_package_imports() -> None:
    import prism

    assert prism.__all__ == []


@pytest.mark.parametrize("name", SUBPACKAGES)
def test_subpackage_imports(name: str) -> None:
    assert importlib.import_module(f"prism.{name}").__doc__


def test_cli_lists_commands() -> None:
    result = CliRunner().invoke(app, ["--help"])
    assert result.exit_code == 0
    for command in ("tokenize", "finetune", "serve", "bench"):
        assert command in result.output


@pytest.mark.parametrize("command", ["tokenize", "finetune", "serve", "bench"])
def test_unbuilt_commands_exit_nonzero(command: str) -> None:
    result = CliRunner().invoke(app, [command])
    assert result.exit_code == 1
