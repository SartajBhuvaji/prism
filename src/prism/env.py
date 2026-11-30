"""The environment a result was produced in, recorded in every results file."""

from __future__ import annotations

import platform
import subprocess
from pathlib import Path
from typing import Any

import numpy as np


def environment(root: Path) -> dict[str, Any]:
    """Python, library and GPU versions, and the git commit of ``root``."""
    env: dict[str, Any] = {"python": platform.python_version(), "numpy": np.__version__}
    try:
        import torch
        import transformers

        env["torch"] = torch.__version__
        env["transformers"] = transformers.__version__
        if torch.cuda.is_available():
            env["gpu"] = torch.cuda.get_device_name(0)
            env["cuda"] = torch.version.cuda
    except ImportError:
        pass
    git = ["git", "-C", str(root)]
    env["git_commit"] = subprocess.run(
        [*git, "rev-parse", "HEAD"], capture_output=True, text=True, check=False
    ).stdout.strip()
    # Tracked files only: result files of other runs in progress are untracked and do not change
    # the code that ran.
    env["git_dirty"] = bool(
        subprocess.run(
            [*git, "status", "--porcelain", "--untracked-files=no"],
            capture_output=True,
            text=True,
            check=False,
        ).stdout.strip()
    )
    return env
