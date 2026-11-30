"""The environment a result was produced in, recorded in every results file."""

from __future__ import annotations

import os
import platform
import subprocess
from pathlib import Path
from typing import Any

import numpy as np


def environment(root: Path) -> dict[str, Any]:
    """Python, library and GPU versions, the CPU, and the git commit of ``root``."""
    env: dict[str, Any] = {"python": platform.python_version(), "numpy": np.__version__}
    # Small-batch latency is mostly host-side work, so the CPU matters as much as the GPU.
    env["cpu"] = _cpu_model()
    env["cpu_count"] = os.cpu_count()
    try:
        import torch
        import transformers

        env["torch"] = torch.__version__
        env["transformers"] = transformers.__version__
        if torch.cuda.is_available():
            env["gpu"] = torch.cuda.get_device_name(0)
            env["cuda"] = torch.version.cuda
            env["gpu_driver"] = _gpu_driver()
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


def _cpu_model() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def _gpu_driver() -> str | None:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            check=False,
        ).stdout
    except OSError:
        return None
    return out.splitlines()[0].strip() if out.strip() else None
