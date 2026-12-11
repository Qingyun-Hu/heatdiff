"""Run a configured simulation and record where the result came from."""

from __future__ import annotations

import json
import platform
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import scipy

import heatdiff
from heatdiff.config import RunConfig
from heatdiff.solver import solve


def provenance() -> dict[str, Any]:
    """Versions of everything that can change a result.

    Stored next to every output so that anyone can see exactly which code and
    libraries produced it, and check out that commit to rerun it.
    """
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            cwd=Path(__file__).parent,
        ).stdout.strip()
        dirty = bool(
            subprocess.run(
                ["git", "status", "--porcelain"],
                capture_output=True,
                text=True,
                check=True,
                cwd=Path(__file__).parent,
            ).stdout.strip()
        )
    except (OSError, subprocess.CalledProcessError):
        commit, dirty = "unknown", True
    return {
        "heatdiff": heatdiff.__version__,
        "git_commit": commit,
        "git_dirty": dirty,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
    }


def run(config: RunConfig) -> dict[str, Any]:
    """Solve the configured problem and return the results as plain data."""
    problem = config.problem()
    u = solve(problem, config.initial_profile(), config.t_end, config.dt, config.theta)
    x = problem.grid.x
    return {
        "name": config.name,
        "config_digest": config.digest(),
        "x": x.tolist(),
        "u": u.tolist(),
        "heat_content": float(np.trapezoid(u, x)),
    }


def write_json(data: dict[str, Any], path: str | Path) -> Path:
    """Write results plus provenance as JSON; return the path written."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"provenance": provenance(), "results": data}
    path.write_text(json.dumps(payload, indent=2) + "\n")
    return path
