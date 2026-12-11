"""Parameter scans run in parallel across processes.

Each run of a scan is independent ("embarrassingly parallel"), so we hand
them to a process pool. Results come back in input order, so the output is
identical whatever the number of workers (tested in ``tests/test_sweep.py``).
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from functools import partial

import numpy as np

from heatdiff.config import RunConfig
from heatdiff.solver import solve


def heat_content(config: RunConfig, diffusivity: float) -> float:
    """Total heat ``integral of u dx`` at ``t_end`` for one value of D."""
    problem = config.problem(diffusivity)
    u = solve(problem, config.initial_profile(), config.t_end, config.dt, config.theta)
    return float(np.trapezoid(u, problem.grid.x))


def sweep_diffusivity(
    config: RunConfig, diffusivities: list[float], workers: int = 1
) -> list[float]:
    """Heat content at ``t_end`` for each diffusivity, in the same order.

    Parameters
    ----------
    workers:
        Number of processes. ``1`` runs serially in this process, which is
        easier to debug and profile.
    """
    task = partial(heat_content, config)
    if workers == 1:
        return [task(d) for d in diffusivities]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(task, diffusivities))
