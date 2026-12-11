"""Performance measurements: kernel speed, cost scaling and parallel scaling.

Run with ``make benchmark``. Numbers depend on the machine; what matters is
the *ratios*, which tell you where effort pays off. Profile first
(``make profile``), then optimise the part that actually dominates.
"""

from __future__ import annotations

import dataclasses
import os
import time
from pathlib import Path

import numpy as np

from heatdiff.config import load_config
from heatdiff.grid import Grid1D
from heatdiff.solver import DiffusionProblem, laplacian, solve
from heatdiff.sweep import sweep_diffusivity

ROOT = Path(__file__).resolve().parents[1]


def best_time(fn, repeat: int = 5) -> float:
    """Minimum wall time over several repeats (least affected by noise)."""
    times = []
    for _ in range(repeat):
        start = time.perf_counter()
        fn()
        times.append(time.perf_counter() - start)
    return min(times)


def laplacian_loop(u: np.ndarray) -> np.ndarray:
    """The naive version, kept only as a baseline for comparison."""
    out = np.empty(len(u) - 2)
    for i in range(1, len(u) - 1):
        out[i - 1] = u[i - 1] - 2.0 * u[i] + u[i + 1]
    return out


def bench_kernel() -> None:
    print("1. Laplacian kernel: Python loop vs NumPy slicing")
    for n in (1_000, 100_000):
        u = np.random.default_rng(0).standard_normal(n)
        assert np.allclose(laplacian_loop(u), laplacian(u))  # same answer first
        t_loop = best_time(lambda u=u: laplacian_loop(u))
        t_vec = best_time(lambda u=u: laplacian(u))
        print(
            f"   n={n:>7,}: loop {t_loop * 1e3:8.3f} ms   numpy {t_vec * 1e3:7.3f} ms"
            f"   speed-up x{t_loop / t_vec:,.0f}"
        )


def bench_grid_scaling() -> None:
    print("2. Cost of one Crank-Nicolson run vs grid size (200 steps)")
    print("   tridiagonal solve is O(n), so time should grow ~linearly")
    previous = None
    for n in (1_000, 10_000, 100_000):
        grid = Grid1D(1.0, n)
        problem = DiffusionProblem(grid, diffusivity=1.0)
        u0 = np.sin(np.pi * grid.x)
        t = best_time(lambda p=problem, u=u0: solve(p, u, t_end=2e-4, dt=1e-6), repeat=3)
        ratio = "" if previous is None else f"   x{t / previous:.1f} for 10x nodes"
        print(f"   n={n:>7,}: {t * 1e3:8.1f} ms{ratio}")
        previous = t


def bench_parallel() -> None:
    print("3. Parallel parameter sweep: strong scaling (fixed total work)")
    config = dataclasses.replace(load_config(ROOT / "configs" / "baseline.toml"), n=2001)
    values = list(np.logspace(-2, 0, 16))
    workers_list = [w for w in (1, 2, 4, 8) if w <= (os.cpu_count() or 1)]
    serial = None
    for workers in workers_list:
        t = best_time(lambda w=workers: sweep_diffusivity(config, values, w), repeat=2)
        serial = serial or t
        speedup = serial / t
        print(
            f"   {workers} worker(s): {t:6.2f} s   speed-up x{speedup:4.2f}"
            f"   efficiency {speedup / workers:4.0%}"
        )


if __name__ == "__main__":
    print(f"machine: {os.cpu_count()} CPUs\n")
    bench_kernel()
    print()
    bench_grid_scaling()
    print()
    bench_parallel()
