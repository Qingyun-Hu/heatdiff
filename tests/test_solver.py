"""Unit tests: each solver building block in isolation, plus input checks."""

import numpy as np
import pytest

from heatdiff.grid import Grid1D
from heatdiff.solver import (
    CRANK_NICOLSON,
    EXPLICIT,
    IMPLICIT,
    DiffusionProblem,
    laplacian,
    max_stable_ratio,
    mesh_ratio,
    solve,
)


@pytest.fixture
def problem():
    return DiffusionProblem(Grid1D(1.0, 21), diffusivity=0.5, u_left=1.0, u_right=2.0)


def test_laplacian_of_quadratic_is_exact():
    # The second difference of x^2 is exactly 2 dx^2 at every interior node.
    x = np.linspace(0, 1, 11)
    dx = x[1] - x[0]
    np.testing.assert_allclose(laplacian(x**2), 2 * dx**2)


def test_laplacian_of_line_is_zero():
    np.testing.assert_allclose(laplacian(3.0 * np.arange(10) + 1.0), 0.0, atol=1e-12)


def test_mesh_ratio(problem):
    assert mesh_ratio(problem, dt=0.001) == pytest.approx(0.5 * 0.001 / 0.05**2)


@pytest.mark.parametrize("theta, expected", [(0.0, 0.5), (0.25, 1.0), (0.5, np.inf), (1.0, np.inf)])
def test_max_stable_ratio(theta, expected):
    assert max_stable_ratio(theta) == expected


def test_zero_time_only_applies_boundaries(problem):
    u0 = np.zeros(problem.grid.n)
    u = solve(problem, u0, t_end=0.0, dt=0.1)
    assert u[0] == 1.0 and u[-1] == 2.0
    np.testing.assert_array_equal(u[1:-1], 0.0)


def test_does_not_modify_input(problem):
    u0 = np.zeros(problem.grid.n)
    solve(problem, u0, t_end=0.01, dt=0.001)
    np.testing.assert_array_equal(u0, 0.0)


def test_explicit_step_too_large_is_rejected(problem):
    # r = 0.5 * 0.01 / 0.0025 = 2 > 1/2
    with pytest.raises(ValueError, match="unstable"):
        solve(problem, np.zeros(problem.grid.n), t_end=0.1, dt=0.01, theta=EXPLICIT)


def test_implicit_accepts_large_steps(problem):
    u = solve(problem, np.zeros(problem.grid.n), t_end=0.1, dt=0.01, theta=IMPLICIT)
    assert np.all(np.isfinite(u))


@pytest.mark.parametrize(
    "kwargs",
    [
        {"u0": np.zeros(5)},  # wrong shape
        {"theta": 1.5},
        {"dt": 0.0},
        {"t_end": -1.0},
    ],
)
def test_rejects_invalid_arguments(problem, kwargs):
    args = {"u0": np.zeros(problem.grid.n), "t_end": 0.1, "dt": 0.001} | kwargs
    with pytest.raises(ValueError):
        solve(problem, **args)


def test_rejects_nonpositive_diffusivity():
    with pytest.raises(ValueError):
        DiffusionProblem(Grid1D(1.0, 11), diffusivity=0.0)


@pytest.mark.parametrize("theta", [EXPLICIT, CRANK_NICOLSON, IMPLICIT])
def test_symmetric_problem_stays_symmetric(theta):
    # Symmetry is a cheap physical sanity check that catches index errors.
    grid = Grid1D(1.0, 41)
    problem = DiffusionProblem(grid, diffusivity=0.1, u_left=0.3, u_right=0.3)
    u0 = np.exp(-((grid.x - 0.5) ** 2) / 0.01)
    u = solve(problem, u0, t_end=0.2, dt=1e-3, theta=theta)
    np.testing.assert_allclose(u, u[::-1], atol=1e-12)
