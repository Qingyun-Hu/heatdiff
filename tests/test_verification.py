"""Verification: does the code solve the equations it claims to solve?

We compare against exact solutions (``heatdiff.analytic``) and check that the
error shrinks at the rate the theory predicts. A wrong order of convergence
is the most sensitive sign of a discretisation bug: the code can look fine
on a plot and still be wrong.
"""

import numpy as np
import pytest

from heatdiff import analytic
from heatdiff.grid import Grid1D
from heatdiff.solver import CRANK_NICOLSON, EXPLICIT, IMPLICIT, DiffusionProblem, solve

D, L, T = 0.1, 1.0, 0.5


def max_error(n: int, dt: float, theta: float, k: int = 1) -> float:
    """Max-norm error against the decaying sine mode."""
    grid = Grid1D(L, n)
    problem = DiffusionProblem(grid, diffusivity=D)
    u0 = analytic.sine_mode(grid.x, 0.0, D, L, k)
    u = solve(problem, u0, T, dt, theta)
    return float(np.max(np.abs(u - analytic.sine_mode(grid.x, T, D, L, k))))


def observed_order(errors: list[float]) -> np.ndarray:
    """Order p from errors at successive halvings of the step: e ~ h^p."""
    e = np.asarray(errors)
    return np.log2(e[:-1] / e[1:])


@pytest.mark.parametrize("theta", [EXPLICIT, CRANK_NICOLSON, IMPLICIT])
@pytest.mark.parametrize("k", [1, 3])
def test_matches_sine_mode(theta, k):
    assert max_error(n=101, dt=2e-4, theta=theta, k=k) < 1e-3


def test_crank_nicolson_is_second_order():
    # Halve dx and dt together: CN error is O(dx^2 + dt^2), so it drops 4x.
    ns = [11, 21, 41, 81]
    errors = [max_error(n, dt=0.04 / 2**i, theta=CRANK_NICOLSON) for i, n in enumerate(ns)]
    np.testing.assert_allclose(observed_order(errors), 2.0, atol=0.1)


def test_implicit_euler_is_first_order_in_time():
    # Fine grid so the spatial error is negligible; vary only dt.
    dts = [0.02, 0.01, 0.005, 0.0025]
    errors = [max_error(n=201, dt=dt, theta=IMPLICIT) for dt in dts]
    np.testing.assert_allclose(observed_order(errors), 1.0, atol=0.1)


@pytest.mark.parametrize("theta", [CRANK_NICOLSON, IMPLICIT])
def test_relaxes_to_linear_steady_state(theta):
    grid = Grid1D(L, 51)
    problem = DiffusionProblem(grid, diffusivity=1.0, u_left=2.0, u_right=-1.0)
    u = solve(problem, np.zeros(grid.n), t_end=5.0, dt=0.01, theta=theta)
    expected = analytic.steady_state(grid.x, L, 2.0, -1.0)
    np.testing.assert_allclose(u, expected, atol=1e-8)


def test_maximum_principle():
    # Physics: diffusion creates no new extrema. Implicit Euler keeps this
    # property for any step size, so the solution must stay within [0, 1].
    grid = Grid1D(L, 101)
    problem = DiffusionProblem(grid, diffusivity=1.0, u_left=0.0, u_right=0.0)
    u0 = (np.abs(grid.x - 0.5) < 0.1).astype(float)  # discontinuous top hat
    u = solve(problem, u0, t_end=0.01, dt=0.005, theta=IMPLICIT)
    assert u.min() >= 0.0 and u.max() <= 1.0
