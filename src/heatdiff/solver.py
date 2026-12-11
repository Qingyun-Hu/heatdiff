"""Theta-method finite-difference solver for the 1D heat equation.

Solves ``du/dt = D d^2u/dx^2`` on a :class:`~heatdiff.grid.Grid1D` with fixed
(Dirichlet) boundary values. See ``docs/theory.md`` for the discretisation,
its accuracy and its stability limit.

    theta = 0    explicit (forward) Euler, 1st order in time, conditionally stable
    theta = 1/2  Crank-Nicolson, 2nd order in time, unconditionally stable
    theta = 1    implicit (backward) Euler, 1st order in time, unconditionally stable
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg.lapack import dgttrf, dgttrs

from heatdiff.grid import Grid1D

EXPLICIT = 0.0
CRANK_NICOLSON = 0.5
IMPLICIT = 1.0


@dataclass(frozen=True)
class DiffusionProblem:
    """Everything that defines a run, apart from the initial condition.

    Parameters
    ----------
    grid:
        Spatial grid.
    diffusivity:
        Constant diffusion coefficient D (> 0), in m^2/s.
    u_left, u_right:
        Fixed boundary values at x = 0 and x = L.
    """

    grid: Grid1D
    diffusivity: float
    u_left: float = 0.0
    u_right: float = 0.0

    def __post_init__(self) -> None:
        if self.diffusivity <= 0:
            raise ValueError(f"diffusivity must be positive, got {self.diffusivity}")


def mesh_ratio(problem: DiffusionProblem, dt: float) -> float:
    """Dimensionless mesh ratio ``r = D dt / dx^2``."""
    return problem.diffusivity * dt / problem.grid.dx**2


def max_stable_ratio(theta: float) -> float:
    """Largest stable mesh ratio for the theta-method (inf if unconditional).

    From von Neumann analysis: for ``theta < 1/2`` the scheme is stable iff
    ``r <= 1 / (2 (1 - 2 theta))``. For ``theta >= 1/2`` it is always stable.
    """
    if theta >= 0.5:
        return np.inf
    return 1.0 / (2.0 * (1.0 - 2.0 * theta))


def laplacian(u: np.ndarray) -> np.ndarray:
    """Second difference ``u[i-1] - 2 u[i] + u[i+1]`` at the interior nodes.

    Vectorised with slicing: no Python loop (see ``benchmarks/`` for why).
    Returns an array of shape ``(len(u) - 2,)``.
    """
    return u[:-2] - 2.0 * u[1:-1] + u[2:]


def solve(
    problem: DiffusionProblem,
    u0: np.ndarray,
    t_end: float,
    dt: float,
    theta: float = CRANK_NICOLSON,
) -> np.ndarray:
    """Advance ``u0`` from t = 0 to ``t_end`` and return the final profile.

    Parameters
    ----------
    problem:
        Grid, diffusivity and boundary values.
    u0:
        Initial profile at every node, shape ``(grid.n,)``. Its first and last
        entries are overwritten by the boundary values.
    t_end:
        Final time (>= 0).
    dt:
        Requested time step. It is reduced slightly, if needed, so that an
        integer number of steps lands exactly on ``t_end``.
    theta:
        Implicitness, in ``[0, 1]``.

    Returns
    -------
    numpy.ndarray
        Profile at ``t_end``, shape ``(grid.n,)``.

    Raises
    ------
    ValueError
        On inconsistent input, or if the step would make the scheme unstable.
    """
    n = problem.grid.n
    u = np.array(u0, dtype=float, copy=True)
    if u.shape != (n,):
        raise ValueError(f"u0 must have shape ({n},), got {u.shape}")
    if not 0.0 <= theta <= 1.0:
        raise ValueError(f"theta must be in [0, 1], got {theta}")
    if t_end < 0 or dt <= 0:
        raise ValueError("need t_end >= 0 and dt > 0")

    n_steps = int(np.ceil(t_end / dt - 1e-12))
    if n_steps == 0:
        u[0], u[-1] = problem.u_left, problem.u_right
        return u
    dt = t_end / n_steps

    r = mesh_ratio(problem, dt)
    if r > max_stable_ratio(theta):
        raise ValueError(
            f"unstable: mesh ratio r = D dt/dx^2 = {r:.3g} exceeds "
            f"{max_stable_ratio(theta):.3g} for theta = {theta}; reduce dt"
        )

    u[0], u[-1] = problem.u_left, problem.u_right
    m = n - 2  # number of unknowns

    # The left-hand matrix (I - theta r A) is tridiagonal and the same at
    # every step, so LU-factorise it once (LAPACK gttrf) and only
    # back-substitute (gttrs, O(m)) inside the loop.
    if theta > 0.0:
        off_diagonal = np.full(m - 1, -theta * r)
        diagonal = np.full(m, 1.0 + 2.0 * theta * r)
        *lu, info = dgttrf(off_diagonal, diagonal, off_diagonal)
        if info != 0:  # cannot happen for this diagonally dominant matrix
            raise np.linalg.LinAlgError(f"tridiagonal factorisation failed (info={info})")

    for _ in range(n_steps):
        rhs = u[1:-1] + (1.0 - theta) * r * laplacian(u)
        if theta == 0.0:
            u[1:-1] = rhs
            continue
        # The implicit part theta * r * A u_new also couples to the (known)
        # boundary nodes; move those terms to the right-hand side.
        rhs[0] += theta * r * problem.u_left
        rhs[-1] += theta * r * problem.u_right
        u[1:-1], _ = dgttrs(*lu, rhs)
    return u
