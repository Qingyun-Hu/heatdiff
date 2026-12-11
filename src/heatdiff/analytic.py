"""Exact solutions of the 1D heat equation, used for verification.

All functions solve

    du/dt = D d^2u/dx^2,    0 < x < L,

and are derived in ``docs/theory.md``.
"""

from __future__ import annotations

import numpy as np


def sine_mode(x: np.ndarray, t: float, D: float, L: float, k: int = 1) -> np.ndarray:
    """Decaying Fourier mode with homogeneous Dirichlet boundaries.

    ``u(x, t) = sin(k pi x / L) * exp(-D (k pi / L)^2 t)``

    This is an exact solution for ``u(0) = u(L) = 0`` and initial condition
    ``sin(k pi x / L)``.
    """
    wavenumber = k * np.pi / L
    return np.sin(wavenumber * x) * np.exp(-D * wavenumber**2 * t)


def steady_state(x: np.ndarray, L: float, u_left: float, u_right: float) -> np.ndarray:
    """Steady solution for fixed boundary values: a straight line.

    Setting du/dt = 0 gives d^2u/dx^2 = 0, so u is linear in x.
    """
    return u_left + (u_right - u_left) * x / L
