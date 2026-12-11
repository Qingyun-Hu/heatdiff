"""Uniform 1D spatial grid.

The grid is the only place that knows about node spacing, so the solver and
the analytical solutions never compute ``dx`` themselves.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Grid1D:
    """Uniform grid of ``n`` nodes on the closed interval ``[0, length]``.

    Both end points are nodes, so boundary values live at ``x[0]`` and
    ``x[-1]`` and the ``n - 2`` interior nodes are the unknowns.

    Parameters
    ----------
    length:
        Domain length L (> 0).
    n:
        Number of nodes, including both boundaries (>= 3).
    """

    length: float
    n: int

    def __post_init__(self) -> None:
        if self.length <= 0:
            raise ValueError(f"length must be positive, got {self.length}")
        if self.n < 3:
            raise ValueError(f"need at least 3 nodes (one interior), got {self.n}")

    @property
    def dx(self) -> float:
        """Node spacing ``L / (n - 1)``."""
        return self.length / (self.n - 1)

    @property
    def x(self) -> np.ndarray:
        """Node coordinates, shape ``(n,)``."""
        return np.linspace(0.0, self.length, self.n)
