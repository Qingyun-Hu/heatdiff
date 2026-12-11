"""heatdiff: a small, well-tested 1D heat-diffusion solver.

Public API::

    from heatdiff import Grid1D, DiffusionProblem, solve
"""

from heatdiff.grid import Grid1D
from heatdiff.solver import CRANK_NICOLSON, EXPLICIT, IMPLICIT, DiffusionProblem, solve

__version__ = "0.1.0"

__all__ = [
    "CRANK_NICOLSON",
    "EXPLICIT",
    "IMPLICIT",
    "DiffusionProblem",
    "Grid1D",
    "solve",
    "__version__",
]
