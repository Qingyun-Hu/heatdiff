"""Unit tests for the grid."""

import numpy as np
import pytest

from heatdiff.grid import Grid1D


def test_spacing_and_end_points():
    g = Grid1D(length=2.0, n=5)
    assert g.dx == pytest.approx(0.5)
    np.testing.assert_allclose(g.x, [0.0, 0.5, 1.0, 1.5, 2.0])


@pytest.mark.parametrize("length, n", [(0.0, 10), (-1.0, 10), (1.0, 2)])
def test_rejects_invalid_input(length, n):
    with pytest.raises(ValueError):
        Grid1D(length=length, n=n)
