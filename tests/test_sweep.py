"""Parallel parameter sweep."""

import dataclasses
from pathlib import Path

import pytest

from heatdiff.config import load_config
from heatdiff.sweep import sweep_diffusivity

BASELINE = Path(__file__).resolve().parents[1] / "configs" / "baseline.toml"


@pytest.fixture(scope="module")
def config():
    # A coarser copy of the baseline keeps the test fast.
    return dataclasses.replace(load_config(BASELINE), n=41, dt=5e-3)


def test_parallel_equals_serial(config):
    values = list(config.sweep_diffusivities)
    serial = sweep_diffusivity(config, values, workers=1)
    parallel = sweep_diffusivity(config, values, workers=2)
    assert parallel == serial  # exact: same arithmetic, same order


def test_strong_diffusion_reaches_steady_state(config):
    # With u(0) = 1 and u(L) = 0, the steady profile is a line: heat = L/2.
    # Implicit Euler damps every mode at large D dt/dx^2; Crank-Nicolson
    # would leave the grid-scale noise ringing, which is a known CN property.
    implicit = dataclasses.replace(config, theta=1.0)
    (heat,) = sweep_diffusivity(implicit, [100.0])
    assert heat == pytest.approx(0.5 * config.length, rel=1e-6)
