"""Run configuration, loaded from a TOML file.

Every number that affects a result lives in the config file, including the
random seed, so a run is fully specified by ``(code version, config file)``.
"""

from __future__ import annotations

import hashlib
import tomllib
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from heatdiff.grid import Grid1D
from heatdiff.solver import CRANK_NICOLSON, DiffusionProblem


@dataclass(frozen=True)
class RunConfig:
    """Parameters for one simulation. Field names mirror the TOML keys."""

    name: str
    length: float
    n: int
    diffusivity: float
    t_end: float
    dt: float
    theta: float = CRANK_NICOLSON
    u_left: float = 0.0
    u_right: float = 0.0
    amplitude: float = 1.0
    noise_amplitude: float = 0.0
    seed: int = 0
    sweep_diffusivities: tuple[float, ...] = field(default_factory=tuple)

    def problem(self, diffusivity: float | None = None) -> DiffusionProblem:
        """Build the solver's problem, optionally overriding D (for sweeps)."""
        return DiffusionProblem(
            grid=Grid1D(self.length, self.n),
            diffusivity=self.diffusivity if diffusivity is None else diffusivity,
            u_left=self.u_left,
            u_right=self.u_right,
        )

    def initial_profile(self) -> np.ndarray:
        """Initial condition: one sine mode plus seeded random noise.

        The noise uses its own ``numpy.random.Generator`` seeded from the
        config, never the global random state, so it is identical on every
        run and independent of anything else the program does.
        """
        x = Grid1D(self.length, self.n).x
        rng = np.random.default_rng(self.seed)
        noise = self.noise_amplitude * rng.standard_normal(self.n)
        return self.amplitude * np.sin(np.pi * x / self.length) + noise

    def digest(self) -> str:
        """Short SHA-256 of the parameters, to tie results to their config."""
        text = repr(sorted(asdict(self).items()))
        return hashlib.sha256(text.encode()).hexdigest()[:16]


def load_config(path: str | Path) -> RunConfig:
    """Read a TOML config file (see ``configs/baseline.toml``)."""
    with open(path, "rb") as f:
        raw = tomllib.load(f)
    return RunConfig(
        name=raw["name"],
        length=raw["grid"]["length"],
        n=raw["grid"]["n"],
        diffusivity=raw["physics"]["diffusivity"],
        u_left=raw["physics"].get("u_left", 0.0),
        u_right=raw["physics"].get("u_right", 0.0),
        amplitude=raw["initial"].get("amplitude", 1.0),
        noise_amplitude=raw["initial"].get("noise_amplitude", 0.0),
        seed=raw["initial"].get("seed", 0),
        t_end=raw["time"]["t_end"],
        dt=raw["time"]["dt"],
        theta=raw["time"].get("theta", CRANK_NICOLSON),
        sweep_diffusivities=tuple(raw.get("sweep", {}).get("diffusivities", ())),
    )
