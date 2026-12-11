# heatdiff

[![CI](https://github.com/Qingyun-Hu/heatdiff/actions/workflows/ci.yml/badge.svg)](https://github.com/Qingyun-Hu/heatdiff/actions/workflows/ci.yml)

A small 1D heat-diffusion solver, written as a **demonstration of research
software engineering practice**. The physics is deliberately simple, a toy
model of heat transport across a plasma slab, so the engineering is easy
to see:

$$\frac{\partial u}{\partial t} = D\,\frac{\partial^2 u}{\partial x^2}, \qquad u(0,t)=u_\text{left},\; u(L,t)=u_\text{right}$$

solved with the θ-method (explicit Euler, Crank-Nicolson or implicit
Euler). The equations, discretisation, stability limit and assumptions are
in [`docs/theory.md`](docs/theory.md).

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
make install      # editable install with dev tools
make test         # 42 tests, < 1 s
make reproduce    # rerun the baseline and the diffusivity sweep
```

Or from Python:

```python
import numpy as np
from heatdiff import Grid1D, DiffusionProblem, solve

grid = Grid1D(length=1.0, n=101)
problem = DiffusionProblem(grid, diffusivity=0.1, u_left=1.0, u_right=0.0)
u = solve(problem, u0=np.sin(np.pi * grid.x), t_end=0.5, dt=1e-3)
```

## Good practices: where to find each one

### 1. Version control: branches, meaningful commits, review

- `git log --graph` shows feature work on branches (`feature/parallel-sweep`,
  `perf/factorise-once`) merged into `main`, not committed straight to it.
- Each commit does one thing, and its message explains *why*. For example,
  the optimisation commit gives the profiling evidence, before/after timings,
  and a note on a side effect (lower parallel efficiency) with its cause.
- [`CONTRIBUTING.md`](CONTRIBUTING.md) sets out the issue → branch → PR →
  review → merge workflow, and the
  [PR template](.github/pull_request_template.md) gives reviewers a checklist.

### 2. Tests: unit, regression, verification

| Kind | File | What it proves |
| --- | --- | --- |
| Unit | [`test_solver.py`](tests/test_solver.py), [`test_grid.py`](tests/test_grid.py) | Each building block works alone; bad input is rejected; unstable steps are refused. |
| Verification | [`test_verification.py`](tests/test_verification.py) | Matches exact solutions; **measured order of accuracy** is 2.00 for Crank-Nicolson and ~1 for implicit Euler, as theory predicts; physical properties (steady state, maximum principle, symmetry) hold. |
| Regression | [`test_regression.py`](tests/test_regression.py) | The baseline result hasn't changed by accident. |
| Reproducibility | [`test_reproducibility.py`](tests/test_reproducibility.py) | Same config gives bit-identical output; the seed controls the noise. |
| Parallel | [`test_sweep.py`](tests/test_sweep.py) | Parallel and serial sweeps agree exactly. |

The tests catch real bugs. Swapping a single variable in the solver's
boundary handling (`u_right` → `u_left`) fails 5 tests in 3 files.
Coverage: 95% (`make coverage`).

### 3. Modular, readable code

Each module has one job, and none is over ~160 lines:

```
src/heatdiff/
  grid.py      the spatial grid (the only place that knows dx)
  solver.py    θ-method time stepping and stability checks
  analytic.py  exact solutions, for verification
  config.py    reading a run's parameters from TOML
  run.py       running a config and recording provenance
  sweep.py     parallel parameter scans
  cli.py       the `heatdiff` command
```

Problems are immutable dataclasses that check their own input, and the
solver is a plain function of its inputs with no global state.

### 4. Documentation

- NumPy-style docstrings on every public function, with units and the
  errors they raise.
- [`docs/theory.md`](docs/theory.md) gives the equations, discretisation,
  von Neumann stability analysis, a table of model assumptions, and a known
  Crank-Nicolson caveat. Each claim points to the test that checks it.
- Comments explain *why* (for example, why boundary terms move to the
  right-hand side), not what the next line does.

### 5. Build and automation

- [`pyproject.toml`](pyproject.toml): a standard, pip-installable package
  with a `heatdiff` console command and pinned tool configuration.
- [`Makefile`](Makefile): one command for each task. `make help` lists them:
  `install`, `lint`, `test`, `coverage`, `reproduce`, `benchmark`, `profile`,
  `reference`.
- [GitHub Actions](.github/workflows/ci.yml) on every push and PR: lint
  (ruff), tests with coverage on Python 3.11, 3.12 and 3.13, then rerun the
  reproduction commands with the pinned library versions and upload the
  results.

### 6. Performance: profiling, optimisation, parallel scaling

The history shows the right order: **measure, find the hot spot, fix it,
prove nothing changed.**

1. `make profile` showed most of a run inside `solve_banded`'s input
   checks, not the solve itself.
2. The matrix is constant in time, so it is now LU-factorised once (LAPACK
   `gttrf`) and each step only back-substitutes (`gttrs`).
3. The result is bit-for-bit identical to the regression reference.

| Benchmark (4 CPUs) | Before | After |
| --- | --- | --- |
| Baseline run (101 nodes, 500 steps) | 28 ms | 3 ms |
| Crank-Nicolson, 100,000 nodes, 200 steps | 517 ms | 338 ms |
| 16-run sweep, 1 worker | 0.53 s | 0.27 s |

`make benchmark` also shows that vectorised NumPy beats a Python loop
70–140x, that cost grows linearly with grid size, and the sweep's **strong
scaling** across 1, 2 and 4 processes.

### 7. Reproducibility

- Every parameter, including the random seed, is in a config file
  ([`configs/baseline.toml`](configs/baseline.toml)). Nothing is hard-coded
  and there is no global random state.
- Every output JSON records its **provenance**: git commit, whether the
  working tree had uncommitted changes, and the Python, NumPy and SciPy
  versions.
- [`requirements-lock.txt`](requirements-lock.txt) pins the exact library
  versions, and CI reruns `make reproduce` with them.
- Outputs are not committed (`results/` is git-ignored): they are
  regenerated from code plus config.

### 8. Collaboration

- Protected `main`: all changes arrive by reviewed pull request.
- [`CONTRIBUTING.md`](CONTRIBUTING.md): branch naming, commit style, "every
  change comes with a test", "don't change results silently".
- Issue and PR templates ask for exactly what a reviewer or maintainer
  needs, such as the provenance block in a bug report.
- Shared tooling (ruff, pytest and the Makefile) means everyone runs the
  same checks locally as CI does.

## Licence

MIT. See [`LICENSE`](LICENSE).
