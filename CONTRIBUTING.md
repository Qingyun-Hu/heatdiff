# Contributing

Thanks for helping! This is how we work, so several people can change the
code at once without breaking each other's results.

## Workflow

1. **Open an issue** describing the bug or feature, so work isn't duplicated.
2. **Branch from `main`**, named by type: `feature/…`, `fix/…`, `perf/…`, `docs/…`.
   `main` is protected: nobody pushes to it directly.
3. **Make small, focused commits.** Each commit does one thing and its
   message says *why*, not just *what*:

   ```
   Factorise the tridiagonal matrix once instead of every step

   Profiling showed 80% of a run inside solve_banded's input checks.
   The matrix is constant in time, so LU-factorise it once with
   LAPACK gttrf and back-substitute each step with gttrs.
   ```

4. **Run the checks locally** before pushing:

   ```bash
   make lint test
   ```

5. **Open a pull request** and fill in the template. CI runs the tests on
   every supported Python version.
6. **Get one approving review.** Reviewers check correctness, tests, and
   readability, and that results changed only on purpose.
7. **Merge** once CI is green and the review is approved.

## Rules of thumb

- **Every change comes with a test.** A bug fix adds a test that failed
  before the fix.
- **Don't silently change results.** If the regression test fails because
  the numbers *should* change, regenerate the reference with
  `make reference` in the same PR and explain why.
- **New physics needs verification**: an exact solution, a convergence test,
  or a published benchmark, and a section in `docs/theory.md`.
- **Public functions get docstrings** (NumPy style) with units where relevant.
- **Profile before optimising** (`make profile`), and show before/after
  numbers from `make benchmark` in the PR.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
make install
```
