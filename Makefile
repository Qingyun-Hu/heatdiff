# One command for each routine task, used the same way locally and in CI.
# Run `make help` to list them.

PYTHON ?= python3
CONFIG ?= configs/baseline.toml

.PHONY: help install lint format test coverage reference reproduce benchmark profile clean

help:  ## list targets
	@grep -E '^[a-z-]+:.*##' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  %-11s %s\n", $$1, $$2}'

install:  ## install the package (editable) with dev tools
	$(PYTHON) -m pip install -e ".[dev]"

lint:  ## check style and common bugs
	ruff check .
	ruff format --check .

format:  ## auto-format the code
	ruff check --fix .
	ruff format .

test:  ## run the whole test suite
	$(PYTHON) -m pytest

coverage:  ## run the tests and report untested lines
	$(PYTHON) -m pytest --cov --cov-report=term-missing

reference:  ## regenerate the regression reference (only on purpose!)
	$(PYTHON) scripts/make_reference.py

reproduce:  ## rerun the published results from the config
	$(PYTHON) -m heatdiff run $(CONFIG) -o results/baseline.json
	$(PYTHON) -m heatdiff sweep $(CONFIG) -o results/sweep.json

benchmark:  ## time the kernels and measure parallel scaling
	$(PYTHON) benchmarks/bench.py

profile:  ## show where a run spends its time
	$(PYTHON) benchmarks/profile_run.py $(CONFIG)

clean:  ## remove generated files
	rm -rf results .pytest_cache .coverage build *.egg-info src/*.egg-info
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
