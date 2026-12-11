"""Command-line interface: the commands documented in the README work."""

import json
from pathlib import Path

import pytest

from heatdiff.cli import main

BASELINE = Path(__file__).resolve().parents[1] / "configs" / "baseline.toml"


def test_sweep_writes_one_result_per_diffusivity(tmp_path):
    out = tmp_path / "sweep.json"
    assert main(["sweep", str(BASELINE), "-o", str(out), "-j", "2"]) == 0
    results = json.loads(out.read_text())["results"]
    assert len(results["heat_content"]) == len(results["diffusivity"]) == 8


def test_sweep_without_values_is_a_usage_error(tmp_path):
    config = tmp_path / "no_sweep.toml"
    text = BASELINE.read_text()
    config.write_text(text[: text.index("[sweep]")])
    with pytest.raises(SystemExit) as excinfo:
        main(["sweep", str(config), "-o", str(tmp_path / "out.json")])
    assert excinfo.value.code == 2  # argparse's exit code for bad usage
