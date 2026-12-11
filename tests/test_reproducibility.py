"""Reproducibility: the same config gives the same answer, bit for bit."""

import dataclasses
import json
from pathlib import Path

from heatdiff.cli import main
from heatdiff.config import load_config
from heatdiff.run import run

BASELINE = Path(__file__).resolve().parents[1] / "configs" / "baseline.toml"


def test_same_config_gives_identical_results():
    config = load_config(BASELINE)
    assert run(config) == run(config)


def test_seed_controls_the_noise():
    config = load_config(BASELINE)
    other = dataclasses.replace(config, seed=config.seed + 1)
    assert run(config)["u"] != run(other)["u"]
    assert config.digest() != other.digest()


def test_output_records_provenance(tmp_path):
    out = tmp_path / "run.json"
    assert main(["run", str(BASELINE), "-o", str(out)]) == 0
    payload = json.loads(out.read_text())
    for key in ("heatdiff", "git_commit", "python", "numpy", "scipy"):
        assert key in payload["provenance"]
    assert payload["results"]["name"] == "baseline"
