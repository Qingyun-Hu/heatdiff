"""Regression test: the baseline run must not change by accident.

Verification tests say the answer is *right*; this test says it is the
*same as before*. If a change alters the result on purpose (say, a better
scheme), regenerate the reference with ``make reference`` and explain why in
the commit message, so a reviewer sees the change in the diff.
"""

import json
from pathlib import Path

import numpy as np
import pytest

from heatdiff.config import load_config
from heatdiff.run import run

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "tests" / "data" / "baseline_reference.json"


@pytest.fixture(scope="module")
def reference():
    return json.loads(REFERENCE.read_text())


@pytest.fixture(scope="module")
def result():
    return run(load_config(ROOT / "configs" / "baseline.toml"))


def test_config_unchanged(result, reference):
    assert result["config_digest"] == reference["config_digest"], (
        "configs/baseline.toml changed; regenerate the reference on purpose"
    )


def test_profile_matches_reference(result, reference):
    # Tolerance allows for floating-point differences between platforms and
    # library versions, but catches any real change in the numerics.
    np.testing.assert_allclose(result["u"], reference["u"], rtol=1e-10, atol=1e-12)


def test_heat_content_matches_reference(result, reference):
    assert result["heat_content"] == pytest.approx(reference["heat_content"], rel=1e-10)
