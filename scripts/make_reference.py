"""Regenerate the regression reference ``tests/data/baseline_reference.json``.

Run this only when a change to the results is intended (``make reference``),
and say why in the commit message.
"""

import json
from pathlib import Path

from heatdiff.config import load_config
from heatdiff.run import provenance, run

ROOT = Path(__file__).resolve().parents[1]

if __name__ == "__main__":
    result = run(load_config(ROOT / "configs" / "baseline.toml"))
    result["generated_by"] = provenance()
    out = ROOT / "tests" / "data" / "baseline_reference.json"
    out.write_text(json.dumps(result, indent=1) + "\n")
    print(f"wrote {out}")
