"""Profile one configured run and list the functions that take the most time.

Usage: ``python benchmarks/profile_run.py [CONFIG]`` (or ``make profile``).

Only the run itself is profiled. Profiling ``python -m heatdiff`` instead
shows that importing SciPy costs more than the whole baseline solve: worth
knowing, but not something to optimise in our own code.
"""

import cProfile
import pstats
import sys
from pathlib import Path

from heatdiff.config import load_config
from heatdiff.run import run

ROOT = Path(__file__).resolve().parents[1]

if __name__ == "__main__":
    config_path = sys.argv[1] if len(sys.argv) > 1 else ROOT / "configs" / "baseline.toml"
    config = load_config(config_path)
    profiler = cProfile.Profile()
    profiler.runcall(run, config)
    pstats.Stats(profiler).strip_dirs().sort_stats("tottime").print_stats(8)
