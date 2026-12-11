"""Command-line entry point: ``heatdiff run`` and ``heatdiff sweep``."""

from __future__ import annotations

import argparse
import os
import sys

from heatdiff.config import load_config
from heatdiff.run import run, write_json
from heatdiff.sweep import sweep_diffusivity


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="heatdiff", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_run = sub.add_parser("run", help="run one simulation from a config file")
    p_run.add_argument("config", help="path to a TOML config")
    p_run.add_argument("-o", "--out", default="results/run.json", help="output JSON")

    p_sweep = sub.add_parser("sweep", help="scan the diffusivities listed in the config")
    p_sweep.add_argument("config", help="path to a TOML config")
    p_sweep.add_argument("-o", "--out", default="results/sweep.json", help="output JSON")
    p_sweep.add_argument("-j", "--workers", type=int, default=os.cpu_count() or 1, help="processes")

    args = parser.parse_args(argv)
    config = load_config(args.config)

    if args.command == "run":
        data = run(config)
    else:
        values = list(config.sweep_diffusivities)
        if not values:
            parser.error("config has no [sweep] diffusivities")
        data = {
            "name": config.name,
            "config_digest": config.digest(),
            "diffusivity": values,
            "heat_content": sweep_diffusivity(config, values, args.workers),
        }

    path = write_json(data, args.out)
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
