"""Command-line entry point: ``heatdiff run``."""

from __future__ import annotations

import argparse
import sys

from heatdiff.config import load_config
from heatdiff.run import run, write_json


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="heatdiff", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_run = sub.add_parser("run", help="run one simulation from a config file")
    p_run.add_argument("config", help="path to a TOML config")
    p_run.add_argument("-o", "--out", default="results/run.json", help="output JSON")

    args = parser.parse_args(argv)
    config = load_config(args.config)
    data = run(config)

    path = write_json(data, args.out)
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
