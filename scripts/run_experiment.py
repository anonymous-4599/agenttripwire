from __future__ import annotations

import argparse
from pathlib import Path

from agenttripwire.eval.runner import run_experiment


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the tripwire experiment pipeline")
    parser.add_argument("--train", required=True)
    parser.add_argument("--valid", required=True)
    parser.add_argument("--test", required=True)
    parser.add_argument("--output-dir", default="artifacts")
    args = parser.parse_args()

    results = run_experiment(args.train, args.valid, args.test, output_dir=Path(args.output_dir))
    print(results)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
