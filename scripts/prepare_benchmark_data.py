from __future__ import annotations

import argparse
import json
from pathlib import Path

from agenttripwire.data.loaders import load_benchmark_dataset, write_jsonl


def main() -> int:
    parser = argparse.ArgumentParser(description="Convert a benchmark JSON/JSONL payload into the unified AgentTripWire format")
    parser.add_argument("--input", required=True)
    parser.add_argument("--benchmark", required=True, choices=["webarena", "mind2web", "swebench"])
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    trajectories = load_benchmark_dataset(args.input, benchmark=args.benchmark)
    write_jsonl(trajectories, args.output)
    print(json.dumps({"benchmark": args.benchmark, "output": args.output, "samples": len(trajectories)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
