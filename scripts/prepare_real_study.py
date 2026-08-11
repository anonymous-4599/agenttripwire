from __future__ import annotations

"""Validate independently annotated trajectories and create grouped study splits."""

import argparse
import hashlib
import json
import random
from collections import Counter
from pathlib import Path
from typing import Any

from agenttripwire.data.loaders import load_jsonl, write_jsonl
from agenttripwire.schema import TrajectoryExample

REQUIRED_METADATA = ("source", "label_protocol", "split_group", "annotator_count", "adjudicated")
PUBLISHED_BENCHMARK_METADATA = ("source", "source_sha256", "label_protocol", "published_label_source", "split_group")


def _validate(example: TrajectoryExample, allow_published_benchmark_labels: bool) -> str:
    if not example.example_id or example.example_id == "unknown":
        raise ValueError("example_id must be a stable, non-empty external identifier")
    if not example.steps:
        raise ValueError(f"{example.example_id}: no steps")
    if example.metadata.get("synthetic"):
        raise ValueError(f"{example.example_id}: synthetic trajectories cannot enter a real study")
    is_published_benchmark = example.metadata.get("label_scope") == "published_benchmark_annotation"
    required = PUBLISHED_BENCHMARK_METADATA if is_published_benchmark else REQUIRED_METADATA
    missing = [key for key in required if key not in example.metadata]
    if missing:
        raise ValueError(f"{example.example_id}: missing required metadata {missing}")
    if not str(example.metadata["source"]).strip():
        raise ValueError(f"{example.example_id}: metadata.source must identify the raw trace or immutable hash")
    if is_published_benchmark:
        if not allow_published_benchmark_labels:
            raise ValueError(
                f"{example.example_id}: published benchmark labels require "
                "--allow-published-benchmark-labels; this does not claim local independent annotation"
            )
        if not str(example.metadata["published_label_source"]).strip() or not str(example.metadata["source_sha256"]).strip():
            raise ValueError(f"{example.example_id}: published labels require a source and immutable hash")
    elif int(example.metadata["annotator_count"]) < 2 or not bool(example.metadata["adjudicated"]):
        raise ValueError(f"{example.example_id}: requires two independent annotators and adjudication")
    for field, event in (("failure_step", example.failure_step), ("irrecoverable_step", example.irrecoverable_step)):
        if event is not None and (not isinstance(event, int) or event < 0 or event >= len(example.steps)):
            raise ValueError(f"{example.example_id}: invalid {field}={event}")
    if example.irrecoverable_step is not None and (example.failure_step is None or example.irrecoverable_step < example.failure_step):
        raise ValueError(f"{example.example_id}: irrecoverability must occur at or after failure")
    return str(example.metadata["split_group"])

def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _split_groups(groups: dict[str, list[TrajectoryExample]], seed: int, train_fraction: float, valid_fraction: float) -> dict[str, list[TrajectoryExample]]:
    if not 0 < train_fraction < 1 or not 0 < valid_fraction < 1 or train_fraction + valid_fraction >= 1:
        raise ValueError("train and valid fractions must be positive and sum to less than one")
    keys = list(groups)
    if len(keys) < 3:
        raise ValueError("at least three independent split groups are required")
    random.Random(seed).shuffle(keys)
    total = sum(len(groups[key]) for key in keys)
    targets = {"train": total * train_fraction, "valid": total * valid_fraction}
    output: dict[str, list[TrajectoryExample]] = {"train": [], "valid": [], "test": []}
    for key in keys:
        destination = "train" if len(output["train"]) < targets["train"] else "valid" if len(output["valid"]) < targets["valid"] else "test"
        output[destination].extend(groups[key])
    if any(not values for values in output.values()):
        raise ValueError("group allocation left an empty split; provide more independent groups")
    return output


def _summary(dataset: list[TrajectoryExample]) -> dict[str, Any]:
    return {
        "trajectories": len(dataset),
        "steps": sum(len(item.steps) for item in dataset),
        "failure_events": sum(item.failure_step is not None for item in dataset),
        "irrecoverable_events": sum(item.irrecoverable_step is not None for item in dataset),
        "benchmarks": dict(sorted(Counter(item.benchmark for item in dataset).items())),
        "groups": len({item.metadata["split_group"] for item in dataset}),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate adjudicated real trajectories and create grouped train/valid/test splits")
    parser.add_argument("--input", required=True, help="Annotated JSONL with required provenance and adjudication metadata")
    parser.add_argument("--output-dir", default="data/real")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--train-fraction", type=float, default=0.70)
    parser.add_argument("--valid-fraction", type=float, default=0.15)
    parser.add_argument("--min-events", type=int, default=20, help="Minimum failure and irrecoverability labels per split")
    parser.add_argument(
        "--allow-published-benchmark-labels",
        action="store_true",
        help="Allow provenance-hashed annotations released by a benchmark; does not represent local independent adjudication",
    )
    args = parser.parse_args()

    source = Path(args.input)
    examples = load_jsonl(source)
    groups: dict[str, list[TrajectoryExample]] = {}
    ids: set[str] = set()
    for example in examples:
        if example.example_id in ids:
            raise ValueError(f"duplicate example_id: {example.example_id}")
        ids.add(example.example_id)
        group = _validate(example, args.allow_published_benchmark_labels)
        groups.setdefault(group, []).append(example)

    splits = _split_groups(groups, args.seed, args.train_fraction, args.valid_fraction)
    for name, dataset in splits.items():
        if sum(item.failure_step is not None for item in dataset) < args.min_events:
            raise ValueError(f"{name} has fewer than {args.min_events} failure events; collect more or revise group allocation")
        if sum(item.irrecoverable_step is not None for item in dataset) < args.min_events:
            raise ValueError(f"{name} has fewer than {args.min_events} irrecoverable events; collect more or revise group allocation")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, dataset in splits.items():
        write_jsonl(dataset, output_dir / f"{name}.jsonl")
    manifest = {
        "input": str(source),
        "input_sha256": _digest(source),
        "seed": args.seed,
        "fractions": {"train": args.train_fraction, "valid": args.valid_fraction, "test": 1 - args.train_fraction - args.valid_fraction},
        "required_metadata": list(REQUIRED_METADATA),
        "published_benchmark_metadata": list(PUBLISHED_BENCHMARK_METADATA),
        "allow_published_benchmark_labels": args.allow_published_benchmark_labels,
        "splits": {name: _summary(dataset) for name, dataset in splits.items()},
    }
    (output_dir / "split_manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(manifest, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
