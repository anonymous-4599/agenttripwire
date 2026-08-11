from __future__ import annotations

"""Create provenance-checked, target-specific, grouped study splits.

The script deliberately keeps declared split groups intact.  It supports real
sources whose published labels cover only one target, such as RootSE's human
critical-error onset or TerminalBench's terminal non-success outcome proxy.
"""

import argparse
import hashlib
import json
import random
from collections import Counter
from pathlib import Path
from typing import Any

from agenttripwire.data.loaders import load_jsonl, write_jsonl
from agenttripwire.models.tripwire import normalize_targets
from agenttripwire.schema import TrajectoryExample


PUBLISHED_REQUIRED = (
    "source",
    "source_sha256",
    "label_scope",
    "label_protocol",
    "published_label_source",
    "split_group",
)
LOCAL_REQUIRED = ("source", "label_protocol", "split_group", "annotator_count", "adjudicated")
SPLITS = ("train", "valid", "test")
FRACTIONS = {"train": 0.70, "valid": 0.15, "test": 0.15}


def _event(example: TrajectoryExample, target: str) -> int | None:
    if target == "failure":
        return example.failure_step
    if target == "irrecoverable":
        return example.irrecoverable_step
    if target == "terminal_outcome":
        return example.terminal_outcome_step
    raise ValueError(f"unsupported target {target!r}")


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _require_real_provenance(example: TrajectoryExample, allow_published: bool) -> None:
    if example.metadata.get("synthetic"):
        raise ValueError(f"{example.example_id}: synthetic trajectories cannot enter a real study")
    published = example.metadata.get("label_scope") == "published_benchmark_annotation"
    required = PUBLISHED_REQUIRED if published else LOCAL_REQUIRED
    missing = [key for key in required if not str(example.metadata.get(key, "")).strip()]
    if missing:
        raise ValueError(f"{example.example_id}: missing provenance metadata {missing}")
    if published and not allow_published:
        raise ValueError(
            f"{example.example_id}: published labels require --allow-published-benchmark-labels; "
            "this flag does not claim local independent adjudication"
        )
    if not published and (int(example.metadata["annotator_count"]) < 2 or not bool(example.metadata["adjudicated"])):
        raise ValueError(f"{example.example_id}: local labels require two annotators and adjudication")


def _validate(example: TrajectoryExample, targets: tuple[str, ...], allow_published: bool) -> str:
    if not example.example_id or example.example_id == "unknown":
        raise ValueError("example_id must be a stable, non-empty external identifier")
    if not example.steps:
        raise ValueError(f"{example.example_id}: no steps")
    _require_real_provenance(example, allow_published)
    group = str(example.metadata["split_group"]).strip()
    if not group:
        raise ValueError(f"{example.example_id}: metadata.split_group must be non-empty")
    for field, event in (
        ("failure_step", example.failure_step),
        ("irrecoverable_step", example.irrecoverable_step),
        ("terminal_outcome_step", example.terminal_outcome_step),
    ):
        if event is not None and (not isinstance(event, int) or event < 0 or event >= len(example.steps)):
            raise ValueError(f"{example.example_id}: invalid {field}={event}")
    if example.irrecoverable_step is not None and (
        example.failure_step is None or example.irrecoverable_step < example.failure_step
    ):
        raise ValueError(f"{example.example_id}: irrecoverability must occur at or after failure")
    # A target may have genuine controls, but every selected target must have at
    # least one labelled event in the corpus; the split-level check below makes
    # this explicit instead of treating an unavailable annotation as a negative.
    if not any(_event(example, target) is not None for target in targets):
        label_kinds = str(example.metadata.get("label_kind", ""))
        published_source = str(example.metadata.get("published_label_source", ""))
        if not label_kinds and not published_source:
            raise ValueError(f"{example.example_id}: selected targets have no label metadata")
    return group


def _profile(dataset: list[TrajectoryExample], targets: tuple[str, ...]) -> dict[str, float]:
    result: dict[str, float] = {
        "trajectories": float(len(dataset)),
        "steps": float(sum(len(item.steps) for item in dataset)),
        "groups": float(len({str(item.metadata["split_group"]) for item in dataset})),
    }
    for target in targets:
        events = sum(_event(item, target) is not None for item in dataset)
        result[f"{target}_events"] = float(events)
        result[f"{target}_controls"] = float(len(dataset) - events)
    return result


def _merge_profile(left: dict[str, float], right: dict[str, float]) -> dict[str, float]:
    return {key: left.get(key, 0.0) + right.get(key, 0.0) for key in set(left) | set(right)}


def _allocation_score(
    profiles: dict[str, dict[str, float]],
    totals: dict[str, float],
    targets: tuple[str, ...],
    minimum_events: int,
    minimum_controls: int,
) -> float:
    score = 0.0
    dimensions = ["trajectories", "groups"] + [f"{target}_{kind}" for target in targets for kind in ("events", "controls")]
    for split in SPLITS:
        profile = profiles[split]
        if profile["trajectories"] <= 0:
            score += 1_000_000.0
        for dimension in dimensions:
            total = totals[dimension]
            if total <= 0:
                continue
            desired = total * FRACTIONS[split]
            score += ((profile[dimension] - desired) / max(desired, 1.0)) ** 2
        for target in targets:
            score += 1_000.0 * max(0.0, minimum_events - profile[f"{target}_events"])
            if totals[f"{target}_controls"] > 0:
                score += 1_000.0 * max(0.0, minimum_controls - profile[f"{target}_controls"])
    return score


def _allocate_once(
    groups: dict[str, list[TrajectoryExample]],
    targets: tuple[str, ...],
    seed: int,
    minimum_events: int,
    minimum_controls: int,
) -> dict[str, list[str]]:
    names = list(groups)
    rng = random.Random(seed)
    rng.shuffle(names)
    group_profiles = {name: _profile(groups[name], targets) for name in names}
    totals = _profile([item for values in groups.values() for item in values], targets)
    allocation = {split: [] for split in SPLITS}
    profiles = {split: _profile([], targets) for split in SPLITS}
    # Seed all partitions with one distinct group, then greedily assign the
    # remaining groups under a trajectory/event/control balance objective.
    for split, name in zip(SPLITS, names[:3]):
        allocation[split].append(name)
        profiles[split] = _merge_profile(profiles[split], group_profiles[name])
    remaining = names[3:]
    rank = {name: index for index, name in enumerate(remaining)}
    remaining.sort(key=lambda name: (-group_profiles[name]["trajectories"], rank[name]))
    for name in remaining:
        choices: list[tuple[float, str]] = []
        for split in SPLITS:
            tentative = dict(profiles)
            tentative[split] = _merge_profile(profiles[split], group_profiles[name])
            choices.append((_allocation_score(tentative, totals, targets, minimum_events, minimum_controls), split))
        _, chosen = min(choices, key=lambda pair: (pair[0], SPLITS.index(pair[1])))
        allocation[chosen].append(name)
        profiles[chosen] = _merge_profile(profiles[chosen], group_profiles[name])
    return allocation


def _check_minimums(dataset: list[TrajectoryExample], targets: tuple[str, ...], minimum_events: int, minimum_controls: int, minimum_groups: int, split: str) -> None:
    profile = _profile(dataset, targets)
    if profile["trajectories"] <= 0:
        raise ValueError(f"{split}: allocation is empty")
    if profile["groups"] < minimum_groups:
        raise ValueError(f"{split}: fewer than {minimum_groups} declared split groups")
    for target in targets:
        if profile[f"{target}_events"] < minimum_events:
            raise ValueError(f"{split}: fewer than {minimum_events} {target} events")
        if profile[f"{target}_controls"] and profile[f"{target}_controls"] < minimum_controls:
            raise ValueError(f"{split}: fewer than {minimum_controls} {target} controls")


def prepare(
    examples: list[TrajectoryExample],
    *,
    targets: tuple[str, ...],
    seed: int,
    minimum_events: int,
    minimum_controls: int,
    minimum_groups: int,
    attempts: int,
    allow_published: bool,
) -> tuple[dict[str, list[TrajectoryExample]], dict[str, Any]]:
    if minimum_events < 1 or minimum_controls < 0 or minimum_groups < 1 or attempts < 1:
        raise ValueError("minimum-events and minimum-groups must be >=1, minimum-controls >=0, and attempts >=1")
    groups: dict[str, list[TrajectoryExample]] = {}
    ids: set[str] = set()
    for example in examples:
        if example.example_id in ids:
            raise ValueError(f"duplicate example_id: {example.example_id}")
        ids.add(example.example_id)
        group = _validate(example, targets, allow_published)
        groups.setdefault(group, []).append(example)
    if len(groups) < 3:
        raise ValueError("at least three independent split groups are required")
    totals = _profile(examples, targets)
    for target in targets:
        if totals[f"{target}_events"] < 3 * minimum_events:
            raise ValueError(f"not enough {target} events for three splits at minimum-events={minimum_events}")
        if totals[f"{target}_controls"] and totals[f"{target}_controls"] < 3 * minimum_controls:
            raise ValueError(f"not enough {target} controls for three splits at minimum-controls={minimum_controls}")

    best: tuple[float, dict[str, list[str]], int] | None = None
    for attempt in range(attempts):
        allocation = _allocate_once(groups, targets, seed + attempt, minimum_events, minimum_controls)
        datasets = {split: [item for group in allocation[split] for item in groups[group]] for split in SPLITS}
        score = _allocation_score(
            {split: _profile(datasets[split], targets) for split in SPLITS}, totals, targets, minimum_events, minimum_controls
        )
        candidate = (score, allocation, attempt)
        if best is None or candidate[0] < best[0]:
            best = candidate
    assert best is not None
    _, allocation, selected_attempt = best
    datasets = {split: [item for group in allocation[split] for item in groups[group]] for split in SPLITS}
    for split in SPLITS:
        _check_minimums(datasets[split], targets, minimum_events, minimum_controls, minimum_groups, split)
    return datasets, {
        "groups": {split: sorted(allocation[split]) for split in SPLITS},
        "selected_attempt": selected_attempt,
        "balance_score": best[0],
        "totals": _profile(examples, targets),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Create strict grouped real-data study splits for explicit forecast targets")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--targets", required=True, help="Comma-separated explicit targets, e.g. failure or terminal_outcome")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--minimum-events", type=int, default=10)
    parser.add_argument("--minimum-controls", type=int, default=0)
    parser.add_argument("--minimum-groups", type=int, default=3)
    parser.add_argument("--attempts", type=int, default=256)
    parser.add_argument("--allow-published-benchmark-labels", action="store_true")
    args = parser.parse_args()
    targets = normalize_targets(tuple(part.strip() for part in args.targets.split(",") if part.strip()))
    source = Path(args.input)
    examples = load_jsonl(source)
    datasets, allocation = prepare(
        examples,
        targets=targets,
        seed=args.seed,
        minimum_events=args.minimum_events,
        minimum_controls=args.minimum_controls,
        minimum_groups=args.minimum_groups,
        attempts=args.attempts,
        allow_published=args.allow_published_benchmark_labels,
    )
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for split, dataset in datasets.items():
        write_jsonl(dataset, output_dir / f"{split}.jsonl")
    manifest = {
        "input": str(source),
        "input_sha256": _digest(source),
        "targets": list(targets),
        "seed": args.seed,
        "minimum_events": args.minimum_events,
        "minimum_controls": args.minimum_controls,
        "minimum_groups": args.minimum_groups,
        "attempts": args.attempts,
        "allow_published_benchmark_labels": args.allow_published_benchmark_labels,
        "fractions": FRACTIONS,
        "allocation": allocation,
        "splits": {split: _profile(dataset, targets) | {"groups": len({item.metadata["split_group"] for item in dataset})} for split, dataset in datasets.items()},
    }
    (output_dir / "split_manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
