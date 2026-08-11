from __future__ import annotations

"""Export TerminalBench traces for a *terminal-outcome proxy* study.

TerminalBench trajectory rows provide a final binary reward, but do not provide
human-annotated failure-onset or irrecoverability-onset positions.  This
script therefore deliberately writes a separate, raw intermediate JSONL
format rather than manufacturing ``failure_step`` labels for AgentTripWire's
onset-prediction task.

Each output record has a ``terminal_outcome`` object.  Its
``terminal_outcome_step`` means only that the final outcome was observed after
the final retained agent action; it is *not* an onset label.  The output must
not be passed to ``agenttripwire study`` as an early-warning benchmark without
an explicitly defined terminal-outcome evaluation protocol.

The source dataset is public at
https://huggingface.co/datasets/yoonholee/terminalbench-trajectories .  The
default revision is intentionally pinned.  ``pyarrow`` is an optional import
because it is needed only to read the source Parquet shards; it is not a core
project dependency.
"""

import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Iterator


DATASET_ID = "yoonholee/terminalbench-trajectories"
DATASET_URL = f"https://huggingface.co/datasets/{DATASET_ID}"
DEFAULT_REVISION = "04e8940f5b6736a7ce8d22224fe2f2af74163ed2"
DATASET_LICENSE = "Apache-2.0"
SCHEMA_VERSION = "agenttripwire-terminal-outcome-proxy-v1"

# These markers are intentionally shallow: they record a raw observation
# signal, not a diagnosis or an onset label.  In particular, the script never
# maps an observation marker to "irrecoverable".
_TOOL_ERROR_MARKER = re.compile(
    r"(?:\[error\]|\[failed\]|\btool reported failure\b|\btraceback\b|"
    r"\bexception\b|\bcommand not found\b|\bexit code\s+[1-9][0-9]*\b|"
    r"(?:^|\n)error\s*:)",
    re.IGNORECASE,
)

_REQUIRED_COLUMNS = (
    "task_name",
    "agent",
    "model",
    "reward",
    "trial_id",
    "steps",
)



class _Candidate:
    """Small source-row reference used for deterministic balanced selection."""

    __slots__ = ("shard_name", "row_index", "task_name", "outcome_value", "selection_key")

    def __init__(self, *, shard_name: str, row_index: int, task_name: str, outcome_value: int, selection_key: str) -> None:
        self.shard_name = shard_name
        self.row_index = row_index
        self.task_name = task_name
        self.outcome_value = outcome_value
        self.selection_key = selection_key

def _canonical_json(value: Any) -> str:
    """Serialize source data deterministically for hashes and tool arguments."""
    return json.dumps(value, ensure_ascii=True, sort_keys=True, separators=(",", ":"), default=str)


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _normalise_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    return _canonical_json(value)


def _parse_steps(value: Any, *, source_name: str) -> list[dict[str, Any]]:
    if value is None or value == "":
        return []
    try:
        parsed = json.loads(value) if isinstance(value, str) else value
    except json.JSONDecodeError as exc:
        raise ValueError(f"{source_name}: invalid JSON in steps") from exc
    # Parquet stores missing JSON as the literal text "null" in some rows.
    # Those are empty logs rather than malformed trajectories.
    if parsed is None:
        return []
    if not isinstance(parsed, list):
        raise ValueError(f"{source_name}: steps must decode to a list")
    if not all(isinstance(item, dict) for item in parsed):
        raise ValueError(f"{source_name}: every decoded step must be an object")
    return parsed


def _tool_fields(value: Any) -> tuple[str, str]:
    """Return a stable tool-name summary and source tool calls as JSON text."""
    tools = value if isinstance(value, list) else []
    names = [str(tool.get("fn", "unknown")) for tool in tools if isinstance(tool, dict)]
    # Preserve all command/function information in tool_args.  A compact joined
    # name makes repeated-tool features well-defined without losing the raw
    # source call list.
    tool_name = "|".join(names) if names else "none"
    return tool_name, _canonical_json(tools)


def _agent_steps(raw_steps: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Retain only source agent records, in their original order.

    User and system messages are intentionally not copied into the monitoring
    sequence.  The agent record's raw observation is retained only in its
    associated ``tool_output`` field; no dataset-level reward or run-cost field
    is included in a step or in a derived signal.
    """
    output: list[dict[str, Any]] = []
    for source_step in raw_steps:
        if str(source_step.get("src", "")).lower() != "agent":
            continue
        tool_name, tool_args = _tool_fields(source_step.get("tools"))
        tool_output = _normalise_text(source_step.get("obs"))
        observed_tool_error = bool(_TOOL_ERROR_MARKER.search(tool_output))
        output.append(
            {
                "step_id": len(output),
                "observation": "",
                "action": _normalise_text(source_step.get("msg")),
                "tool_name": tool_name,
                "tool_args": tool_args,
                "tool_output": tool_output,
                # No confidence, progress, plan, or side-effect scores are
                # inferred from terminal reward.  Defaults make their absence
                # explicit rather than inventing semantic annotations.
                "plan_text": "",
                "confidence": 0.5,
                "valid_action": True,
                "progress_delta": 0.0,
                "side_effect_risk": 0.0,
                "error_type": "observed_tool_error" if observed_tool_error else "none",
            }
        )
    return output


def _terminal_outcome(reward: Any, *, final_step: int) -> dict[str, Any]:
    """Create a terminal label while explicitly refusing onset semantics."""
    if isinstance(reward, bool):
        reward_value = int(reward)
    elif isinstance(reward, int):
        reward_value = reward
    elif isinstance(reward, float) and reward.is_integer():
        reward_value = int(reward)
    else:
        raise ValueError(f"TerminalBench reward must be binary integer-like, got {reward!r}")
    if reward_value not in {0, 1}:
        raise ValueError(f"TerminalBench reward must be 0 or 1, got {reward_value!r}")
    return {
        "label_kind": "terminal_outcome_proxy",
        "value": reward_value,
        "label": "success" if reward_value == 1 else "non_success",
        "source_field": "reward",
        "source_interpretation": "reward == 1 denotes success; reward == 0 denotes non-success",
        # The parent schema's terminal-outcome target uses an event index only
        # for non-success trajectories.  It denotes the terminal observation
        # boundary, never an inferred failure onset.  Successful traces remain
        # event-free controls for that proxy target.
        "terminal_outcome_step": final_step if reward_value == 0 else None,
        "final_agent_step": final_step,
        "timing": "outcome observed after the final retained agent action only",
        "failure_onset": None,
        "irrecoverability_onset": None,
    }


def _example_id(*, revision: str, shard_sha256: str, row_index: int, trial_id: str) -> str:
    # Non-empty TerminalBench trial ids are unique in the pinned release.  For
    # blank ids, shard hash + row position remains stable for this exact source
    # revision.  Both forms are hashed to avoid path- or punctuation-dependent
    # identifiers and to keep the exported ID compact.
    if trial_id.strip():
        material = f"{DATASET_ID}|{revision}|trial|{trial_id.strip()}"
    else:
        material = f"{DATASET_ID}|{revision}|row|{shard_sha256}|{row_index}"
    return "terminalbench-" + _sha256_bytes(material.encode("utf-8"))[:24]


def _record_from_row(
    row: dict[str, Any],
    *,
    revision: str,
    shard_name: str,
    shard_sha256: str,
    row_index: int,
) -> dict[str, Any] | None:
    """Convert one Parquet row, or return None when no agent action exists."""
    source_name = f"{shard_name}:{row_index}"
    raw_steps = _parse_steps(row.get("steps"), source_name=source_name)
    steps = _agent_steps(raw_steps)
    if not steps:
        return None

    trial_id = _normalise_text(row.get("trial_id"))
    task_name = _normalise_text(row.get("task_name"))
    outcome = _terminal_outcome(row.get("reward"), final_step=len(steps) - 1)
    # This is source provenance, not a feature.  It lets a future audit verify
    # that an exported row came from the asserted raw Parquet content.
    source_row_sha256 = _sha256_bytes(_canonical_json(row).encode("utf-8"))
    return {
        "schema_version": SCHEMA_VERSION,
        "example_id": _example_id(
            revision=revision,
            shard_sha256=shard_sha256,
            row_index=row_index,
            trial_id=trial_id,
        ),
        "benchmark": "terminalbench",
        "task_family": "terminal_environment",
        "steps": steps,
        # `solved` is a terminal label, not a step feature.  The numerical
        # reward itself is deliberately omitted from the canonical record.
        "solved": bool(outcome["value"] == 1),
        # Deliberately incompatible with early-warning onset claims.
        "failure_step": None,
        "irrecoverable_step": None,
        "terminal_outcome_step": outcome["terminal_outcome_step"],
        "terminal_outcome": outcome,
        "metadata": {
            "source": f"{DATASET_URL}/resolve/{revision}/{shard_name}",
            "source_dataset": DATASET_ID,
            "source_revision": revision,
            "source_license": DATASET_LICENSE,
            "source_shard": shard_name,
            "source_shard_sha256": shard_sha256,
            "source_sha256": source_row_sha256,
            "source_row_index": row_index,
            "source_row_sha256": source_row_sha256,
            "source_trial_id": trial_id or None,
            "source_task_name": task_name,
            "source_agent": _normalise_text(row.get("agent")),
            "source_model": _normalise_text(row.get("model")),
            "split_group": "terminalbench-task-" + _sha256_bytes(task_name.encode("utf-8"))[:16],
            "label_scope": "published_benchmark_annotation",
            "label_protocol": "TerminalBench reward-derived terminal non-success proxy",
            "published_label_source": "TerminalBench trajectory reward",
            "contains_only_agent_messages": True,
            "reward_is_feature": False,
            "excluded_source_fields": [
                "reward_from_steps",
                "duration_seconds",
                "input_tokens",
                "output_tokens",
                "cache_tokens",
                "cost_cents",
                "started_at",
                "ended_at",
            ],
            "onset_labels_available": False,
            "usage_restriction": (
                "terminal-outcome proxy only; do not use as an onset-labeled "
                "early-warning benchmark without new annotations"
            ),
        },
    }


def _load_pyarrow(extra_path: str | None) -> Any:
    if extra_path:
        candidate = str(Path(extra_path).resolve())
        if candidate not in sys.path:
            sys.path.insert(0, candidate)
    try:
        import pyarrow.parquet as parquet  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "Reading TerminalBench Parquet requires optional dependency pyarrow. "
            "Install it in the active environment (for example: python -m pip install pyarrow) "
            "or pass --pyarrow-path to an explicit local installation."
        ) from exc
    return parquet


def _selected_shards(source_dir: Path, requested: list[str] | None) -> list[Path]:
    if requested:
        paths = [source_dir / name for name in requested]
    else:
        paths = sorted(source_dir.glob("*.parquet"))
    if not paths:
        raise FileNotFoundError(f"no Parquet shards found in {source_dir}")
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError("requested TerminalBench shard(s) not found: " + ", ".join(missing))
    return paths


def _iter_parquet_rows(parquet: Any, paths: Iterable[Path], *, batch_size: int) -> Iterator[tuple[Path, str, int, dict[str, Any]]]:
    for path in paths:
        shard_sha256 = _sha256_file(path)
        source = parquet.ParquetFile(path)
        missing = sorted(set(_REQUIRED_COLUMNS) - set(source.schema_arrow.names))
        if missing:
            raise ValueError(f"{path}: missing expected TerminalBench column(s): {', '.join(missing)}")
        row_index = 0
        for batch in source.iter_batches(batch_size=batch_size, columns=list(_REQUIRED_COLUMNS)):
            for row in batch.to_pylist():
                yield path, shard_sha256, row_index, row
                row_index += 1


def _write_manifest(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=True, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _selection_key(*, revision: str, shard_sha256: str, row_index: int) -> str:
    material = f"{DATASET_ID}|{revision}|{shard_sha256}|{row_index}"
    return _sha256_bytes(material.encode("utf-8"))


def _candidate_from_row(
    row: dict[str, Any],
    *,
    revision: str,
    shard_name: str,
    shard_sha256: str,
    row_index: int,
) -> tuple[_Candidate | None, str | None]:
    """Return an eligible terminal-proxy row reference and any skip reason."""
    raw_steps = _parse_steps(row.get("steps"), source_name=f"{shard_name}:{row_index}")
    if not raw_steps:
        return None, "empty_logs"
    if not _agent_steps(raw_steps):
        return None, "no_agent_messages"
    task_name = _normalise_text(row.get("task_name"))
    if not task_name:
        raise ValueError(f"{shard_name}:{row_index}: task_name is required")
    outcome = _terminal_outcome(row.get("reward"), final_step=0)
    return (
        _Candidate(
            shard_name=shard_name,
            row_index=row_index,
            task_name=task_name,
            outcome_value=int(outcome["value"]),
            selection_key=_selection_key(revision=revision, shard_sha256=shard_sha256, row_index=row_index),
        ),
        None,
    )


def _select_candidates(
    candidates: list[_Candidate],
    *,
    max_per_task: int | None,
    max_per_task_outcome: int | None,
) -> list[_Candidate]:
    """Select a reproducible, task-group-balanced subset via stable hashes."""
    for name, value in (("max_per_task", max_per_task), ("max_per_task_outcome", max_per_task_outcome)):
        if value is not None and value < 1:
            raise ValueError(f"{name} must be positive when supplied")
    if max_per_task is not None and max_per_task_outcome is not None and max_per_task < 2 * max_per_task_outcome:
        raise ValueError("max_per_task must be at least 2 * max_per_task_outcome when both are supplied")
    by_task: dict[str, list[_Candidate]] = {}
    for candidate in candidates:
        by_task.setdefault(candidate.task_name, []).append(candidate)
    selected: list[_Candidate] = []
    for task_name in sorted(by_task):
        group = by_task[task_name]
        if max_per_task_outcome is not None:
            for outcome_value in (0, 1):
                matching = [item for item in group if item.outcome_value == outcome_value]
                selected.extend(sorted(matching, key=lambda item: (item.selection_key, item.shard_name, item.row_index))[:max_per_task_outcome])
        elif max_per_task is not None:
            selected.extend(sorted(group, key=lambda item: (item.selection_key, item.shard_name, item.row_index))[:max_per_task])
        else:
            selected.extend(group)
    return sorted(selected, key=lambda item: (item.shard_name, item.row_index))

def export_terminalbench(
    *,
    source_dir: Path,
    output_path: Path,
    manifest_path: Path,
    revision: str = DEFAULT_REVISION,
    shards: list[str] | None = None,
    limit: int | None = None,
    max_per_task: int | None = None,
    max_per_task_outcome: int | None = None,
    batch_size: int = 512,
    pyarrow_path: str | None = None,
) -> dict[str, Any]:
    """Export a deterministic terminal-outcome proxy subset and audit manifest."""
    if limit is not None and limit < 1:
        raise ValueError("limit must be positive when supplied")
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    parquet = _load_pyarrow(pyarrow_path)
    source_shards = _selected_shards(source_dir, shards)
    selected_hashes = {path.name: _sha256_file(path) for path in source_shards}

    scan_counts: Counter[str] = Counter()
    candidates: list[_Candidate] = []
    for path, shard_sha256, row_index, row in _iter_parquet_rows(parquet, source_shards, batch_size=batch_size):
        scan_counts["source_rows"] += 1
        candidate, skip_reason = _candidate_from_row(
            row,
            revision=revision,
            shard_name=path.name,
            shard_sha256=shard_sha256,
            row_index=row_index,
        )
        if candidate is None:
            scan_counts[f"skipped_{skip_reason}"] += 1
        else:
            candidates.append(candidate)
    selected_candidates = _select_candidates(
        candidates,
        max_per_task=max_per_task,
        max_per_task_outcome=max_per_task_outcome,
    )
    selected_references = {(candidate.shard_name, candidate.row_index) for candidate in selected_candidates}

    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_output = output_path.with_suffix(output_path.suffix + ".tmp")
    if temporary_output.exists():
        temporary_output.unlink()
    counts: Counter[str] = Counter(scan_counts)
    task_groups: set[str] = set()
    emitted_ids: set[str] = set()
    try:
        with temporary_output.open("w", encoding="utf-8", newline="\n") as handle:
            for path, shard_sha256, row_index, row in _iter_parquet_rows(parquet, source_shards, batch_size=batch_size):
                if (path.name, row_index) not in selected_references:
                    continue
                record = _record_from_row(
                    row,
                    revision=revision,
                    shard_name=path.name,
                    shard_sha256=shard_sha256,
                    row_index=row_index,
                )
                if record is None:
                    raise ValueError(f"selection reference unexpectedly has no agent record: {path.name}:{row_index}")
                example_id = str(record["example_id"])
                if example_id in emitted_ids:
                    raise ValueError(f"duplicate exported example_id: {example_id}")
                emitted_ids.add(example_id)
                task_groups.add(str(record["metadata"]["split_group"]))
                outcome = record["terminal_outcome"]
                counts["success"] += int(outcome["value"] == 1)
                counts["non_success"] += int(outcome["value"] == 0)
                handle.write(_canonical_json(record) + "\n")
                counts["emitted"] += 1
                if limit is not None and counts["emitted"] >= limit:
                    break
        temporary_output.replace(output_path)
    except Exception:
        if temporary_output.exists():
            temporary_output.unlink()
        raise

    manifest = {
        "schema_version": SCHEMA_VERSION,
        "output": str(output_path),
        "source_dataset": DATASET_ID,
        "source_url": DATASET_URL,
        "source_revision": revision,
        "source_license": DATASET_LICENSE,
        "source_shards": [
            {"name": name, "sha256": checksum, "bytes": (source_dir / name).stat().st_size}
            for name, checksum in sorted(selected_hashes.items())
        ],
        "rows": dict(sorted(counts.items())),
        "selection": {
            "policy": "stable_sha256_of_pinned_revision_and_source_row",
            "max_per_task": max_per_task,
            "max_per_task_outcome": max_per_task_outcome,
            "eligible_trajectories": len(candidates),
            "eligible_task_groups": len({item.task_name for item in candidates}),
            "selected_before_limit": len(selected_candidates),
            "selected_task_groups_before_limit": len({item.task_name for item in selected_candidates}),
            "limit": limit,
        },
        "emitted_task_groups": len(task_groups),
        "contains_only_agent_messages": True,
        "terminal_outcome_protocol": {
            "label_kind": "terminal_outcome_proxy",
            "outcome_source": "TerminalBench reward",
            "reward_as_feature": False,
            "failure_onset": None,
            "irrecoverability_onset": None,
            "restriction": "not valid for early-warning onset metrics without additional annotations",
        },
    }
    _write_manifest(manifest_path, manifest)
    return manifest

def main() -> int:
    parser = argparse.ArgumentParser(
        description="Export public TerminalBench Parquet trajectories as terminal-outcome proxy JSONL (not onset labels)."
    )
    parser.add_argument("--source-dir", default="data/external/terminalbench-trajectories")
    parser.add_argument("--output", default="data/real/terminalbench_terminal_outcome_proxy.jsonl")
    parser.add_argument("--manifest", help="Defaults to <output>.manifest.json")
    parser.add_argument("--revision", default=DEFAULT_REVISION)
    parser.add_argument("--shard", action="append", help="Parquet filename to import; repeat to select multiple shards")
    parser.add_argument("--limit", type=int, help="Stop after this many exported agent trajectories (for a smoke run)")
    parser.add_argument("--max-per-task", type=int, help="Deterministic cap across eligible trajectories for each task")
    parser.add_argument(
        "--max-per-task-outcome",
        type=int,
        help="Optional cap per task and terminal outcome; requires --max-per-task >= twice this value",
    )
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument(
        "--pyarrow-path",
        help="Explicit directory containing an optional pyarrow installation; never inferred from a temporary project path",
    )
    args = parser.parse_args()
    output = Path(args.output)
    manifest = Path(args.manifest) if args.manifest else output.with_suffix(output.suffix + ".manifest.json")
    summary = export_terminalbench(
        source_dir=Path(args.source_dir),
        output_path=output,
        manifest_path=manifest,
        revision=args.revision,
        shards=args.shard,
        limit=args.limit,
        max_per_task=args.max_per_task,
        max_per_task_outcome=args.max_per_task_outcome,
        batch_size=args.batch_size,
        pyarrow_path=args.pyarrow_path,
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
