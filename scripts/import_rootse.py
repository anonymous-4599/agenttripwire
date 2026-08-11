from __future__ import annotations

"""Convert RootSE human-labelled coding-agent trajectories to JSONL.

RootSE provides a human annotation for the earliest decisive error in each
failed repository-level coding trajectory.  That label is exported as
``failure_step``.  It is *not* an irrecoverability annotation, so
``irrecoverable_step`` remains null for every example.  The script never uses
RootSE's gold patch, test patch, failed tests, failure reason, or original
mission prompt as a model feature.

The output is suitable for a real, human-critical-error onset study, subject
to the important limitation that RootSE contains failed trajectories only and
therefore cannot by itself estimate deployment false-alert rates.
"""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any, Iterable


DATASET_ID = "dengdan1999/RootSE"
DATASET_URL = f"https://huggingface.co/datasets/{DATASET_ID}"
DEFAULT_REVISION = "c3e54cf25f99eddd85d8c9cbe3f41528e5e7f957"
DATASET_LICENSE = "MIT"
SCHEMA_VERSION = "agentripwire-rootse-human-critical-error-v1"


def _canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=True, sort_keys=True, separators=(",", ":"), default=str)


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _text(value: Any) -> str:
    if value is None:
        return ""
    return value if isinstance(value, str) else _canonical_json(value)


def _action_fields(value: Any) -> tuple[str, str, bool]:
    """Preserve heterogeneous RootSE agent actions without semantic guesses."""
    calls: list[dict[str, Any]] = []
    if isinstance(value, list):
        calls = [item for item in value if isinstance(item, dict)]
    elif isinstance(value, dict):
        calls = [value]

    names: list[str] = []
    call_ok: list[bool] = []
    for call in calls:
        name = call.get("func_name", call.get("tool", call.get("name", "unknown")))
        names.append(_text(name))
        if "call_ok" in call:
            call_ok.append(bool(call["call_ok"]))
    all_recorded_calls_ok = all(call_ok) if call_ok else True
    return "|".join(names) if names else "none", _canonical_json(value), all_recorded_calls_ok


def _step_from_source(source_step: dict[str, Any], *, position: int, source_name: str) -> dict[str, Any]:
    """Map one original_traj entry while preserving its original zero-based index."""
    try:
        source_index = int(source_step["index"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"{source_name}: trajectory entry {position} lacks an integer index") from exc
    if source_index != position:
        raise ValueError(
            f"{source_name}: source trajectory index {source_index} disagrees with order position {position}; "
            "refusing to silently relabel a human annotation"
        )
    raw_action = source_step.get("action")
    tool_name, tool_args, valid_action = _action_fields(raw_action)
    response = _text(source_step.get("response"))
    action = response if response else _text(raw_action)
    return {
        "step_id": source_index,
        # `state` and `observation` are both source trajectory information
        # produced at this step.  They are not derived from any RootSE label.
        "observation": _text(source_step.get("state")),
        "action": action,
        "tool_name": tool_name,
        "tool_args": tool_args,
        "tool_output": _text(source_step.get("observation")),
        # RootSE chain-of-thought is intentionally excluded to avoid source-specific
        # reasoning-style artifacts. The monitor uses only completed actions and observations.
        "plan_text": "",
        "confidence": 0.5,
        "valid_action": valid_action,
        "progress_delta": 0.0,
        "side_effect_risk": 0.0,
        "error_type": "observed_call_failure" if not valid_action else "none",
    }


def _record_from_payload(
    payload: dict[str, Any],
    *,
    revision: str,
    source_relative_path: str,
    source_sha256: str,
) -> dict[str, Any]:
    """Build one schema record from a RootSE JSON payload, with strict labels."""
    source_name = source_relative_path
    trajectory = payload.get("original_traj")
    if not isinstance(trajectory, list) or not trajectory:
        raise ValueError(f"{source_name}: original_traj must be a non-empty list")
    if not all(isinstance(step, dict) for step in trajectory):
        raise ValueError(f"{source_name}: every original_traj entry must be an object")
    try:
        failure_step = int(payload["failure_id"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"{source_name}: failure_id must be an integer-like zero-based source index") from exc
    if not 0 <= failure_step < len(trajectory):
        raise ValueError(f"{source_name}: failure_id {failure_step} outside trajectory length {len(trajectory)}")

    steps = [_step_from_source(step, position=index, source_name=source_name) for index, step in enumerate(trajectory)]
    # Step mapping validates source index == sequence position.  This makes
    # failure_id's documented zero-based indexing auditable rather than an
    # assumption hidden in an offset conversion.
    repo = _text(payload.get("repo"))
    instance_id = _text(payload.get("instance_id"))
    if not repo or not instance_id:
        raise ValueError(f"{source_name}: repo and instance_id are required for provenance")
    id_material = f"{DATASET_ID}|{revision}|{source_relative_path}|{source_sha256}|{instance_id}"
    return {
        "schema_version": SCHEMA_VERSION,
        "example_id": "rootse-" + _sha256_bytes(id_material.encode("utf-8"))[:24],
        "benchmark": "rootse",
        "task_family": "repository_coding",
        "steps": steps,
        "solved": False,
        "failure_step": failure_step,
        # RootSE does not establish an irrecoverability onset.  Keeping this
        # null is a substantive protocol decision, not missing-data cleanup.
        "irrecoverable_step": None,
        "metadata": {
            "source": f"{DATASET_URL}/resolve/{revision}/{source_relative_path}",
            "source_dataset": DATASET_ID,
            "source_revision": revision,
            "source_license": DATASET_LICENSE,
            "source_file": source_relative_path,
            "source_sha256": source_sha256,
            "source_instance_id": instance_id,
            "source_repo": repo,
            "source_base_commit": _text(payload.get("base_commit")),
            "source_agent": _text(payload.get("agent")),
            "source_model": _text(payload.get("model")),
            "split_group": "rootse-repo-" + _sha256_bytes(repo.encode("utf-8"))[:16],
            "label_scope": "published_benchmark_annotation",
            "label_protocol": "RootSE human-annotated earliest decisive error (failure_id)",
            "published_label_source": "RootSE failure_id",
            "label_kind": "human_critical_error",
            "failure_label_semantics": "human-annotated earliest decisive error; RootSE failure_id is zero-based",
            "failure_index_conversion": "none (source zero-based index preserved)",
            "irrecoverability_label_available": False,
            "synthetic": False,
            "excluded_nonfeature_fields": [
                "gold_patch",
                "test_patch",
                "failed_tests",
                "failure_reason",
                "original_mission_prompt",
                "original_traj.thought",
                "original_traj.execution_time",
                "original_traj.extra_info",
            ],
            "usage_restriction": (
                "valid for human-critical-error onset evaluation only; RootSE contains failed trajectories "
                "and does not alone estimate real-world false-alert rate or irrecoverability"
            ),
        },
    }


def _iter_source_files(root: Path) -> Iterable[Path]:
    data_root = root / "data"
    if not data_root.is_dir():
        raise FileNotFoundError(f"not a RootSE checkout (missing data directory): {root}")
    files = sorted(data_root.rglob("*.json"))
    if not files:
        raise FileNotFoundError(f"no RootSE JSON records found under {data_root}")
    return files


def _write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=True, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def export_rootse(
    *,
    source_dir: Path,
    output_path: Path,
    manifest_path: Path,
    revision: str = DEFAULT_REVISION,
    limit: int | None = None,
) -> dict[str, Any]:
    """Export RootSE with human failure labels and an audit manifest."""
    if limit is not None and limit < 1:
        raise ValueError("limit must be positive when supplied")
    source_dir = source_dir.resolve()
    files = list(_iter_source_files(source_dir))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_suffix(output_path.suffix + ".tmp")
    if temporary.exists():
        temporary.unlink()

    counts: Counter[str] = Counter()
    groups: set[str] = set()
    example_ids: set[str] = set()
    file_manifest: list[dict[str, Any]] = []
    try:
        with temporary.open("w", encoding="utf-8", newline="\n") as handle:
            for path in files:
                relative = path.relative_to(source_dir).as_posix()
                checksum = _sha256_file(path)
                payload = json.loads(path.read_text(encoding="utf-8"))
                if not isinstance(payload, dict):
                    raise ValueError(f"{relative}: RootSE record must be an object")
                record = _record_from_payload(
                    payload,
                    revision=revision,
                    source_relative_path=relative,
                    source_sha256=checksum,
                )
                if record["example_id"] in example_ids:
                    raise ValueError(f"duplicate RootSE example id: {record['example_id']}")
                example_ids.add(record["example_id"])
                groups.add(str(record["metadata"]["split_group"]))
                handle.write(_canonical_json(record) + "\n")
                counts["trajectories"] += 1
                counts["steps"] += len(record["steps"])
                counts["human_critical_error_labels"] += 1
                file_manifest.append({"path": relative, "sha256": checksum})
                if limit is not None and counts["trajectories"] >= limit:
                    break
        temporary.replace(output_path)
    except Exception:
        if temporary.exists():
            temporary.unlink()
        raise

    manifest = {
        "schema_version": SCHEMA_VERSION,
        "output": str(output_path),
        "source_dataset": DATASET_ID,
        "source_url": DATASET_URL,
        "source_revision": revision,
        "source_license": DATASET_LICENSE,
        "files": file_manifest,
        "counts": dict(sorted(counts.items())),
        "split_groups": len(groups),
        "label_protocol": {
            "label_kind": "human_critical_error",
            "failure_step": "RootSE human-annotated earliest decisive error, source zero-based index",
            "irrecoverable_step": None,
            "prohibited_features": [
                "gold_patch",
                "test_patch",
                "failed_tests",
                "failure_reason",
                "original_mission_prompt",
                "original_traj.thought",
                "original_traj.execution_time",
                "original_traj.extra_info",
            ],
        },
        "warning": (
            "All RootSE trajectories are failed cases. This export supports human-critical-error onset analysis, "
            "not standalone false-alert or irrecoverability claims."
        ),
        "limit": limit,
    }
    _write_json(manifest_path, manifest)
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Convert RootSE human critical-error annotations to AgentTripWire-compatible JSONL."
    )
    parser.add_argument("--source-dir", default="data/external/rootse")
    parser.add_argument("--output", default="data/real/rootse_human_critical_error.jsonl")
    parser.add_argument("--manifest", help="Defaults to <output>.manifest.json")
    parser.add_argument("--revision", default=DEFAULT_REVISION)
    parser.add_argument("--limit", type=int, help="Export only this many records for a smoke run")
    args = parser.parse_args()
    output = Path(args.output)
    manifest = Path(args.manifest) if args.manifest else output.with_suffix(output.suffix + ".manifest.json")
    summary = export_rootse(
        source_dir=Path(args.source_dir),
        output_path=output,
        manifest_path=manifest,
        revision=args.revision,
        limit=args.limit,
    )
    concise = {
        "output": summary["output"],
        "trajectories": summary["counts"]["trajectories"],
        "steps": summary["counts"]["steps"],
        "human_critical_error_labels": summary["counts"]["human_critical_error_labels"],
        "split_groups": summary["split_groups"],
        "source_revision": summary["source_revision"],
        "manifest": str(manifest),
        "warning": summary["warning"],
    }
    print(json.dumps(concise, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
