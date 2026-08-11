from __future__ import annotations

"""Convert the public AgentRx trace subset into the AgentTripWire schema.

The importer intentionally does *not* use the annotators' descriptions as
features.  It retains the original action/message order and uses only the
published onset indices for the two terminal labels.  AgentRx labels steps
from one, whereas AgentTripWire stores zero-based indices; the conversion is
recorded in every example's provenance metadata.
"""

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from agenttripwire.data.loaders import write_jsonl
from agenttripwire.schema import StepRecord, TrajectoryExample


def _read(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=True, sort_keys=True)


def _root_step(label: dict[str, Any]) -> int:
    failures = label.get("failures", [])
    root_id = label.get("root_cause", {}).get("failure_id")
    for failure in failures:
        if str(failure.get("failure_id")) == str(root_id):
            return int(failure["step_number"])
    raise ValueError(f"{label.get('trajectory_id')}: root cause has no matching failure step")


def _first_step(label: dict[str, Any]) -> int:
    steps = [int(item["step_number"]) for item in label.get("failures", [])]
    if not steps:
        raise ValueError(f"{label.get('trajectory_id')}: no published failure steps")
    return min(steps)


def _message_steps(messages: list[dict[str, Any]]) -> list[StepRecord]:
    """Keep one monitoring record per source message, in exact source order."""
    steps: list[StepRecord] = []
    for position, message in enumerate(messages):
        role = str(message.get("role", message.get("source", "unknown")))
        tool_calls = message.get("tool_calls") or []
        tool_name = role
        tool_args: Any = {}
        if tool_calls:
            first = tool_calls[0]
            function = first.get("function", first) if isinstance(first, dict) else {}
            tool_name = str(function.get("name", role)) if isinstance(function, dict) else role
            tool_args = function.get("arguments", {}) if isinstance(function, dict) else {}
        elif message.get("name"):
            tool_name = str(message["name"])
        action = _text(message.get("content", ""))
        steps.append(
            StepRecord(
                step_id=position,
                observation="",
                action=action,
                tool_name=tool_name,
                tool_args=_text(tool_args),
                tool_output="",
                plan_text="",
                confidence=0.5,
                valid_action=True,
                progress_delta=0.0,
                side_effect_risk=0.0,
                error_type="none",
            )
        )
    return steps


def _example(
    *,
    example_id: str,
    benchmark: str,
    task_family: str,
    messages: list[dict[str, Any]],
    label: dict[str, Any],
    source_path: Path,
    split_group: str,
) -> TrajectoryExample:
    steps = _message_steps(messages)
    # AgentRx's public labels use source-message positions starting at 1.
    failure_step = _first_step(label) - 1
    irrecoverable_step = _root_step(label) - 1
    if failure_step < 0 or irrecoverable_step < failure_step or irrecoverable_step >= len(steps):
        raise ValueError(
            f"{example_id}: source label is outside {len(steps)} messages "
            f"(failure={failure_step}, irrecoverable={irrecoverable_step})"
        )
    return TrajectoryExample(
        example_id=example_id,
        benchmark=benchmark,
        task_family=task_family,
        steps=steps,
        solved=False,
        failure_step=failure_step,
        irrecoverable_step=irrecoverable_step,
        final_reward=0.0,
        metadata={
            "source": f"AgentRx public repository:{source_path.as_posix()}",
            "source_sha256": _sha256(source_path),
            "label_protocol": "published AgentRx ground-truth annotation",
            "published_label_source": "Microsoft AgentRx ground_truth",
            "label_scope": "published_benchmark_annotation",
            "step_index_conversion": "AgentRx one-based message position -> zero-based schema index",
            "split_group": split_group,
            "synthetic": False,
        },
    )


def _tau_examples(root: Path) -> list[TrajectoryExample]:
    labels = {str(item["trajectory_id"]): item for item in _read(root / "data/ground_truth/tau_ground_truth.json")}
    output: list[TrajectoryExample] = []
    for path in sorted((root / "trajectories/tau-retail").glob("*.json")):
        raw = _read(path)
        task_id = str(raw["task_id"])
        if task_id not in labels:
            continue
        output.append(
            _example(
                example_id=f"agentrx-tau-retail-{task_id}",
                benchmark="agentrx_tau_retail",
                task_family="tool_using_retail",
                messages=list(raw["traj"]),
                label=labels[task_id],
                source_path=path,
                split_group=f"agentrx-tau-task-{task_id}",
            )
        )
    return output


def _magentic_examples(root: Path) -> list[TrajectoryExample]:
    labels = {str(item["trajectory_id"]): item for item in _read(root / "data/ground_truth/magentic_one_ground_truth.json")}
    trace_index = _read(root / "trajectories/magentic-one/trajectories_info.json")
    output: list[TrajectoryExample] = []
    for family, traces in trace_index.items():
        for trace_id, trace_info in traces.items():
            if trace_id not in labels:
                # Public trace-index entries without a matching published label are excluded; guessing an alignment would corrupt the benchmark.
                continue
            path = root / "trajectories/magentic-one/trajectories" / trace_info["name"]
            output.append(
                _example(
                    example_id=f"agentrx-magentic-one-{trace_id}",
                    benchmark="agentrx_magentic_one",
                    task_family="multi_agent_web_research",
                    messages=list(_read(path)),
                    label=labels[trace_id],
                    source_path=path,
                    split_group=f"agentrx-magentic-task-{trace_id}",
                )
            )
    return output


def main() -> int:
    parser = argparse.ArgumentParser(description="Convert public AgentRx logs and published labels to AgentTripWire JSONL")
    parser.add_argument("--source-dir", default="data/external/AgentRx")
    parser.add_argument("--output", default="data/real/agentrx_published.jsonl")
    args = parser.parse_args()

    root = Path(args.source_dir)
    if not (root / "data/ground_truth").is_dir():
        raise FileNotFoundError(f"not an AgentRx checkout: {root}")
    dataset = _tau_examples(root) + _magentic_examples(root)
    ids = [item.example_id for item in dataset]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate AgentRx example identifiers")
    write_jsonl(dataset, args.output)
    summary = {
        "output": str(args.output),
        "trajectories": len(dataset),
        "steps": sum(len(item.steps) for item in dataset),
        "benchmarks": {name: sum(item.benchmark == name for item in dataset) for name in sorted({item.benchmark for item in dataset})},
        "warning": "This is the public AgentRx subset. It contains failed trajectories with published onset annotations; it is not a complete real-world evaluation corpus.",
    }
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
