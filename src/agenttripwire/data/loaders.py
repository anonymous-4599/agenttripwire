from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from agenttripwire.schema import StepRecord, TrajectoryExample


def load_jsonl(path: str | Path) -> list[TrajectoryExample]:
    dataset: list[TrajectoryExample] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            dataset.append(TrajectoryExample.from_dict(json.loads(line)))
    return dataset


def write_jsonl(dataset: list[TrajectoryExample], path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with Path(path).open("w", encoding="utf-8") as handle:
        for example in dataset:
            handle.write(json.dumps(example.to_dict(), ensure_ascii=True) + "\n")


def _coerce_step(record: dict[str, Any], index: int) -> StepRecord:
    return StepRecord(
        step_id=index,
        observation=str(record.get("observation", record.get("state", ""))),
        action=str(record.get("action", "")),
        tool_name=str(record.get("tool_name", record.get("tool", "unknown"))),
        tool_args=json.dumps(record.get("tool_args", record.get("arguments", {}))),
        tool_output=str(record.get("tool_output", record.get("result", ""))),
        plan_text=str(record.get("plan_text", "")),
        confidence=float(record.get("confidence", 0.5)),
        valid_action=bool(record.get("valid_action", True)),
        progress_delta=float(record.get("progress_delta", 0.0)),
        side_effect_risk=float(record.get("side_effect_risk", 0.0)),
        error_type=str(record.get("error_type", "none")),
    )


def adapt_benchmark_log(record: dict[str, Any], benchmark: str, task_family: str) -> TrajectoryExample:
    steps = record.get("steps", [])
    if not steps and "actions" in record:
        steps = record["actions"]
    step_objects = [_coerce_step(step, index) for index, step in enumerate(steps)]
    return TrajectoryExample(
        example_id=str(record.get("example_id", record.get("id", "unknown"))),
        benchmark=benchmark,
        task_family=task_family,
        steps=step_objects,
        solved=bool(record.get("solved", False)),
        failure_step=record.get("failure_step"),
        irrecoverable_step=record.get("irrecoverable_step"),
        terminal_outcome_step=record.get("terminal_outcome_step"),
        final_reward=float(record.get("final_reward", 0.0)),
        metadata=dict(record.get("metadata", {})),
    )


def adapt_webarena_trace(record: dict[str, Any]) -> TrajectoryExample:
    return adapt_benchmark_log(record, benchmark="webarena", task_family="web_navigation")


def adapt_mind2web_trace(record: dict[str, Any]) -> TrajectoryExample:
    return adapt_benchmark_log(record, benchmark="mind2web", task_family="web_navigation")


def adapt_swebench_trace(record: dict[str, Any]) -> TrajectoryExample:
    return adapt_benchmark_log(record, benchmark="swebench", task_family="software_editing")


def load_benchmark_dataset(path: str | Path, benchmark: str) -> list[TrajectoryExample]:
    source = Path(path)
    if source.suffix.lower() == ".jsonl":
        records = [json.loads(line) for line in source.read_text(encoding="utf-8").splitlines() if line.strip()]
    else:
        payload = json.loads(source.read_text(encoding="utf-8"))
        records = payload if isinstance(payload, list) else payload.get("records", [])

    adapters = {
        "webarena": adapt_webarena_trace,
        "mind2web": adapt_mind2web_trace,
        "swebench": adapt_swebench_trace,
    }
    adapter = adapters.get(benchmark, adapt_benchmark_log)
    return [adapter(record) for record in records]
