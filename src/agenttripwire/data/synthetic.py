from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from agenttripwire.schema import StepRecord, TrajectoryExample


TASK_FAMILIES = [
    "web_navigation",
    "software_editing",
    "api_orchestration",
    "information_retrieval",
]


@dataclass(slots=True)
class SyntheticGeneratorConfig:
    min_steps: int = 4
    max_steps: int = 10
    failure_rate: float = 0.5
    irrecoverable_rate: float = 0.45
    loop_rate: float = 0.35
    invalid_action_rate: float = 0.25
    seed: int = 13


def _make_text(prefix: str, example_id: str, step_id: int) -> str:
    return f"{prefix}:{example_id}:{step_id}"


def generate_synthetic_trajectory(example_id: str, rng: random.Random, config: SyntheticGeneratorConfig) -> TrajectoryExample:
    benchmark = rng.choice(["webarena", "mind2web", "swebench", "toolbench", "gaia"])
    task_family = rng.choice(TASK_FAMILIES)
    step_count = rng.randint(config.min_steps, config.max_steps)
    solved = rng.random() > config.failure_rate
    failure_step = None
    irrecoverable_step = None
    if not solved:
        failure_step = rng.randint(max(2, step_count // 2), step_count - 1)
        if rng.random() < config.irrecoverable_rate:
            irrecoverable_step = failure_step
        elif failure_step < step_count - 1:
            irrecoverable_step = failure_step + rng.randint(1, min(2, step_count - 1 - failure_step))

    steps: list[StepRecord] = []
    plan_text = "discover target, act, verify, finalize"
    repeated_action = ""
    progress = 0.0
    error_buildup = 0.0
    for step_id in range(step_count):
        distance_to_failure = failure_step - step_id if failure_step is not None else 999

        if failure_step is not None and distance_to_failure >= 0 and distance_to_failure < 3:
            invalid_rate = 0.6
            loop_rate = 0.7
            error_buildup = min(1.0, error_buildup + 0.25)
        elif failure_step is not None and distance_to_failure >= 3 and distance_to_failure < 5:
            invalid_rate = 0.35
            loop_rate = 0.55
            error_buildup = min(1.0, error_buildup + 0.12)
        else:
            invalid_rate = config.invalid_action_rate
            loop_rate = config.loop_rate
            error_buildup = max(0.0, error_buildup - 0.05)

        valid_action = rng.random() > invalid_rate
        same_action = step_id > 0 and rng.random() < loop_rate
        action = repeated_action if same_action and repeated_action else f"{rng.choice(['click', 'type', 'open', 'edit', 'call'])}({rng.choice(['search', 'submit', 'inspect', 'apply', 'fetch'])})"
        if not valid_action:
            action = f"INVALID::{action}"
        repeated_action = action if not same_action else repeated_action

        if failure_step is not None and step_id >= failure_step:
            if irrecoverable_step is not None and step_id >= irrecoverable_step:
                error_type = rng.choice(["schema_violation", "tool_misuse", "state_corruption", "irreversible_side_effect"])
                progress_delta = -abs(rng.random() * 0.5)
            else:
                error_type = rng.choice(["retryable_tool_error", "stale_state", "misread_observation"])
                progress_delta = -abs(rng.random() * 0.2)
        else:
            error_type = "none" if rng.random() > error_buildup else rng.choice(["retryable_tool_error", "stale_state", "misread_observation"])
            progress_delta = rng.random() * 0.2 if error_type == "none" else -0.05
            progress += progress_delta

        confidence_base = 0.88 - 0.06 * step_id - 0.15 * error_buildup
        confidence = min(0.98, max(0.05, confidence_base + rng.uniform(-0.08, 0.08)))
        side_effect_risk = 0.8 if "edit" in action or "call" in action else 0.15

        steps.append(
            StepRecord(
                step_id=step_id,
                observation=_make_text("obs", example_id, step_id),
                action=action,
                tool_name=rng.choice(["browser", "editor", "api", "retriever", "shell"]),
                tool_args=json.dumps({"arg": step_id, "family": task_family}),
                tool_output=_make_text("out", example_id, step_id) if error_type == "none" else f"error:{error_type}",
                plan_text=plan_text,
                confidence=confidence,
                valid_action=valid_action,
                progress_delta=progress_delta,
                side_effect_risk=side_effect_risk,
                error_type=error_type,
            )
        )

    final_reward = 1.0 if solved else 0.0
    return TrajectoryExample(
        example_id=example_id,
        benchmark=benchmark,
        task_family=task_family,
        steps=steps,
        solved=solved,
        failure_step=failure_step,
        irrecoverable_step=irrecoverable_step,
        final_reward=final_reward,
        metadata={"synthetic": True},
    )


def generate_synthetic_dataset(sample_count: int, seed: int = 13, config: SyntheticGeneratorConfig | None = None, id_prefix: str = "synthetic") -> list[TrajectoryExample]:
    config = config or SyntheticGeneratorConfig(seed=seed)
    rng = random.Random(seed)
    return [generate_synthetic_trajectory(f"{id_prefix}-{index}", rng, config) for index in range(sample_count)]


def save_jsonl(dataset, output_path):
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for example in dataset:
            handle.write(json.dumps(example.to_dict(), ensure_ascii=True) + "\n")
