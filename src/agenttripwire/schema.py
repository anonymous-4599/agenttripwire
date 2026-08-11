from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any


@dataclass(slots=True)
class StepRecord:
    step_id: int
    observation: str
    action: str
    tool_name: str
    tool_args: str
    tool_output: str
    plan_text: str = ""
    confidence: float = 0.5
    valid_action: bool = True
    progress_delta: float = 0.0
    side_effect_risk: float = 0.0
    error_type: str = "none"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class TrajectoryExample:
    example_id: str
    benchmark: str
    task_family: str
    steps: list[StepRecord] = field(default_factory=list)
    solved: bool = False
    failure_step: int | None = None
    irrecoverable_step: int | None = None
    # This is independent of failure annotations and is populated only when a
    # source explicitly supplies a labelled terminal-outcome decision.
    terminal_outcome_step: int | None = None
    final_reward: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "example_id": self.example_id,
            "benchmark": self.benchmark,
            "task_family": self.task_family,
            "steps": [step.to_dict() for step in self.steps],
            "solved": self.solved,
            "failure_step": self.failure_step,
            "irrecoverable_step": self.irrecoverable_step,
            "terminal_outcome_step": self.terminal_outcome_step,
            "final_reward": self.final_reward,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TrajectoryExample":
        return cls(
            example_id=str(data["example_id"]),
            benchmark=str(data["benchmark"]),
            task_family=str(data["task_family"]),
            steps=[StepRecord(**step) for step in data.get("steps", [])],
            solved=bool(data.get("solved", False)),
            failure_step=data.get("failure_step"),
            irrecoverable_step=data.get("irrecoverable_step"),
            terminal_outcome_step=data.get("terminal_outcome_step"),
            final_reward=float(data.get("final_reward", 0.0)),
            metadata=dict(data.get("metadata", {})),
        )
