from __future__ import annotations

import importlib.util
from pathlib import Path

from agenttripwire.schema import StepRecord, TrajectoryExample


def _module():
    path = Path("scripts/prepare_grouped_study.py")
    spec = importlib.util.spec_from_file_location("prepare_grouped_study", path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _example(group: str, index: int, event: bool) -> TrajectoryExample:
    steps = [
        StepRecord(step_id=step, observation="", action="a", tool_name="tool", tool_args="{}", tool_output="")
        for step in range(3)
    ]
    return TrajectoryExample(
        example_id=f"{group}-{index}",
        benchmark="public",
        task_family="unit",
        steps=steps,
        terminal_outcome_step=2 if event else None,
        solved=not event,
        metadata={
            "source": "https://example.invalid/source",
            "source_sha256": f"hash-{group}-{index}",
            "label_scope": "published_benchmark_annotation",
            "label_protocol": "published terminal outcome",
            "published_label_source": "published reward",
            "split_group": group,
        },
    )


def test_target_specific_grouped_split_preserves_public_controls_and_groups() -> None:
    module = _module()
    examples = [
        item
        for group_index in range(9)
        for item in (
            _example(f"group-{group_index}", 0, True),
            _example(f"group-{group_index}", 1, False),
        )
    ]

    splits, allocation = module.prepare(
        examples,
        targets=("terminal_outcome",),
        seed=17,
        minimum_events=1,
        minimum_controls=1,
        minimum_groups=1,
        attempts=20,
        allow_published=True,
    )

    groups = [{item.metadata["split_group"] for item in splits[name]} for name in ("train", "valid", "test")]
    assert all(groups)
    assert not (groups[0] & groups[1])
    assert not (groups[0] & groups[2])
    assert not (groups[1] & groups[2])
    assert all(any(item.terminal_outcome_step is not None for item in splits[name]) for name in splits)
    assert all(any(item.terminal_outcome_step is None for item in splits[name]) for name in splits)
    assert allocation["totals"]["terminal_outcome_events"] == 9.0
