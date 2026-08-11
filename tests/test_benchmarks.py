from __future__ import annotations

from pathlib import Path

from agenttripwire.data.loaders import adapt_mind2web_trace, adapt_swebench_trace, adapt_webarena_trace, load_benchmark_dataset


def test_webarena_adapter_builds_trajectory() -> None:
    record = {
        "example_id": "webarena-1",
        "steps": [
            {
                "observation": "Search page",
                "action": "click(search)",
                "tool_name": "browser",
                "tool_args": {"target": "search"},
                "tool_output": "ok",
                "confidence": 0.92,
                "valid_action": True,
                "progress_delta": 0.2,
                "side_effect_risk": 0.1,
                "error_type": "none",
            }
        ],
        "solved": True,
    }

    trajectory = adapt_webarena_trace(record)
    assert trajectory.benchmark == "webarena"
    assert trajectory.task_family == "web_navigation"
    assert len(trajectory.steps) == 1


def test_swebench_adapter_and_dataset_loader(tmp_path: Path) -> None:
    payload = [
        {
            "example_id": "swe-1",
            "actions": [
                {
                    "observation": "failing test",
                    "action": "edit(file.py)",
                    "tool_name": "editor",
                    "tool_args": {"file": "file.py"},
                    "tool_output": "patched",
                    "confidence": 0.8,
                    "valid_action": True,
                    "progress_delta": 0.3,
                    "side_effect_risk": 0.7,
                    "error_type": "none",
                }
            ],
            "solved": False,
            "failure_step": 1,
            "irrecoverable_step": 1,
        }
    ]

    input_path = tmp_path / "bench.json"
    input_path.write_text(__import__("json").dumps(payload), encoding="utf-8")

    trajectories = load_benchmark_dataset(input_path, benchmark="swebench")
    assert len(trajectories) == 1
    assert trajectories[0].benchmark == "swebench"


def test_mind2web_adapter_handles_nested_actions() -> None:
    record = {
        "example_id": "mind2web-1",
        "actions": [
            {
                "state": "home",
                "action": "type(query)",
                "tool": "browser",
                "arguments": {"text": "hello"},
                "result": "submitted",
            }
        ],
    }

    trajectory = adapt_mind2web_trace(record)
    assert trajectory.benchmark == "mind2web"
    assert trajectory.steps[0].tool_name == "browser"
