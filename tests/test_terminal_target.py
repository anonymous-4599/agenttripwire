from __future__ import annotations

import json
from pathlib import Path

import pytest

from agenttripwire.cli import build_parser
from agenttripwire.data.loaders import load_jsonl, write_jsonl
from agenttripwire.eval.runner import audit_splits, run_study
from agenttripwire.models.tripwire import TripwireConfig, TripwireForecaster
from agenttripwire.schema import StepRecord, TrajectoryExample


def _example(example_id: str, terminal_outcome_step: int | None) -> TrajectoryExample:
    steps = [
        StepRecord(
            step_id=index,
            observation=f"observation-{index}",
            action=f"action-{index}",
            tool_name="tool",
            tool_args="{}",
            tool_output="ok",
            progress_delta=0.1,
        )
        for index in range(5)
    ]
    return TrajectoryExample(
        example_id=example_id,
        benchmark="unit",
        task_family="unit",
        steps=steps,
        # Deliberately do not derive an outcome event from this terminal flag.
        solved=terminal_outcome_step is None,
        final_reward=1.0 if terminal_outcome_step is None else 0.0,
        terminal_outcome_step=terminal_outcome_step,
        metadata={"synthetic": True},
    )


def test_terminal_outcome_roundtrips_without_inferring_labels(tmp_path: Path) -> None:
    labelled = _example("labelled", terminal_outcome_step=3)
    control = _example("control", terminal_outcome_step=None)
    path = tmp_path / "examples.jsonl"
    write_jsonl([labelled, control], path)

    loaded = load_jsonl(path)
    assert loaded[0].terminal_outcome_step == 3
    assert loaded[1].terminal_outcome_step is None
    assert loaded[1].failure_step is None
    assert TripwireForecaster.target_at(loaded[0], 2, 2, "terminal_outcome") == 1.0
    assert list(TripwireForecaster.decision_indices(loaded[0], "terminal_outcome")) == [0, 1, 2, 3]


def test_audit_reports_terminal_outcome_events_controls_and_invalid_indices() -> None:
    train = [_example("train-event", 3), _example("train-control", None)]
    valid = [_example("valid-event", 3), _example("valid-control", None)]
    test = [_example("test-event", 3), _example("test-control", None)]
    report = audit_splits(train, valid, test)
    assert report["splits"]["test"]["terminal_outcome_event_trajectories"] == 1
    assert report["splits"]["test"]["terminal_outcome_control_trajectories"] == 1

    test[0].terminal_outcome_step = len(test[0].steps)
    with pytest.raises(ValueError, match="terminal_outcome_step"):
        audit_splits(train, valid, test)


def test_terminal_outcome_only_study_uses_explicit_target(tmp_path: Path) -> None:
    paths: list[Path] = []
    for split in ("train", "valid", "test"):
        path = tmp_path / f"{split}.jsonl"
        write_jsonl([_example(f"{split}-event", 3), _example(f"{split}-control", None)], path)
        paths.append(path)

    output_dir = tmp_path / "study"
    result = run_study(
        *map(str, paths),
        output_dir=output_dir,
        horizons=(1, 3),
        seeds=(7,),
        include_ablations=False,
        targets=("terminal_outcome",),
    )
    assert result["targets"] == ["terminal_outcome"]
    assert set(result["summary"]["tasks"]) == {"terminal_outcome"}
    assert result["audit"]["splits"]["test"]["terminal_outcome_event_trajectories"] == 1
    assert (output_dir / "study_results.csv").exists()


def test_post_calibration_projection_respects_horizons_and_target_order(monkeypatch: pytest.MonkeyPatch) -> None:
    model = TripwireForecaster(
        TripwireConfig(
            horizons=(1, 3, 5),
            targets=("failure", "irrecoverable", "terminal_outcome"),
            hidden_dim=4,
            epochs=1,
        )
    )
    trajectory = _example("projection", 3)
    raw = {
        ("failure", 1): 0.70,
        ("failure", 3): 0.20,
        ("failure", 5): 0.40,
        ("irrecoverable", 1): 0.80,
        ("irrecoverable", 3): 0.90,
        ("irrecoverable", 5): 0.10,
        ("terminal_outcome", 1): 0.10,
        ("terminal_outcome", 3): 0.30,
        ("terminal_outcome", 5): 0.20,
    }
    monkeypatch.setattr(model, "_raw_probability", lambda _trajectory, _index, horizon, target: raw[(target, horizon)])

    failure = [model.probability(trajectory, 0, horizon, "failure") for horizon in (1, 3, 5)]
    irrecoverable = [model.probability(trajectory, 0, horizon, "irrecoverable") for horizon in (1, 3, 5)]
    outcome = [model.probability(trajectory, 0, horizon, "terminal_outcome") for horizon in (1, 3, 5)]
    assert failure == sorted(failure)
    assert irrecoverable == sorted(irrecoverable)
    assert outcome == sorted(outcome)
    # Failure and irrecoverability are distinct onset events.  When a failure
    # onset precedes an irrecoverability onset, the former can fall outside the
    # H-step window while the latter remains inside it; they must not be
    # cross-clamped.  Only horizon monotonicity is a valid probability order.
    assert irrecoverable[0] > failure[0]


def test_legacy_model_artifact_loads_with_default_targets(tmp_path: Path) -> None:
    model = TripwireForecaster(TripwireConfig(epochs=1, hidden_dim=4, seed=3))
    model.fit([_example("event", 3), _example("control", None)])
    modern_path = tmp_path / "modern.json"
    model.save(modern_path)
    payload = json.loads(modern_path.read_text(encoding="utf-8"))
    payload["config"].pop("targets")
    payload["config"].pop("max_negative_prefixes_per_trajectory")
    payload.pop("heads")
    payload.pop("terminal_outcome_heads")
    legacy_path = tmp_path / "legacy.json"
    legacy_path.write_text(json.dumps(payload), encoding="utf-8")

    restored = TripwireForecaster.load(legacy_path)
    assert restored.config.targets == ("failure", "irrecoverable")
    assert restored.config.max_negative_prefixes_per_trajectory == 12
    assert set(restored.failure_heads) == {1, 3, 5}

def test_cli_parses_terminal_outcome_target_selection() -> None:
    args = build_parser().parse_args(
        [
            "study",
            "--train",
            "train.jsonl",
            "--valid",
            "valid.jsonl",
            "--test",
            "test.jsonl",
            "--targets",
            "terminal_outcome",
        ]
    )
    assert args.targets == ("terminal_outcome",)

def test_terminal_outcome_risk_triggers_repair_recommendation(monkeypatch: pytest.MonkeyPatch) -> None:
    model = TripwireForecaster(TripwireConfig(targets=("terminal_outcome",), hidden_dim=4, epochs=1))
    trajectory = _example("high-risk", 3)
    monkeypatch.setattr(
        model,
        "_constrained_probabilities",
        lambda _trajectory, _index: {"terminal_outcome": {1: 0.7, 3: 0.7, 5: 0.7}},
    )
    assert model.predict(trajectory, 0).recommendation == "invoke_repair_or_verify"
