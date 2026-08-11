from pathlib import Path

import pytest

from agenttripwire.data.synthetic import generate_synthetic_dataset, save_jsonl
from agenttripwire.eval.runner import _policy_metrics, audit_splits, run_study
from agenttripwire.schema import StepRecord, TrajectoryExample


def test_study_writes_seeded_results(tmp_path: Path) -> None:
    datasets = [generate_synthetic_dataset(12, seed=value, id_prefix=name) for name, value in zip(("train", "valid", "test"), (7, 8, 9))]
    paths = []
    for name, dataset in zip(("train", "valid", "test"), datasets):
        path = tmp_path / f"{name}.jsonl"
        save_jsonl(dataset, path)
        paths.append(path)
    output_dir = tmp_path / "artifacts"
    results = run_study(*map(str, paths), output_dir=output_dir, seeds=(3,), include_ablations=False)
    assert results["protocol_version"] == "2.3"
    assert "seed_std" in results["summary"]["tasks"]["failure"]["tripwire"]["horizon_1"]["roc_auc"]
    assert "heldout_group_bootstrap" in results
    assert "_heldout_action_scores" not in results["runs"][0]
    assert "failure" in results["summary"]["tasks"]
    assert "irrecoverable" in results["summary"]["tasks"]
    assert (output_dir / "study_results.json").exists()
    assert (output_dir / "study_results.csv").exists()


def test_audit_rejects_example_overlap() -> None:
    dataset = generate_synthetic_dataset(2, seed=1)
    with pytest.raises(ValueError, match="overlap"):
        audit_splits(dataset, dataset, generate_synthetic_dataset(2, seed=2))


def test_audit_rejects_declared_group_overlap_even_with_distinct_ids() -> None:
    train = generate_synthetic_dataset(2, seed=1, id_prefix="train")
    valid = generate_synthetic_dataset(2, seed=2, id_prefix="valid")
    test = generate_synthetic_dataset(2, seed=3, id_prefix="test")
    train[0].metadata["split_group"] = "same-task-or-domain"
    test[0].metadata["split_group"] = "same-task-or-domain"
    with pytest.raises(ValueError, match="split_group overlap"):
        audit_splits(train, valid, test)


def test_audit_requires_declared_group_for_real_trajectories() -> None:
    train = generate_synthetic_dataset(2, seed=1, id_prefix="train")
    valid = generate_synthetic_dataset(2, seed=2, id_prefix="valid")
    test = generate_synthetic_dataset(2, seed=3, id_prefix="test")
    for trajectory in train + valid + test:
        trajectory.metadata = {"synthetic": False}
    with pytest.raises(ValueError, match="metadata.split_group"):
        audit_splits(train, valid, test)


def _trajectory(example_id: str, failure_step: int | None) -> TrajectoryExample:
    steps = [
        StepRecord(
            step_id=index,
            observation="",
            action=f"action-{index}",
            tool_name="tool",
            tool_args="{}",
            tool_output="",
        )
        for index in range(5)
    ]
    return TrajectoryExample(
        example_id=example_id,
        benchmark="unit",
        task_family="unit",
        steps=steps,
        solved=failure_step is None,
        failure_step=failure_step,
        irrecoverable_step=failure_step,
        metadata={"synthetic": True},
    )


def test_policy_metrics_distinguish_any_prior_and_horizon_timely_warning() -> None:
    failed = _trajectory("failed", failure_step=4)
    control = _trajectory("control", failure_step=None)

    def scorer(trajectory: TrajectoryExample, index: int) -> float:
        if trajectory.example_id == "control":
            return 0.9
        # The alert at 0 is a valid early warning but outside H=2; the alert
        # at 3 is horizon-timely for an event at 4.
        return 0.9 if index in {0, 3} else 0.1

    metrics = _policy_metrics([failed, control], scorer, "failure", horizon=2, threshold=0.5)
    assert metrics["any_prior_warning_recall"] == 1.0
    assert metrics["timely_event_recall"] == 1.0
    assert metrics["mean_lead_actions"] == 4.0
    assert metrics["mean_timely_lead_actions"] == 1.0
    assert metrics["false_alert_rate"] == 1.0


def test_policy_metrics_do_not_count_early_only_alert_as_horizon_timely() -> None:
    failed = _trajectory("failed", failure_step=4)
    metrics = _policy_metrics(
        [failed],
        lambda _trajectory, index: 0.9 if index == 0 else 0.1,
        "failure",
        horizon=2,
        threshold=0.5,
    )
    assert metrics["any_prior_warning_recall"] == 1.0
    assert metrics["timely_event_recall"] == 0.0