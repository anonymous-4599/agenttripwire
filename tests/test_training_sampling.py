from __future__ import annotations

from agenttripwire.models.baselines import LinearPrefixBaseline
from agenttripwire.models.tripwire import TripwireConfig, TripwireForecaster
from agenttripwire.schema import StepRecord, TrajectoryExample


def _long_failure_trajectory() -> TrajectoryExample:
    return TrajectoryExample(
        example_id="long-trajectory",
        benchmark="unit",
        task_family="unit",
        steps=[
            StepRecord(
                step_id=index,
                observation=f"observation-{index}",
                action=f"action-{index}",
                tool_name="tool",
                tool_args="{}",
                tool_output="ok",
                progress_delta=0.1,
            )
            for index in range(40)
        ],
        solved=False,
        failure_step=33,
        metadata={"synthetic": True},
    )


def test_training_sampler_is_deterministic_and_retains_every_positive_prefix() -> None:
    trajectory = _long_failure_trajectory()
    horizons = (1, 3, 5)
    selected_once = TripwireForecaster.training_decision_indices(
        trajectory,
        "failure",
        horizons,
        max_negative_prefixes_per_trajectory=3,
        seed=19,
    )
    selected_twice = TripwireForecaster.training_decision_indices(
        trajectory,
        "failure",
        horizons,
        max_negative_prefixes_per_trajectory=3,
        seed=19,
    )
    all_positive = {
        index
        for index in TripwireForecaster.decision_indices(trajectory, "failure")
        if any(TripwireForecaster.target_at(trajectory, index, horizon, "failure") > 0.0 for horizon in horizons)
    }

    assert selected_once == selected_twice
    assert all_positive.issubset(selected_once)
    assert len(set(selected_once) - all_positive) == 3
    assert selected_once == tuple(sorted(selected_once))


def test_training_sampler_keeps_all_prefixes_when_the_cap_is_not_reached() -> None:
    trajectory = _long_failure_trajectory()
    selected = TripwireForecaster.training_decision_indices(
        trajectory,
        "failure",
        (1, 3, 5),
        max_negative_prefixes_per_trajectory=100,
        seed=19,
    )
    assert selected == tuple(TripwireForecaster.decision_indices(trajectory, "failure"))

def test_learned_models_extract_each_sampled_training_prefix_once(monkeypatch) -> None:
    """Feature extraction is independent of the number of optimisation epochs."""
    trajectory = _long_failure_trajectory()
    sampled = TripwireForecaster.training_decision_indices(
        trajectory,
        "failure",
        (1,),
        max_negative_prefixes_per_trajectory=2,
        seed=7,
    )

    import agenttripwire.models.baselines as baselines_module
    import agenttripwire.models.tripwire as tripwire_module

    tripwire_calls = 0
    original_tripwire_extract = tripwire_module.extract_features

    def counted_tripwire_extract(*args, **kwargs):
        nonlocal tripwire_calls
        tripwire_calls += 1
        return original_tripwire_extract(*args, **kwargs)

    monkeypatch.setattr(tripwire_module, "extract_features", counted_tripwire_extract)
    TripwireForecaster(
        TripwireConfig(
            horizons=(1,),
            targets=("failure",),
            epochs=4,
            hidden_dim=4,
            seed=7,
            max_negative_prefixes_per_trajectory=2,
        )
    ).fit([trajectory])
    assert tripwire_calls == len(sampled)

    linear_calls = 0
    original_linear_extract = baselines_module.extract_features

    def counted_linear_extract(*args, **kwargs):
        nonlocal linear_calls
        linear_calls += 1
        return original_linear_extract(*args, **kwargs)

    monkeypatch.setattr(baselines_module, "extract_features", counted_linear_extract)
    LinearPrefixBaseline(
        epochs=4,
        seed=7,
        max_negative_prefixes_per_trajectory=2,
    ).fit([trajectory], horizons=(1,), targets=("failure",))
    assert linear_calls == len(sampled)