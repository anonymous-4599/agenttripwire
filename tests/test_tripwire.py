from pathlib import Path

from agenttripwire.data.synthetic import generate_synthetic_dataset
from agenttripwire.models.tripwire import TripwireConfig, TripwireForecaster


def test_tripwire_trains_calibrates_and_roundtrips(tmp_path: Path) -> None:
    dataset = generate_synthetic_dataset(18, seed=11)
    model = TripwireForecaster(
        TripwireConfig(epochs=2, hidden_dim=8, seed=5, max_negative_prefixes_per_trajectory=2)
    )
    losses = model.fit(dataset[:12])
    model.calibrate(dataset[12:])
    assert len(losses) == 2
    prediction = model.predict(dataset[0], 0)
    assert prediction.recommendation in {"continue", "invoke_repair_or_verify", "stop_and_escalate"}
    output = tmp_path / "tripwire.json"
    model.save(output)
    restored = TripwireForecaster.load(output)
    assert restored.config.max_negative_prefixes_per_trajectory == 2
    assert restored.predict(dataset[0], 0).failure_risk == prediction.failure_risk


def test_targets_use_the_upcoming_action_not_post_event_steps() -> None:
    example = next(item for item in generate_synthetic_dataset(20, seed=17) if item.failure_step is not None)
    event = example.failure_step
    assert event is not None
    assert TripwireForecaster.target_at(example, event, 1, "failure") == 1.0
    assert TripwireForecaster.target_at(example, event + 1, 1, "failure") == 0.0
    assert list(TripwireForecaster.decision_indices(example, "failure"))[-1] == event
