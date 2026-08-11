from __future__ import annotations

import math
import random
from dataclasses import dataclass, field

from agenttripwire.features import FEATURE_NAMES, extract_features
from agenttripwire.models.tripwire import DEFAULT_TARGETS, TripwireForecaster, normalize_targets
from agenttripwire.schema import TrajectoryExample


def _sigmoid(value: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(min(value, 30.0), -30.0)))


@dataclass(slots=True)
class HeuristicBaseline:
    """Pre-specified, prefix-only rule; it has no fitted parameters.

    The terminal-outcome target deliberately uses the generic observable-risk
    signals. No target label is transformed into a heuristic feature.
    """

    window: int = 6

    def score(self, trajectory: TrajectoryExample, decision_index: int, target: str = "failure") -> float:
        # Validate the requested target without deriving any labels.
        TripwireForecaster.event_step(trajectory, target)
        features = extract_features(trajectory, decision_index, window=self.window)
        raw = (
            0.65 * features["recent_invalid_actions"]
            + 0.55 * features["recent_tool_errors"]
            + 0.25 * (features["repeated_action_count"] + features["repeated_tool_count"])
            + 0.18 * features["no_progress_streak"]
            + 0.45 * max(features["confidence_drop"], 0.0)
            + 0.20 * features["side_effect_mean"]
        )
        if target == "irrecoverable":
            raw += 0.8 * features["recent_irrecoverable_errors"] + 0.35 * features["irrecoverable_error_ratio"]
        return _sigmoid(raw - 1.0)


@dataclass(slots=True)
class EmpiricalPriorBaseline:
    rates: dict[str, dict[int, float]] = field(default_factory=lambda: {target: {} for target in DEFAULT_TARGETS})

    def fit(
        self,
        trajectories: list[TrajectoryExample],
        horizons: tuple[int, ...],
        targets: tuple[str, ...] = DEFAULT_TARGETS,
    ) -> "EmpiricalPriorBaseline":
        targets = normalize_targets(targets)
        self.rates = {target: {} for target in targets}
        for target in targets:
            for horizon in horizons:
                labels = [
                    TripwireForecaster.target_at(trajectory, index, horizon, target)
                    for trajectory in trajectories
                    for index in TripwireForecaster.decision_indices(trajectory, target)
                ]
                self.rates[target][horizon] = sum(labels) / max(len(labels), 1)
        return self

    def score(self, trajectory: TrajectoryExample, decision_index: int, horizon: int, target: str) -> float:
        return self.rates[target][horizon]


@dataclass(slots=True)
class LinearPrefixBaseline:
    """Regularized logistic comparator under exactly the same prefix-only inputs."""

    learning_rate: float = 0.03
    epochs: int = 25
    l2: float = 1e-3
    seed: int = 101
    # Match TripwireConfig's training-only cap. Experiments that use the
    # same seed/cap therefore train both learned models on the same prefixes.
    max_negative_prefixes_per_trajectory: int | None = 12
    window: int = 6
    means: list[float] = field(default_factory=list)
    stds: list[float] = field(default_factory=list)
    parameters: dict[str, dict[int, tuple[list[float], float]]] = field(default_factory=lambda: {target: {} for target in DEFAULT_TARGETS})

    def _raw(self, trajectory: TrajectoryExample, decision_index: int) -> list[float]:
        features = extract_features(trajectory, decision_index, window=self.window)
        return [features[name] for name in FEATURE_NAMES]

    def _values(self, trajectory: TrajectoryExample, decision_index: int) -> list[float]:
        return self._normalised_values_from_raw(self._raw(trajectory, decision_index))

    def _normalised_values_from_raw(self, raw: list[float]) -> list[float]:
        return [(value - mean) / std for value, mean, std in zip(raw, self.means, self.stds)]

    def fit(
        self,
        trajectories: list[TrajectoryExample],
        horizons: tuple[int, ...],
        targets: tuple[str, ...] = DEFAULT_TARGETS,
    ) -> "LinearPrefixBaseline":
        if not trajectories:
            raise ValueError("cannot fit with an empty training set")
        targets = normalize_targets(targets)
        if self.max_negative_prefixes_per_trajectory is not None and self.max_negative_prefixes_per_trajectory < 0:
            raise ValueError("max_negative_prefixes_per_trajectory must be non-negative or None")
        sampled_indices = {
            (trajectory_position, target): TripwireForecaster.training_decision_indices(
                trajectory,
                target,
                horizons,
                self.max_negative_prefixes_per_trajectory,
                self.seed,
            )
            for trajectory_position, trajectory in enumerate(trajectories)
            for target in targets
        }
        raw_by_prefix = {
            (trajectory_position, decision_index): self._raw(trajectory, decision_index)
            for trajectory_position, trajectory in enumerate(trajectories)
            for decision_index in {
                sampled_index
                for target in targets
                for sampled_index in sampled_indices[(trajectory_position, target)]
            }
        }
        raw_examples = list(raw_by_prefix.values())
        self.means = [sum(row[index] for row in raw_examples) / max(len(raw_examples), 1) for index in range(len(FEATURE_NAMES))]
        self.stds = [
            max(math.sqrt(sum((row[index] - mean) ** 2 for row in raw_examples) / max(len(raw_examples), 1)), 1e-8)
            for index, mean in enumerate(self.means)
        ]
        cached_values = {key: self._normalised_values_from_raw(raw) for key, raw in raw_by_prefix.items()}
        self.parameters = {target: {} for target in targets}
        rng = random.Random(self.seed)
        for target in targets:
            examples = [
                (
                    cached_values[(trajectory_position, decision_index)],
                    tuple(TripwireForecaster.target_at(trajectory, decision_index, horizon, target) for horizon in horizons),
                )
                for trajectory_position, trajectory in enumerate(trajectories)
                for decision_index in sampled_indices[(trajectory_position, target)]
            ]
            for horizon_position, horizon in enumerate(horizons):
                weights = [rng.uniform(-0.01, 0.01) for _ in FEATURE_NAMES]
                bias = 0.0
                for _ in range(self.epochs):
                    rng.shuffle(examples)
                    for values, labels in examples:
                        label = labels[horizon_position]
                        probability = _sigmoid(bias + sum(weight * value for weight, value in zip(weights, values)))
                        error = probability - label
                        for index, value in enumerate(values):
                            weights[index] -= self.learning_rate * (error * value + self.l2 * weights[index])
                        bias -= self.learning_rate * error
                self.parameters[target][horizon] = (weights, bias)
        return self

    def score(self, trajectory: TrajectoryExample, decision_index: int, horizon: int, target: str) -> float:
        weights, bias = self.parameters[target][horizon]
        return _sigmoid(bias + sum(weight * value for weight, value in zip(weights, self._values(trajectory, decision_index))))