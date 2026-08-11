from __future__ import annotations

import hashlib
import json
import math
import random
from builtins import enumerate as _enumerate, range as _range, zip as _zip
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

from agenttripwire.features import FEATURE_NAMES, extract_features
from agenttripwire.schema import TrajectoryExample


VALID_TARGETS = ("failure", "irrecoverable", "terminal_outcome")
DEFAULT_TARGETS = ("failure", "irrecoverable")


def normalize_targets(targets: Iterable[str]) -> tuple[str, ...]:
    """Validate an ordered, non-empty set of explicitly labelled targets."""
    normalized = tuple(str(target).strip() for target in targets)
    if not normalized:
        raise ValueError("provide at least one forecast target")
    unknown = tuple(target for target in normalized if target not in VALID_TARGETS)
    if unknown:
        raise ValueError(f"unsupported target(s): {', '.join(unknown)}; supported targets are {', '.join(VALID_TARGETS)}")
    if len(set(normalized)) != len(normalized):
        raise ValueError(f"duplicate forecast targets: {normalized}")
    return normalized


def _sigmoid(value: float) -> float:
    if value >= 0:
        z = math.exp(-value)
        return 1.0 / (1.0 + z)
    z = math.exp(value)
    return z / (1.0 + z)


@dataclass(slots=True)
class MLPRiskHead:
    input_dim: int
    hidden_dim: int = 24
    seed: int = 0
    weights1: list[list[float]] = field(default_factory=list)
    bias1: list[float] = field(default_factory=list)
    weights2: list[float] = field(default_factory=list)
    # A direct linear skip path preserves strong monotone structured signals
    # while the hidden layer learns nonlinear corrections.
    skip_weights: list[float] = field(default_factory=list)
    bias2: float = 0.0

    def __post_init__(self) -> None:
        if not self.weights1:
            rng = random.Random(self.seed)
            scale1 = 1.0 / math.sqrt(max(self.input_dim, 1))
            self.weights1 = [[rng.uniform(-scale1, scale1) for _ in _range(self.hidden_dim)] for _ in _range(self.input_dim)]
            self.bias1 = [0.0] * self.hidden_dim
            self.weights2 = [rng.uniform(-0.1, 0.1) for _ in _range(self.hidden_dim)]
        if not self.skip_weights:
            self.skip_weights = [0.0] * self.input_dim

    def _forward(self, values: list[float]) -> tuple[list[float], float]:
        if len(values) != self.input_dim:
            raise ValueError(f"feature dimension {len(values)} does not match head dimension {self.input_dim}")
        hidden: list[float] = []
        for hidden_index, bias in _enumerate(self.bias1):
            total = bias
            for value, weight_row in _zip(values, self.weights1):
                total += value * weight_row[hidden_index]
            hidden.append(math.tanh(total))
        direct = sum(value * weight for value, weight in _zip(values, self.skip_weights))
        return hidden, _sigmoid(self.bias2 + direct + sum(value * weight for value, weight in _zip(hidden, self.weights2)))

    def predict_proba(self, values: list[float]) -> float:
        return self._forward(values)[1]

    def update(self, values: list[float], target: float, learning_rate: float, l2: float) -> float:
        hidden, output = self._forward(values)
        loss = -(target * math.log(max(output, 1e-12)) + (1.0 - target) * math.log(max(1.0 - output, 1e-12)))
        # BCE with a sigmoid link: dL/dlogit = p - y.
        delta_output = output - target
        delta_hidden = [delta_output * self.weights2[j] * (1.0 - hidden[j] ** 2) for j in _range(self.hidden_dim)]
        for hidden_index in _range(self.hidden_dim):
            self.weights2[hidden_index] -= learning_rate * (delta_output * hidden[hidden_index] + l2 * self.weights2[hidden_index])
            self.bias1[hidden_index] -= learning_rate * delta_hidden[hidden_index]
            for value, weight_row in _zip(values, self.weights1):
                weight_row[hidden_index] -= learning_rate * (delta_hidden[hidden_index] * value + l2 * weight_row[hidden_index])
        for value_index, value in _enumerate(values):
            self.skip_weights[value_index] -= learning_rate * (delta_output * value + l2 * self.skip_weights[value_index])
        self.bias2 -= learning_rate * delta_output
        return loss


@dataclass(slots=True)
class TripwireConfig:
    horizons: tuple[int, ...] = (1, 3, 5)
    targets: tuple[str, ...] = DEFAULT_TARGETS
    learning_rate: float = 0.03
    epochs: int = 30
    l2: float = 1e-3
    # Selected on the held-out synthetic validation partition before the final
    # test evaluation; see docs/model_selection.md.  This remains a fixed
    # configuration for every reported seed and benchmark.
    window: int = 6
    hidden_dim: int = 24
    feature_mask: tuple[str, ...] = ()
    # Long real-agent trajectories can contain hundreds of unequivocally
    # negative early prefixes. Retain every positive prefix and sample at
    # most this many negatives per trajectory/target during training. The
    # default is larger than every current synthetic trajectory.
    max_negative_prefixes_per_trajectory: int | None = 12
    seed: int = 13

    def __post_init__(self) -> None:
        self.horizons = tuple(int(horizon) for horizon in self.horizons)
        if not self.horizons or any(horizon <= 0 for horizon in self.horizons):
            raise ValueError("horizons must contain positive integers")
        if len(set(self.horizons)) != len(self.horizons):
            raise ValueError(f"duplicate horizons: {self.horizons}")
        self.targets = normalize_targets(self.targets)
        self.feature_mask = tuple(self.feature_mask)
        if self.max_negative_prefixes_per_trajectory is not None:
            self.max_negative_prefixes_per_trajectory = int(self.max_negative_prefixes_per_trajectory)
            if self.max_negative_prefixes_per_trajectory < 0:
                raise ValueError("max_negative_prefixes_per_trajectory must be non-negative or None")


@dataclass(slots=True)
class TripwirePrediction:
    failure_risk: dict[int, float]
    irrecoverable_risk: dict[int, float]
    recommendation: str
    terminal_outcome_risk: dict[int, float] = field(default_factory=dict)


class TripwireForecaster:
    """A prefix-only multi-horizon forecaster with explicit leakage guards.

    At decision index t, the model sees only steps [0, t) and scores the action
    at t and the following horizon-1 actions. Event labels are never used as
    features and no model is fitted on the validation partition.  Each target
    must have an explicitly supplied event step; missing values remain controls
    and are never inferred from another target or from ``solved``.
    """

    _TARGET_SEED_OFFSETS = {"failure": 0, "irrecoverable": 1000, "terminal_outcome": 2000}

    def __init__(self, config: TripwireConfig | None = None) -> None:
        self.config = config or TripwireConfig()
        active_dim = len(self._active_feature_names())
        self.heads: dict[str, dict[int, MLPRiskHead]] = {
            target: {
                horizon: MLPRiskHead(active_dim, self.config.hidden_dim, self.config.seed + self._TARGET_SEED_OFFSETS[target] + horizon)
                for horizon in self.config.horizons
            }
            for target in self.config.targets
        }
        # Keep these aliases for callers and model files written before generic
        # targets were added. They are views into ``self.heads`` rather than
        # independently trained model components.
        self.failure_heads = self.heads.get("failure", {})
        self.irrecoverable_heads = self.heads.get("irrecoverable", {})
        self.terminal_outcome_heads = self.heads.get("terminal_outcome", {})
        self.feature_means: dict[str, float] = {}
        self.feature_stds: dict[str, float] = {}
        self.calibration: dict[str, dict[int, tuple[float, float]]] = {target: {} for target in self.config.targets}

    def _active_feature_names(self) -> tuple[str, ...]:
        return tuple(name for name in FEATURE_NAMES if name not in self.config.feature_mask)

    @staticmethod
    def event_step(trajectory: TrajectoryExample, target: str) -> int | None:
        if target == "failure":
            return trajectory.failure_step
        if target == "irrecoverable":
            return trajectory.irrecoverable_step
        if target == "terminal_outcome":
            return trajectory.terminal_outcome_step
        raise ValueError(f"unsupported target {target!r}; supported targets are {', '.join(VALID_TARGETS)}")

    def _require_configured_target(self, target: str) -> None:
        if target not in self.config.targets:
            raise ValueError(f"target {target!r} was not configured for this model; configured targets are {', '.join(self.config.targets)}")

    @classmethod
    def decision_indices(cls, trajectory: TrajectoryExample, target: str) -> range:
        event = cls.event_step(trajectory, target)
        # Do not learn from, or evaluate after, a terminal event of that type.
        stop = min(len(trajectory.steps), event + 1) if event is not None else len(trajectory.steps)
        return _range(stop)

    @classmethod
    def target_at(cls, trajectory: TrajectoryExample, decision_index: int, horizon: int, target: str) -> float:
        if horizon <= 0:
            raise ValueError("horizon must be positive")
        event = cls.event_step(trajectory, target)
        return float(event is not None and decision_index <= event < decision_index + horizon)

    @classmethod
    def training_decision_indices(
        cls,
        trajectory: TrajectoryExample,
        target: str,
        horizons: Iterable[int],
        max_negative_prefixes_per_trajectory: int | None,
        seed: int,
    ) -> tuple[int, ...]:
        """Return deterministic, target-specific training prefixes.

        Every prefix positive for at least one configured horizon is retained.
        Only all-negative prefixes are capped independently for each
        trajectory/target. The sampling seed includes a stable trajectory ID,
        so reordering the dataset cannot change its selected prefixes.
        """
        selected_horizons = tuple(int(horizon) for horizon in horizons)
        if not selected_horizons or any(horizon <= 0 for horizon in selected_horizons):
            raise ValueError("horizons must contain positive integers")
        if max_negative_prefixes_per_trajectory is not None and max_negative_prefixes_per_trajectory < 0:
            raise ValueError("max_negative_prefixes_per_trajectory must be non-negative or None")

        legal_indices = tuple(cls.decision_indices(trajectory, target))
        positive_indices = [
            decision_index
            for decision_index in legal_indices
            if any(cls.target_at(trajectory, decision_index, horizon, target) > 0.0 for horizon in selected_horizons)
        ]
        positive_set = set(positive_indices)
        negative_indices = [decision_index for decision_index in legal_indices if decision_index not in positive_set]
        if max_negative_prefixes_per_trajectory is None or len(negative_indices) <= max_negative_prefixes_per_trajectory:
            sampled_negatives = negative_indices
        else:
            seed_bytes = f"{seed}\x1f{target}\x1f{trajectory.example_id}".encode("utf-8")
            sampling_seed = int.from_bytes(hashlib.sha256(seed_bytes).digest()[:16], byteorder="big")
            sampled_negatives = random.Random(sampling_seed).sample(negative_indices, max_negative_prefixes_per_trajectory)
        return tuple(sorted((*positive_indices, *sampled_negatives)))

    def _raw_features(self, trajectory: TrajectoryExample, decision_index: int) -> dict[str, float]:
        return extract_features(trajectory, decision_index, window=self.config.window)

    def _prepare_feature_stats(
        self,
        trajectories: list[TrajectoryExample],
        prefixes_by_trajectory: dict[int, set[int]] | None = None,
    ) -> dict[tuple[int, int], dict[str, float]]:
        """Fit normalisation on training prefixes and cache their raw features.

        ``fit`` passes its deterministically sampled prefix set, retaining all
        positives while limiting only negative prefixes. The optional fallback
        keeps the earlier all-legal-prefix behaviour for private callers.
        """
        names = self._active_feature_names()
        values_by_name = {name: [] for name in names}
        raw_features: dict[tuple[int, int], dict[str, float]] = {}
        for trajectory_position, trajectory in _enumerate(trajectories):
            if prefixes_by_trajectory is None:
                decision_indices = {
                    decision_index
                    for target in self.config.targets
                    for decision_index in self.decision_indices(trajectory, target)
                }
            else:
                decision_indices = prefixes_by_trajectory.get(trajectory_position, set())
            for decision_index in sorted(decision_indices):
                features = self._raw_features(trajectory, decision_index)
                raw_features[(trajectory_position, decision_index)] = features
                for name in names:
                    values_by_name[name].append(features[name])
        for name, values in values_by_name.items():
            mean = sum(values) / max(len(values), 1)
            variance = sum((value - mean) ** 2 for value in values) / max(len(values), 1)
            self.feature_means[name] = mean
            self.feature_stds[name] = max(math.sqrt(variance), 1e-8)
        return raw_features

    def _normalised_values_from_raw_features(self, features: dict[str, float]) -> list[float]:
        return [(features[name] - self.feature_means[name]) / self.feature_stds[name] for name in self._active_feature_names()]

    def _values(self, trajectory: TrajectoryExample, decision_index: int) -> list[float]:
        return self._normalised_values_from_raw_features(self._raw_features(trajectory, decision_index))

    def fit(self, trajectories: list[TrajectoryExample]) -> list[float]:
        if not trajectories:
            raise ValueError("cannot fit with an empty training set")
        sampled_indices = {
            (trajectory_position, target): self.training_decision_indices(
                trajectory,
                target,
                self.config.horizons,
                self.config.max_negative_prefixes_per_trajectory,
                self.config.seed,
            )
            for trajectory_position, trajectory in _enumerate(trajectories)
            for target in self.config.targets
        }
        prefixes_by_trajectory = {
            trajectory_position: {
                decision_index
                for target in self.config.targets
                for decision_index in sampled_indices[(trajectory_position, target)]
            }
            for trajectory_position in _range(len(trajectories))
        }
        raw_features = self._prepare_feature_stats(trajectories, prefixes_by_trajectory)
        cached_values = {
            key: self._normalised_values_from_raw_features(features)
            for key, features in raw_features.items()
        }
        rng = random.Random(self.config.seed)
        examples = [
            (
                cached_values[(trajectory_position, decision_index)],
                tuple(self.target_at(trajectory, decision_index, horizon, target) for horizon in self.config.horizons),
                target,
            )
            for trajectory_position, trajectory in _enumerate(trajectories)
            for target in self.config.targets
            for decision_index in sampled_indices[(trajectory_position, target)]
        ]
        losses: list[float] = []
        for _ in _range(self.config.epochs):
            rng.shuffle(examples)
            epoch_loss = 0.0
            for values, labels, target in examples:
                for horizon, label in _zip(self.config.horizons, labels):
                    epoch_loss += self.heads[target][horizon].update(values, label, self.config.learning_rate, self.config.l2)
            losses.append(epoch_loss / max(len(examples) * len(self.config.horizons), 1))
        return losses

    def _raw_probability(self, trajectory: TrajectoryExample, decision_index: int, horizon: int, target: str) -> float:
        self._require_configured_target(target)
        if horizon not in self.heads[target]:
            raise ValueError(f"horizon {horizon} was not configured for this model")
        values = self._values(trajectory, decision_index)
        return self.heads[target][horizon].predict_proba(values)

    def _calibrated_probability(self, trajectory: TrajectoryExample, decision_index: int, horizon: int, target: str) -> float:
        raw = self._raw_probability(trajectory, decision_index, horizon, target)
        logit = math.log(max(raw, 1e-12) / max(1.0 - raw, 1e-12))
        temperature, bias = self.calibration[target].get(horizon, (1.0, 0.0))
        return _sigmoid((logit + bias) / temperature)

    def _constrained_probabilities(self, trajectory: TrajectoryExample, decision_index: int) -> dict[str, dict[int, float]]:
        """Project calibrated risks onto the declared logical constraints.

        The event-within-H probability cannot decline as H grows. Projection is
        deliberately post-calibration so calibrators remain fitted only on
        validation data. Targets that mark distinct onset times (for example,
        failure and irrecoverability) are intentionally not cross-clamped.
        """
        constrained: dict[str, dict[int, float]] = {}
        ordered_horizons = tuple(sorted(self.config.horizons))
        for target in self.config.targets:
            running = 0.0
            constrained[target] = {}
            for horizon in ordered_horizons:
                running = max(running, self._calibrated_probability(trajectory, decision_index, horizon, target))
                constrained[target][horizon] = running

        return constrained

    def probability(self, trajectory: TrajectoryExample, decision_index: int, horizon: int, target: str) -> float:
        self._require_configured_target(target)
        if horizon not in self.heads[target]:
            raise ValueError(f"horizon {horizon} was not configured for this model")
        return self._constrained_probabilities(trajectory, decision_index)[target][horizon]

    def predict(self, trajectory: TrajectoryExample, decision_index: int) -> TripwirePrediction:
        risks = self._constrained_probabilities(trajectory, decision_index)
        failure_risk = risks.get("failure", {})
        irrecoverable_risk = risks.get("irrecoverable", {})
        terminal_outcome_risk = risks.get("terminal_outcome", {})
        if max(irrecoverable_risk.values(), default=0.0) >= 0.6:
            recommendation = "stop_and_escalate"
        elif max(failure_risk.values(), default=0.0) >= 0.5 or max(terminal_outcome_risk.values(), default=0.0) >= 0.5:
            recommendation = "invoke_repair_or_verify"
        else:
            recommendation = "continue"
        return TripwirePrediction(
            failure_risk=failure_risk,
            irrecoverable_risk=irrecoverable_risk,
            recommendation=recommendation,
            terminal_outcome_risk=terminal_outcome_risk,
        )

    def calibrate(self, validation_trajectories: list[TrajectoryExample]) -> None:
        """Fit independent temperature/bias calibrators only on validation data.

        Raw logits and labels are cached once per target/horizon before the
        small temperature/bias grid is searched. This changes neither the
        candidate grid nor the selected calibrator; it avoids recomputing the
        identical MLP forward pass 42 times per validation prefix.
        """
        if not validation_trajectories:
            return
        for target in self.config.targets:
            # Feature extraction can involve observable tool text. Cache the
            # normalized prefix vector once, then reuse it for every horizon's
            # independent head and calibration grid.
            validation_prefixes = [
                (trajectory, decision_index, self._values(trajectory, decision_index))
                for trajectory in validation_trajectories
                for decision_index in self.decision_indices(trajectory, target)
            ]
            for horizon in self.config.horizons:
                validation_logits_and_labels = [
                    (
                        math.log(max(raw, 1e-12) / max(1.0 - raw, 1e-12)),
                        self.target_at(trajectory, decision_index, horizon, target),
                    )
                    for trajectory, decision_index, values in validation_prefixes
                    for raw in (self.heads[target][horizon].predict_proba(values),)
                ]
                best: tuple[float, float, float] | None = None
                for temperature in (0.5, 0.75, 1.0, 1.25, 1.5, 2.0):
                    for bias in (-0.75, -0.5, -0.25, 0.0, 0.25, 0.5, 0.75):
                        loss = 0.0
                        for logit, label in validation_logits_and_labels:
                            probability = _sigmoid((logit + bias) / temperature)
                            loss -= label * math.log(max(probability, 1e-12)) + (1.0 - label) * math.log(max(1.0 - probability, 1e-12))
                        candidate = (loss / max(len(validation_logits_and_labels), 1), temperature, bias)
                        if best is None or candidate[0] < best[0]:
                            best = candidate
                assert best is not None
                self.calibration[target][horizon] = (best[1], best[2])

    def save(self, path: str | Path) -> None:
        def serialise(heads: dict[int, MLPRiskHead]) -> dict[str, dict[str, object]]:
            return {
                str(horizon): {
                    "input_dim": head.input_dim,
                    "hidden_dim": head.hidden_dim,
                    "seed": head.seed,
                    "weights1": head.weights1,
                    "bias1": head.bias1,
                    "weights2": head.weights2,
                    "skip_weights": head.skip_weights,
                    "bias2": head.bias2,
                }
                for horizon, head in heads.items()
            }

        config_payload = {
            "horizons": list(self.config.horizons),
            "targets": list(self.config.targets),
            "learning_rate": self.config.learning_rate,
            "epochs": self.config.epochs,
            "l2": self.config.l2,
            "window": self.config.window,
            "hidden_dim": self.config.hidden_dim,
            "feature_mask": list(self.config.feature_mask),
            "max_negative_prefixes_per_trajectory": self.config.max_negative_prefixes_per_trajectory,
            "seed": self.config.seed,
        }
        payload = {
            "config": config_payload,
            "heads": {target: serialise(heads) for target, heads in self.heads.items()},
            # Retain legacy fields to make model artifacts readily inspectable
            # and to keep old downstream readers working for default models.
            "failure_heads": serialise(self.failure_heads),
            "irrecoverable_heads": serialise(self.irrecoverable_heads),
            "terminal_outcome_heads": serialise(self.terminal_outcome_heads),
            "feature_means": self.feature_means,
            "feature_stds": self.feature_stds,
            "calibration": {
                target: {str(horizon): list(parameters) for horizon, parameters in values.items()}
                for target, values in self.calibration.items()
            },
        }
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "TripwireForecaster":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        saved_config = dict(payload["config"])
        config = TripwireConfig(
            **{
                **saved_config,
                "horizons": tuple(saved_config["horizons"]),
                "targets": tuple(saved_config.get("targets", DEFAULT_TARGETS)),
                "feature_mask": tuple(saved_config.get("feature_mask", ())),
            }
        )
        model = cls(config)
        serialised_by_target = payload.get("heads")
        if serialised_by_target is None:
            # Version <= 2.1 stored the two original targets at top level.
            serialised_by_target = {
                "failure": payload.get("failure_heads", {}),
                "irrecoverable": payload.get("irrecoverable_heads", {}),
            }
        for target in config.targets:
            if target not in serialised_by_target:
                raise ValueError(f"model artifact is missing heads for configured target {target!r}")
            destination = model.heads[target]
            for horizon, parameters in serialised_by_target[target].items():
                head = MLPRiskHead(int(parameters["input_dim"]), int(parameters["hidden_dim"]), int(parameters.get("seed", 0)))
                head.weights1 = [[float(value) for value in row] for row in parameters["weights1"]]
                head.bias1 = [float(value) for value in parameters["bias1"]]
                head.weights2 = [float(value) for value in parameters["weights2"]]
                head.skip_weights = [float(value) for value in parameters.get("skip_weights", [0.0] * head.input_dim)]
                if len(head.skip_weights) != head.input_dim:
                    raise ValueError("model artifact has an invalid skip_weights dimension")
                head.bias2 = float(parameters["bias2"])
                destination[int(horizon)] = head
        model.feature_means = {str(key): float(value) for key, value in payload["feature_means"].items()}
        model.feature_stds = {str(key): float(value) for key, value in payload["feature_stds"].items()}
        model.calibration = {
            target: {int(horizon): (float(values[0]), float(values[1])) for horizon, values in settings.items()}
            for target, settings in payload.get("calibration", {}).items()
            if target in config.targets
        }
        for target in config.targets:
            model.calibration.setdefault(target, {})
        return model