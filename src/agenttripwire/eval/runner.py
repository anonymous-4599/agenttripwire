from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Callable, Mapping

from agenttripwire.data.loaders import load_jsonl
from agenttripwire.eval.bootstrap import group_cluster_bootstrap
from agenttripwire.eval.metrics import classification_metrics
from agenttripwire.models.baselines import EmpiricalPriorBaseline, HeuristicBaseline, LinearPrefixBaseline
from agenttripwire.models.tripwire import DEFAULT_TARGETS, TripwireConfig, TripwireForecaster, normalize_targets
from agenttripwire.schema import TrajectoryExample

# Retain the historical public constant for callers that import it. Studies can
# now choose an explicit subset, including the independently labelled
# ``terminal_outcome`` target.
TARGETS = DEFAULT_TARGETS
METHODS = ("tripwire", "linear_prefix", "heuristic", "empirical_prior")


def _split_group(example: TrajectoryExample) -> str:
    """Return a declared leakage-control group, or an empty string if absent."""
    value = example.metadata.get("split_group")
    return str(value).strip() if value is not None else ""


def _bootstrap_group(example: TrajectoryExample) -> str:
    """Return the held-out resampling unit for one trajectory.

    Real studies must declare ``metadata.split_group`` and are rejected by the
    split audit when they do not. Synthetic fixtures intentionally use one
    independently generated trajectory per group, so their stable example ID
    is the documented fallback.
    """
    declared = _split_group(example)
    if declared:
        return declared
    if bool(example.metadata.get("synthetic", False)):
        return example.example_id
    raise ValueError(
        f"{example.example_id} has no metadata.split_group; grouped held-out "
        "bootstrap is unavailable for this real trajectory"
    )


def audit_splits(train: list[TrajectoryExample], valid: list[TrajectoryExample], test: list[TrajectoryExample]) -> dict[str, object]:
    """Validate labels plus identity and declared-group split separation.

    ``terminal_outcome_step`` is checked only for valid bounds. It has no
    inferred ordering relative to failure or irrecoverability because its
    meaning must come from the source's explicit annotation protocol.
    """
    splits = {"train": train, "valid": valid, "test": test}
    ids = {name: [item.example_id for item in data] for name, data in splits.items()}
    duplicate_ids = {name: len(values) - len(set(values)) for name, values in ids.items()}
    if any(duplicate_ids.values()):
        raise ValueError(f"duplicate example_id within a split: {duplicate_ids}")
    id_sets = {name: set(values) for name, values in ids.items()}
    overlaps = {
        f"{left}_{right}": len(id_sets[left] & id_sets[right])
        for left, right in (("train", "valid"), ("train", "test"), ("valid", "test"))
    }
    if any(overlaps.values()):
        raise ValueError(f"example_id overlap across data splits: {overlaps}")

    group_sets = {
        name: {_split_group(item) for item in data if _split_group(item)}
        for name, data in splits.items()
    }
    group_overlaps = {
        f"{left}_{right}": len(group_sets[left] & group_sets[right])
        for left, right in (("train", "valid"), ("train", "test"), ("valid", "test"))
    }
    if any(group_overlaps.values()):
        raise ValueError(f"split_group overlap across data splits: {group_overlaps}")

    report: dict[str, object] = {
        "split_overlap": overlaps,
        "split_group_overlap": group_overlaps,
        "duplicate_ids": duplicate_ids,
        "splits": {},
        "warnings": [],
    }
    all_synthetic = True
    all_failed = True
    for name, dataset in splits.items():
        if not dataset:
            raise ValueError(f"{name} split is empty")
        for item in dataset:
            if not item.steps:
                raise ValueError(f"{name}/{item.example_id} has no steps")
            if not bool(item.metadata.get("synthetic", False)) and not _split_group(item):
                raise ValueError(
                    f"{name}/{item.example_id} has no metadata.split_group; "
                    "real studies require a declared group for leakage auditing"
                )
            for event_name, event in (
                ("failure_step", item.failure_step),
                ("irrecoverable_step", item.irrecoverable_step),
                ("terminal_outcome_step", item.terminal_outcome_step),
            ):
                if event is not None and (not isinstance(event, int) or event < 0 or event >= len(item.steps)):
                    raise ValueError(f"{name}/{item.example_id} has invalid {event_name}={event}")
            if item.irrecoverable_step is not None and (item.failure_step is None or item.irrecoverable_step < item.failure_step):
                raise ValueError(f"{name}/{item.example_id} has an irrecoverability label inconsistent with failure onset")
            all_synthetic = all_synthetic and bool(item.metadata.get("synthetic", False))
            all_failed = all_failed and item.failure_step is not None
        report["splits"][name] = {
            "trajectories": len(dataset),
            "steps": sum(len(item.steps) for item in dataset),
            "split_groups": len(group_sets[name]),
            "solved_trajectories": sum(item.solved for item in dataset),
            "failure_trajectories": sum(item.failure_step is not None for item in dataset),
            "failure_free_trajectories": sum(item.failure_step is None for item in dataset),
            "irrecoverable_trajectories": sum(item.irrecoverable_step is not None for item in dataset),
            "irrecoverability_free_trajectories": sum(item.irrecoverable_step is None for item in dataset),
            "terminal_outcome_event_trajectories": sum(item.terminal_outcome_step is not None for item in dataset),
            "terminal_outcome_control_trajectories": sum(item.terminal_outcome_step is None for item in dataset),
            "benchmarks": sorted({item.benchmark for item in dataset}),
            "task_families": sorted({item.task_family for item in dataset}),
            "synthetic_trajectories": sum(bool(item.metadata.get("synthetic", False)) for item in dataset),
        }
    if all_synthetic:
        report["warnings"].append("All trajectories are synthetic. These results are a controlled pilot and cannot support real-world generalization claims.")
    if all_failed:
        report["warnings"].append("All trajectories contain a failure event. False-alert rates are not estimable without held-out failure-free control trajectories.")
    return report


def _scores(
    model,
    dataset: list[TrajectoryExample],
    horizon: int,
    target: str,
    method: str,
    *,
    include_groups: bool = False,
) -> tuple[list[int], list[float]] | tuple[list[int], list[float], list[str]]:
    labels: list[int] = []
    scores: list[float] = []
    groups: list[str] = []
    for trajectory in dataset:
        group = _bootstrap_group(trajectory) if include_groups else ""
        for decision_index in TripwireForecaster.decision_indices(trajectory, target):
            labels.append(int(TripwireForecaster.target_at(trajectory, decision_index, horizon, target)))
            if include_groups:
                groups.append(group)
            if method == "tripwire":
                scores.append(model.probability(trajectory, decision_index, horizon, target))
            elif method == "heuristic":
                scores.append(model.score(trajectory, decision_index, target))
            else:
                scores.append(model.score(trajectory, decision_index, horizon, target))
    if include_groups:
        return labels, scores, groups
    return labels, scores


def _policy_metrics(
    dataset: list[TrajectoryExample],
    scorer: Callable[[TrajectoryExample, int], float],
    target: str,
    horizon: int,
    threshold: float,
) -> dict[str, float | None]:
    """Compute operational alerts and explicitly distinguish their timing.

    ``any_prior_warning_recall`` counts a trajectory if any alert occurs no
    later than its event. ``timely_event_recall`` requires an alert at a
    decision index t satisfying t <= event < t + H, i.e., the prediction is
    positive for the horizon it is reported under. The historical utility is
    intentionally based on any prior warning and is used only to select an
    operational threshold on validation data.
    """
    events = 0
    any_prior_warnings = 0
    timely_warnings = 0
    false_alerts = 0
    alert_trajectories = 0
    prior_lead_times: list[float] = []
    timely_lead_times: list[float] = []
    total_utility = 0.0
    no_event_controls = 0
    for trajectory in dataset:
        event = TripwireForecaster.event_step(trajectory, target)
        decision_indices = list(TripwireForecaster.decision_indices(trajectory, target))
        alerts = [index for index in decision_indices if scorer(trajectory, index) >= threshold]
        first_alert = alerts[0] if alerts else None
        if first_alert is not None:
            alert_trajectories += 1
        if event is None:
            no_event_controls += 1
            if first_alert is not None:
                false_alerts += 1
                total_utility -= 0.25  # Explicit low-cost verification/escalation.
            continue

        events += 1
        prior_alerts = [index for index in alerts if index <= event]
        timely_alerts = [index for index in alerts if TripwireForecaster.target_at(trajectory, index, horizon, target)]
        if prior_alerts:
            any_prior_warnings += 1
            prior_lead_times.append(float(event - prior_alerts[0]))
            total_utility += 1.0
        else:
            total_utility -= 1.0  # Missed terminal event under the any-prior-warning policy.
        if timely_alerts:
            timely_warnings += 1
            timely_lead_times.append(float(event - timely_alerts[0]))

    return {
        "threshold": threshold,
        "any_prior_warning_recall": any_prior_warnings / max(events, 1),
        "timely_event_recall": timely_warnings / max(events, 1),
        "false_alert_rate": false_alerts / no_event_controls if no_event_controls else None,
        "false_alert_denominator": float(no_event_controls),
        "alert_rate": alert_trajectories / max(len(dataset), 1),
        "mean_lead_actions": sum(prior_lead_times) / max(len(prior_lead_times), 1),
        "mean_timely_lead_actions": sum(timely_lead_times) / max(len(timely_lead_times), 1),
        "any_prior_warning_utility_per_trajectory": total_utility / max(len(dataset), 1),
    }


def _select_threshold(
    validation: list[TrajectoryExample],
    scorer: Callable[[TrajectoryExample, int], float],
    target: str,
    horizon: int,
) -> float:
    candidates = [round(index / 20, 2) for index in range(1, 20)]
    return max(
        candidates,
        key=lambda threshold: _policy_metrics(validation, scorer, target, horizon, threshold)[
            "any_prior_warning_utility_per_trajectory"
        ],
    )


def _evaluate_method(
    model,
    train,
    valid,
    test,
    horizons: tuple[int, ...],
    target: str,
    method: str,
    *,
    collect_heldout_scores: bool = False,
) -> dict[str, dict[str, float | None]] | tuple[dict[str, dict[str, float | None]], dict[str, dict[str, list[float] | list[int] | list[str]]]]:
    """Evaluate one method and optionally retain aligned held-out score vectors.

    Score vectors are transient: ``run_study`` uses them to form seed-averaged
    test predictions for clustered inference, then removes them before writing
    the public result artifact.
    """
    output: dict[str, dict[str, float | None]] = {}
    heldout_scores: dict[str, dict[str, list[float] | list[int] | list[str]]] = {}
    # Threshold search evaluates the same validation prefixes at 19 candidate
    # thresholds, and policy metrics revisit test prefixes. Cache scores by
    # stable episode ID and decision index. For Tripwire, cache the complete
    # projected multi-horizon vector so H=1/3/5 reuse one set of forward passes.
    tripwire_risk_cache: dict[tuple[str, int], dict[str, dict[int, float]]] = {}
    for horizon in horizons:
        scalar_score_cache: dict[tuple[str, int], float] = {}
        if method == "tripwire":
            def score(trajectory: TrajectoryExample, index: int, h: int = horizon) -> float:
                key = (trajectory.example_id, index)
                if key not in tripwire_risk_cache:
                    tripwire_risk_cache[key] = model._constrained_probabilities(trajectory, index)
                return tripwire_risk_cache[key][target][h]
        elif method == "heuristic":
            def score(trajectory: TrajectoryExample, index: int) -> float:
                key = (trajectory.example_id, index)
                if key not in scalar_score_cache:
                    scalar_score_cache[key] = model.score(trajectory, index, target)
                return scalar_score_cache[key]
        else:
            def score(trajectory: TrajectoryExample, index: int, h: int = horizon) -> float:
                key = (trajectory.example_id, index)
                if key not in scalar_score_cache:
                    scalar_score_cache[key] = model.score(trajectory, index, h, target)
                return scalar_score_cache[key]

        labels: list[int] = []
        scores: list[float] = []
        groups: list[str] = []
        for trajectory in test:
            group = _bootstrap_group(trajectory)
            for decision_index in TripwireForecaster.decision_indices(trajectory, target):
                labels.append(int(TripwireForecaster.target_at(trajectory, decision_index, horizon, target)))
                scores.append(score(trajectory, decision_index))
                groups.append(group)
        threshold = _select_threshold(valid, score, target, horizon)
        horizon_key = f"horizon_{horizon}"
        output[horizon_key] = classification_metrics(labels, scores) | _policy_metrics(test, score, target, horizon, threshold)
        if collect_heldout_scores:
            heldout_scores[horizon_key] = {"labels": labels, "scores": scores, "groups": groups}
    if collect_heldout_scores:
        return output, heldout_scores
    return output


_STUDY_TRAINING_OVERRIDE_NAMES = (
    "epochs",
    "learning_rate",
    "l2",
    "hidden_dim",
    "window",
)
_NEGATIVE_PREFIX_CAP_FIELDS = (
    # The first spelling is the public TripwireConfig API. The fallback keeps
    # this runner usable with a short-lived earlier implementation during an
    # artifact migration.
    "max_negative_prefixes_per_trajectory",
    "max_negative_prefixes",
)


def _study_training_overrides(
    *,
    epochs: int | None,
    learning_rate: float | None,
    l2: float | None,
    hidden_dim: int | None,
    window: int | None,
    max_negative_prefixes: int | None,
) -> dict[str, int | float | None]:
    """Validate and retain only explicit study-time configuration choices.

    ``None`` means "use TripwireConfig's normal default". Keeping these
    choices separate from model construction avoids a second, drifting set of
    defaults in the study runner and makes a tuned run auditable.
    """
    overrides: dict[str, int | float | None] = {
        "epochs": epochs,
        "learning_rate": learning_rate,
        "l2": l2,
        "hidden_dim": hidden_dim,
        "window": window,
        "max_negative_prefixes": max_negative_prefixes,
    }
    positive_ints = ("epochs", "hidden_dim", "window")
    for name in positive_ints:
        value = overrides[name]
        if value is not None and (not isinstance(value, int) or isinstance(value, bool) or value < 1):
            raise ValueError(f"{name} must be a positive integer when supplied")
    for name in ("learning_rate", "l2"):
        value = overrides[name]
        if value is not None and (not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value) or value < 0):
            raise ValueError(f"{name} must be a finite non-negative number when supplied")
    if learning_rate is not None and learning_rate <= 0:
        raise ValueError("learning_rate must be positive when supplied")
    if max_negative_prefixes is not None and (
        not isinstance(max_negative_prefixes, int) or isinstance(max_negative_prefixes, bool) or max_negative_prefixes < 0
    ):
        raise ValueError("max_negative_prefixes must be a non-negative integer when supplied")
    return overrides


def _tripwire_config(
    *,
    horizons: tuple[int, ...],
    targets: tuple[str, ...],
    seed: int,
    overrides: Mapping[str, int | float | None],
    feature_mask: tuple[str, ...] = (),
) -> TripwireConfig:
    """Build one exact forecaster config from the declared study overrides."""
    kwargs: dict[str, object] = {
        "horizons": horizons,
        "targets": targets,
        "feature_mask": feature_mask,
        "seed": seed,
    }
    available_fields = getattr(TripwireConfig, "__dataclass_fields__", {})
    for name in _STUDY_TRAINING_OVERRIDE_NAMES:
        value = overrides[name]
        if value is None:
            continue
        if name not in available_fields:
            raise ValueError(f"TripwireConfig does not support the requested study option: {name}")
        kwargs[name] = value
    cap = overrides["max_negative_prefixes"]
    if cap is not None:
        cap_field = next((name for name in _NEGATIVE_PREFIX_CAP_FIELDS if name in available_fields), None)
        if cap_field is None:
            raise ValueError("TripwireConfig does not support the requested study option: max_negative_prefixes")
        kwargs[cap_field] = cap
    return TripwireConfig(**kwargs)


def _linear_prefix_baseline(
    *, seed: int, overrides: Mapping[str, int | float | None]
) -> LinearPrefixBaseline:
    """Construct the learned comparator with the same prefix-sampling cap.

    Learning rate, epochs, and L2 remain its pre-specified comparator values;
    only the cap is shared so both learned methods see identical sampled
    training-prefix candidates.
    """
    kwargs: dict[str, object] = {"seed": seed}
    if overrides["window"] is not None:
        kwargs["window"] = overrides["window"]
    cap = overrides["max_negative_prefixes"]
    if cap is not None:
        available_fields = getattr(LinearPrefixBaseline, "__dataclass_fields__", {})
        cap_field = next((name for name in _NEGATIVE_PREFIX_CAP_FIELDS if name in available_fields), None)
        if cap_field is None:
            raise ValueError("LinearPrefixBaseline does not support the requested study option: max_negative_prefixes")
        kwargs[cap_field] = cap
    return LinearPrefixBaseline(**kwargs)


def _linear_config_record(model: LinearPrefixBaseline, *, include_seed: bool = True) -> dict[str, object]:
    """Serialize only fixed comparator hyperparameters, never fitted state."""
    names = ("learning_rate", "epochs", "l2", "window", "max_negative_prefixes_per_trajectory", "max_negative_prefixes", "seed")
    return {
        name: getattr(model, name)
        for name in names
        if hasattr(model, name) and (include_seed or name != "seed")
    }


def _config_record(config: TripwireConfig, *, include_seed: bool = True) -> dict[str, object]:
    """Return a JSON-ready record of all fields in a resolved model config."""
    record: dict[str, object] = {}
    for name in getattr(TripwireConfig, "__dataclass_fields__", {}):
        if name == "seed" and not include_seed:
            continue
        value = getattr(config, name)
        record[name] = list(value) if isinstance(value, tuple) else value
    return record


def _ablation_configs(
    seed: int,
    horizons: tuple[int, ...],
    targets: tuple[str, ...],
    training_overrides: Mapping[str, int | float | None],
) -> list[tuple[str, TripwireConfig]]:
    groups = {
        "full": (),
        "no_error_signals": ("recent_invalid_actions", "recent_tool_errors", "recent_retryable_errors", "recent_irrecoverable_errors", "error_streak", "error_frequency", "tool_error_ratio", "irrecoverable_error_ratio", "consistency_mismatch_count"),
        "no_progress_signals": ("progress_mean", "progress_last", "progress_velocity", "progress_negative_count", "no_progress_streak"),
        "no_confidence_signals": ("confidence_mean", "confidence_drop", "confidence_velocity"),
        "no_repetition_signals": ("repeated_action_count", "repeated_tool_count", "tool_switch_count", "plan_drift_count"),
        "no_side_effect_signal": ("side_effect_mean",),
        "no_text_diagnostics": ("recent_text_error_markers", "recent_text_success_markers", "recent_verification_markers", "recent_repair_markers", "recent_action_length_log", "recent_tool_output_length_log", "recent_toolless_actions", "repeated_tool_output_count"),
        "no_text_diagnostics": ("recent_text_error_markers", "recent_text_success_markers", "recent_verification_markers", "recent_repair_markers", "recent_action_length_log", "recent_tool_output_length_log", "recent_toolless_actions", "repeated_tool_output_count"),
    }
    return [
        (
            name,
            _tripwire_config(
                horizons=horizons,
                targets=targets,
                feature_mask=mask,
                seed=seed,
                overrides=training_overrides,
            ),
        )
        for name, mask in groups.items()
    ]


def _single_seed(
    train: list[TrajectoryExample],
    valid: list[TrajectoryExample],
    test: list[TrajectoryExample],
    horizons: tuple[int, ...],
    targets: tuple[str, ...],
    seed: int,
    include_ablations: bool,
    training_overrides: Mapping[str, int | float | None],
) -> dict[str, object]:
    forecaster = TripwireForecaster(
        _tripwire_config(
            horizons=horizons,
            targets=targets,
            seed=seed,
            overrides=training_overrides,
        )
    )
    forecaster.fit(train)
    forecaster.calibrate(valid)
    heuristic = HeuristicBaseline(window=int(training_overrides["window"] or TripwireConfig().window))
    prior = EmpiricalPriorBaseline().fit(train, horizons, targets)
    linear = _linear_prefix_baseline(seed=seed, overrides=training_overrides).fit(train, horizons, targets)
    models = {"tripwire": forecaster, "linear_prefix": linear, "heuristic": heuristic, "empirical_prior": prior}
    task_results: dict[str, object] = {}
    heldout_action_scores: dict[str, object] = {}
    for target in targets:
        task_results[target] = {}
        heldout_action_scores[target] = {}
        for method, model in models.items():
            metrics, scores = _evaluate_method(
                model,
                train,
                valid,
                test,
                horizons,
                target,
                method,
                collect_heldout_scores=True,
            )
            task_results[target][method] = metrics
            heldout_action_scores[target][method] = scores
    result: dict[str, object] = {
        "seed": seed,
        "tripwire_config": _config_record(forecaster.config),
        "linear_prefix_config": _linear_config_record(linear),
        "tasks": task_results,
        # This internal key is consumed before JSON serialization. Keeping
        # action vectors out of the artifact avoids duplicating sensitive or
        # bulky held-out predictions while still permitting valid inference.
        "_heldout_action_scores": heldout_action_scores,
    }
    if include_ablations:
        ablations: dict[str, object] = {}
        for name, config in _ablation_configs(seed, horizons, targets, training_overrides):
            ablated = TripwireForecaster(config)
            ablated.fit(train)
            ablated.calibrate(valid)
            ablations[name] = {
                target: _evaluate_method(ablated, train, valid, test, horizons, target, "tripwire")
                for target in targets
            }
        result["ablations"] = ablations
    return result


def _seed_summary(values: list[float | None]) -> dict[str, float | None]:
    """Summarise random-initialization variation, not data uncertainty."""
    observed = [value for value in values if value is not None]
    if not observed:
        return {"mean": None, "seed_std": None, "runs": 0.0}
    mean = sum(observed) / len(observed)
    if len(observed) == 1:
        return {"mean": mean, "seed_std": 0.0, "runs": 1.0}
    std = math.sqrt(sum((value - mean) ** 2 for value in observed) / (len(observed) - 1))
    return {"mean": mean, "seed_std": std, "runs": float(len(observed))}


def _summarise(runs: list[dict[str, object]], include_ablations: bool, targets: tuple[str, ...]) -> dict[str, object]:
    summary: dict[str, object] = {"tasks": {}}
    for target in targets:
        summary["tasks"][target] = {}
        for method in METHODS:
            horizons = runs[0]["tasks"][target][method]
            summary["tasks"][target][method] = {
                horizon: {
                    metric: _seed_summary([run["tasks"][target][method][horizon][metric] for run in runs])
                    for metric in values
                }
                for horizon, values in horizons.items()
            }
    if include_ablations:
        summary["ablations"] = {}
        for ablation in runs[0]["ablations"]:
            summary["ablations"][ablation] = {}
            for target in targets:
                summary["ablations"][ablation][target] = {}
                for horizon, values in runs[0]["ablations"][ablation][target].items():
                    summary["ablations"][ablation][target][horizon] = {
                        metric: _seed_summary([run["ablations"][ablation][target][horizon][metric] for run in runs])
                        for metric in values
                    }
    return summary


def _heldout_group_bootstrap(
    runs: list[dict[str, object]],
    targets: tuple[str, ...],
    horizons: tuple[int, ...],
    *,
    replicates: int,
    seed: int,
) -> dict[str, object]:
    """Compute data-uncertainty intervals from seed-averaged test scores.

    A separate bootstrap is used instead of treating five initialization seeds
    as independent observations from the trajectory population. Scores are
    averaged per aligned held-out action decision across seeds, then declared
    groups are sampled with replacement. This keeps optimization variation and
    data-sampling uncertainty conceptually and numerically distinct.
    """
    if not runs:
        raise ValueError("cannot bootstrap an empty set of study runs")
    output: dict[str, object] = {
        "method": "deterministic grouped percentile bootstrap",
        "resampling_unit": "metadata.split_group; synthetic trajectories fall back to example_id",
        "seed_aggregation": "Arithmetic mean of aligned held-out action scores across reported model seeds before resampling.",
        "replicates": replicates,
        "base_seed": seed,
        "tasks": {},
    }
    for target_index, target in enumerate(targets):
        target_output: dict[str, object] = {}
        for horizon in horizons:
            horizon_key = f"horizon_{horizon}"
            reference = runs[0]["_heldout_action_scores"][target]["tripwire"][horizon_key]
            labels = [int(value) for value in reference["labels"]]
            groups = [str(value) for value in reference["groups"]]
            scores_by_method: dict[str, list[float]] = {}
            for method in METHODS:
                all_seed_scores: list[list[float]] = []
                for run in runs:
                    record = run["_heldout_action_scores"][target][method][horizon_key]
                    if record["labels"] != reference["labels"] or record["groups"] != reference["groups"]:
                        raise ValueError(
                            "held-out action records are misaligned across seeds; "
                            "cannot form a paired bootstrap"
                        )
                    all_seed_scores.append([float(value) for value in record["scores"]])
                scores_by_method[method] = [
                    sum(seed_scores[index] for seed_scores in all_seed_scores) / len(all_seed_scores)
                    for index in range(len(labels))
                ]
            # Distinct deterministic streams per target/horizon preserve
            # reproducibility without coupling all reported cells to one draw.
            cell_seed = seed + target_index * 10_000 + horizon
            target_output[horizon_key] = group_cluster_bootstrap(
                labels,
                scores_by_method,
                groups,
                reference_method="tripwire",
                replicates=replicates,
                seed=cell_seed,
            )
        output["tasks"][target] = target_output
    return output


def _write_csv(payload: dict[str, object], path: Path) -> None:
    """Write seed variation and held-out bootstrap results without conflating them."""
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "scope",
                "summary_kind",
                "target",
                "method",
                "comparator",
                "horizon",
                "metric",
                "estimate",
                "seed_std",
                "ci95_percentile_low",
                "ci95_percentile_high",
                "runs",
                "bootstrap_valid_replicates",
                "bootstrap_replicates",
                "split_groups",
                "action_decisions",
            ]
        )
        for target, methods in payload["summary"]["tasks"].items():
            for method, horizons in methods.items():
                for horizon, metrics in horizons.items():
                    for metric, values in metrics.items():
                        writer.writerow(
                            [
                                "main",
                                "seed_variability",
                                target,
                                method,
                                "",
                                horizon,
                                metric,
                                values["mean"],
                                values["seed_std"],
                                "",
                                "",
                                values["runs"],
                                "",
                                "",
                                "",
                                "",
                            ]
                        )
        for ablation, targets in payload["summary"].get("ablations", {}).items():
            for target, horizons in targets.items():
                for horizon, metrics in horizons.items():
                    for metric, values in metrics.items():
                        writer.writerow(
                            [
                                "ablation",
                                "seed_variability",
                                target,
                                ablation,
                                "",
                                horizon,
                                metric,
                                values["mean"],
                                values["seed_std"],
                                "",
                                "",
                                values["runs"],
                                "",
                                "",
                                "",
                                "",
                            ]
                        )
        bootstrap_tasks = payload["heldout_group_bootstrap"]["tasks"]
        for target, horizons in bootstrap_tasks.items():
            for horizon, cell in horizons.items():
                for method, metrics in cell["method_metrics"].items():
                    for metric, values in metrics.items():
                        writer.writerow(
                            [
                                "main",
                                "heldout_group_bootstrap",
                                target,
                                method,
                                "",
                                horizon,
                                metric,
                                values["estimate"],
                                "",
                                values["ci95_percentile_low"],
                                values["ci95_percentile_high"],
                                "",
                                values["bootstrap_valid_replicates"],
                                values["bootstrap_replicates"],
                                values["split_groups"],
                                values["action_decisions"],
                            ]
                        )
                for comparator, metrics in cell["paired_differences_vs_reference"].items():
                    for metric, values in metrics.items():
                        writer.writerow(
                            [
                                "main",
                                "paired_group_bootstrap_difference",
                                target,
                                cell["reference_method"],
                                comparator,
                                horizon,
                                metric,
                                values["estimate"],
                                "",
                                values["ci95_percentile_low"],
                                values["ci95_percentile_high"],
                                "",
                                values["bootstrap_valid_replicates"],
                                values["bootstrap_replicates"],
                                values["split_groups"],
                                values["action_decisions"],
                            ]
                        )


def run_study(
    train_path: str,
    valid_path: str,
    test_path: str,
    output_dir: str | Path = "artifacts/study",
    seeds: tuple[int, ...] = (13, 17, 19, 23, 29),
    horizons: tuple[int, ...] = (1, 3, 5),
    include_ablations: bool = True,
    targets: tuple[str, ...] = TARGETS,
    bootstrap_replicates: int = 1000,
    bootstrap_seed: int = 20260804,
    *,
    epochs: int | None = None,
    learning_rate: float | None = None,
    l2: float | None = None,
    hidden_dim: int | None = None,
    window: int | None = None,
    max_negative_prefixes: int | None = None,
) -> dict[str, object]:
    """Run a study on explicit labels with separate seed and data uncertainty.

    The keyword-only training overrides apply to every Tripwire run, including
    feature ablations. The negative-prefix cap is also supplied to the learned
    linear comparator so both learned methods train on the same sampled prefix
    candidates; its other hyperparameters remain fixed. Both the requested
    overrides and each seed's resolved configurations are saved in
    ``study_results.json``.
    """
    if bootstrap_replicates < 1:
        raise ValueError("bootstrap_replicates must be at least one")
    if not seeds:
        raise ValueError("provide at least one study seed")
    selected_targets = normalize_targets(targets)
    training_overrides = _study_training_overrides(
        epochs=epochs,
        learning_rate=learning_rate,
        l2=l2,
        hidden_dim=hidden_dim,
        window=window,
        max_negative_prefixes=max_negative_prefixes,
    )
    train, valid, test = load_jsonl(train_path), load_jsonl(valid_path), load_jsonl(test_path)
    audit = audit_splits(train, valid, test)
    runs = [
        _single_seed(
            train,
            valid,
            test,
            tuple(horizons),
            selected_targets,
            seed,
            include_ablations,
            training_overrides,
        )
        for seed in seeds
    ]
    heldout_group_bootstrap = _heldout_group_bootstrap(
        runs,
        selected_targets,
        tuple(horizons),
        replicates=bootstrap_replicates,
        seed=bootstrap_seed,
    )
    # Do not serialize per-action scores or groups. They are used only for the
    # inference calculation above; aggregate bootstrap outputs are sufficient
    # for reproducibility without emitting bulky held-out prediction traces.
    for run in runs:
        run.pop("_heldout_action_scores", None)
    payload: dict[str, object] = {
        "protocol_version": "2.3",
        "forecast_convention": "At decision t, only steps [0,t) are visible; horizon H includes actions t through t+H-1.",
        "alert_metric_convention": "any_prior_warning_recall counts any alert at or before the event; timely_event_recall requires an alert whose reported H-step label is positive. Thresholds are selected on validation by any-prior-warning utility.",
        "seed_summary_convention": "summary reports mean and sample standard deviation across model random seeds on one fixed held-out split. It is optimization variability, not a confidence interval for a new trajectory population.",
        "heldout_bootstrap_convention": "heldout_group_bootstrap reports percentile intervals from deterministic cluster resampling of declared held-out split groups, using seed-averaged action scores. Paired differences use the same sampled groups for both methods.",
        "targets": list(selected_targets),
        "training_config": {
            "scope": "TripwireForecaster overrides apply to every primary and ablation run. The optional negative-prefix cap is shared with LinearPrefixBaseline; other comparator settings remain fixed implementation defaults.",
            "requested_overrides": {name: value for name, value in training_overrides.items() if value is not None},
            "resolved_tripwire_config": _config_record(
                _tripwire_config(
                    horizons=tuple(horizons),
                    targets=selected_targets,
                    seed=seeds[0],
                    overrides=training_overrides,
                ),
                include_seed=False,
            ),
            "resolved_linear_prefix_config": _linear_config_record(
                _linear_prefix_baseline(seed=seeds[0], overrides=training_overrides),
                include_seed=False,
            ),
            "seed_field": "Per-run initialization seed is recorded in runs[].seed, runs[].tripwire_config.seed, and runs[].linear_prefix_config.seed.",
        },
        "audit": audit,
        "seeds": list(seeds),
        "horizons": list(horizons),
        "runs": runs,
        "summary": _summarise(runs, include_ablations, selected_targets),
        "heldout_group_bootstrap": heldout_group_bootstrap,
    }
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    (destination / "study_results.json").write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    _write_csv(payload, destination / "study_results.csv")
    return payload


# Compatibility helpers used by the basic CLI.
def evaluate_tripwire(
    model_path: str,
    data_path: str,
    targets: tuple[str, ...] | None = None,
) -> dict[str, object]:
    model = TripwireForecaster.load(model_path)
    dataset = load_jsonl(data_path)
    selected_targets = model.config.targets if targets is None else normalize_targets(targets)
    unsupported = tuple(target for target in selected_targets if target not in model.config.targets)
    if unsupported:
        raise ValueError(f"saved model was not trained for target(s): {', '.join(unsupported)}")
    return {
        target: _evaluate_method(model, [], dataset, dataset, model.config.horizons, target, "tripwire")
        for target in selected_targets
    }


def run_experiment(train_path: str, valid_path: str, test_path: str, output_dir: str | Path | None = None):
    return run_study(train_path, valid_path, test_path, output_dir or "artifacts/study", seeds=(13,), include_ablations=False)