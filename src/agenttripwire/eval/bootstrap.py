"""Deterministic cluster-bootstrap summaries for held-out action scores.

The study runner reports two deliberately different kinds of variation:

* random-initialization variation across model seeds; and
* sampling uncertainty of the held-out trajectory population.

This module implements the latter.  It resamples *declared split groups*
with replacement and retains every action-level decision point belonging to a
sampled group.  Resampling individual action points would understate
uncertainty because decisions from one trajectory/task are dependent.
"""

from __future__ import annotations

import random
from collections.abc import Mapping, Sequence
from typing import Any

from agenttripwire.eval.metrics import classification_metrics


# ``n`` is a sample-size accounting value rather than an estimated performance
# quantity, so it is intentionally excluded from interval calculations.
ACTION_METRICS = ("positive_rate", "roc_auc", "average_precision", "brier", "ece")
DISCRIMINATION_METRICS = frozenset(("roc_auc", "average_precision"))


def _percentile(values: Sequence[float], percentage: float) -> float | None:
    """Return a linearly interpolated percentile of non-empty values."""
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * percentage / 100.0
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction


def _metric_values(labels: Sequence[int], scores: Sequence[float]) -> dict[str, float | None]:
    """Compute metrics, marking discrimination as unavailable when degenerate.

    The public point-estimate helper historically returns conventional fallback
    values for a one-class sample (for example AUROC=0.5).  Those fallbacks are
    useful for a quick CLI preview but are not inference-ready estimates.  For
    clustered intervals and paired tests we mark AUROC/AP unavailable unless
    both positive and negative labels occur in the sampled data.
    """
    raw = classification_metrics(list(labels), list(scores))
    has_positive = any(label == 1 for label in labels)
    has_negative = any(label == 0 for label in labels)
    result: dict[str, float | None] = {}
    for metric in ACTION_METRICS:
        if metric in DISCRIMINATION_METRICS and not (has_positive and has_negative):
            result[metric] = None
        else:
            result[metric] = raw[metric]
    return result


def _interval(
    estimate: float | None,
    samples: Sequence[float],
    replicates: int,
    group_count: int,
    action_count: int,
) -> dict[str, float | int | None]:
    """Format a percentile interval without relabelling it as a seed CI."""
    return {
        "estimate": estimate,
        "ci95_percentile_low": _percentile(samples, 2.5),
        "ci95_percentile_high": _percentile(samples, 97.5),
        "bootstrap_valid_replicates": len(samples),
        "bootstrap_replicates": replicates,
        "split_groups": group_count,
        "action_decisions": action_count,
    }


def group_cluster_bootstrap(
    labels: Sequence[int],
    scores_by_method: Mapping[str, Sequence[float]],
    groups: Sequence[str],
    *,
    reference_method: str = "tripwire",
    replicates: int = 1000,
    seed: int = 20260804,
) -> dict[str, Any]:
    """Cluster-bootstrap action metrics and paired method differences.

    ``labels``, every score sequence, and ``groups`` must be aligned one item
    per held-out decision point.  A bootstrap replicate samples the observed
    groups with replacement, then includes all action decisions of every drawn
    group.  All methods receive exactly the same draw, yielding a paired
    difference distribution.

    Returned differences use the raw orientation
    ``reference_method - comparator``.  Thus positive AUROC/AP differences
    favour the reference, while negative Brier/ECE differences favour it.
    """
    if replicates < 1:
        raise ValueError("replicates must be at least one")
    if reference_method not in scores_by_method:
        raise ValueError(f"reference method {reference_method!r} is absent")
    action_count = len(labels)
    if action_count == 0:
        raise ValueError("cannot bootstrap an empty held-out decision set")
    if len(groups) != action_count:
        raise ValueError("groups must align with labels")
    if any(label not in (0, 1) for label in labels):
        raise ValueError("labels must be binary 0/1 values")
    if any(not str(group).strip() for group in groups):
        raise ValueError("group bootstrap requires a non-empty group for every action decision")
    methods = tuple(scores_by_method)
    if not methods:
        raise ValueError("provide at least one method")
    for method, scores in scores_by_method.items():
        if len(scores) != action_count:
            raise ValueError(f"scores for {method!r} do not align with labels")

    indices_by_group: dict[str, list[int]] = {}
    for index, group in enumerate(groups):
        indices_by_group.setdefault(str(group), []).append(index)
    group_keys = tuple(indices_by_group)
    group_count = len(group_keys)
    point_metrics = {method: _metric_values(labels, scores_by_method[method]) for method in methods}

    method_samples = {
        method: {metric: [] for metric in ACTION_METRICS}
        for method in methods
    }
    difference_samples = {
        comparator: {metric: [] for metric in ACTION_METRICS}
        for comparator in methods
        if comparator != reference_method
    }

    # A single declared group cannot provide an empirical sampling interval;
    # retain its point estimate, but honestly mark all uncertainty intervals as
    # unavailable instead of emitting a misleading zero-width CI.
    if group_count >= 2:
        rng = random.Random(seed)
        for _ in range(replicates):
            sampled_indices = [
                index
                for group in (rng.choice(group_keys) for _ in range(group_count))
                for index in indices_by_group[group]
            ]
            sampled_labels = [labels[index] for index in sampled_indices]
            replicate_metrics = {
                method: _metric_values(sampled_labels, [scores_by_method[method][index] for index in sampled_indices])
                for method in methods
            }
            for method in methods:
                for metric, value in replicate_metrics[method].items():
                    if value is not None:
                        method_samples[method][metric].append(value)
            reference_metrics = replicate_metrics[reference_method]
            for comparator, comparator_samples in difference_samples.items():
                for metric in ACTION_METRICS:
                    reference_value = reference_metrics[metric]
                    comparator_value = replicate_metrics[comparator][metric]
                    if reference_value is not None and comparator_value is not None:
                        comparator_samples[metric].append(reference_value - comparator_value)

    method_metrics = {
        method: {
            metric: _interval(point_metrics[method][metric], samples, replicates, group_count, action_count)
            for metric, samples in method_samples[method].items()
        }
        for method in methods
    }
    paired_differences = {
        comparator: {
            metric: _interval(
                None
                if point_metrics[reference_method][metric] is None or point_metrics[comparator][metric] is None
                else point_metrics[reference_method][metric] - point_metrics[comparator][metric],
                samples,
                replicates,
                group_count,
                action_count,
            )
            for metric, samples in comparator_samples.items()
        }
        for comparator, comparator_samples in difference_samples.items()
    }
    return {
        "resampling_unit": "declared split group",
        "seed": seed,
        "reference_method": reference_method,
        "difference_orientation": f"{reference_method} minus comparator (negative Brier/ECE favours {reference_method})",
        "method_metrics": method_metrics,
        "paired_differences_vs_reference": paired_differences,
    }
