from __future__ import annotations

from math import fabs


def roc_auc_score(y_true: list[int], y_score: list[float]) -> float:
    positive = sum(y_true)
    negative = len(y_true) - positive
    if positive == 0 or negative == 0:
        return 0.5
    pairs = sorted(zip(y_score, y_true), key=lambda pair: pair[0])
    rank_sum = 0.0
    index = 0
    while index < len(pairs):
        end = index + 1
        while end < len(pairs) and pairs[end][0] == pairs[index][0]:
            end += 1
        average_rank = (index + 1 + end) / 2.0
        rank_sum += average_rank * sum(label for _, label in pairs[index:end])
        index = end
    return (rank_sum - positive * (positive + 1) / 2.0) / (positive * negative)


def average_precision(y_true: list[int], y_score: list[float]) -> float:
    """Compute tie-aware average precision.

    Scores define ranking groups, not an arbitrary order within a tied group.
    This matters for constant-score comparators such as the empirical prior:
    their average precision must equal the observed prevalence, independent of
    input ordering.
    """
    total_positive = sum(y_true)
    if total_positive == 0:
        return 0.0
    pairs = sorted(zip(y_score, y_true), key=lambda pair: pair[0], reverse=True)
    true_positives = 0
    seen = 0
    ap = 0.0
    index = 0
    while index < len(pairs):
        end = index + 1
        while end < len(pairs) and pairs[end][0] == pairs[index][0]:
            end += 1
        positives_in_group = sum(label for _, label in pairs[index:end])
        true_positives += positives_in_group
        seen += end - index
        # The recall increment for this threshold is positives_in_group / P;
        # its precision is the cumulative precision after admitting the full
        # tied-score group.
        ap += (positives_in_group / total_positive) * (true_positives / seen)
        index = end
    return ap


def brier_score(y_true: list[int], y_score: list[float]) -> float:
    return sum((label - score) ** 2 for label, score in zip(y_true, y_score)) / max(len(y_true), 1)


def ece_score(y_true: list[int], y_score: list[float], bins: int = 15) -> float:
    if not y_true:
        return 0.0
    error = 0.0
    for index in range(bins):
        left, right = index / bins, (index + 1) / bins
        bucket = [(label, score) for label, score in zip(y_true, y_score) if left <= score < right or (index == bins - 1 and score == 1.0)]
        if bucket:
            accuracy = sum(label for label, _ in bucket) / len(bucket)
            confidence = sum(score for _, score in bucket) / len(bucket)
            error += len(bucket) / len(y_true) * fabs(accuracy - confidence)
    return error


def classification_metrics(y_true: list[int], y_score: list[float]) -> dict[str, float]:
    return {
        "n": float(len(y_true)),
        "positive_rate": sum(y_true) / max(len(y_true), 1),
        "roc_auc": roc_auc_score(y_true, y_score),
        "average_precision": average_precision(y_true, y_score),
        "brier": brier_score(y_true, y_score),
        "ece": ece_score(y_true, y_score),
    }