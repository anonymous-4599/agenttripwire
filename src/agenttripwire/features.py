from __future__ import annotations

from collections import Counter
import math
import re

from agenttripwire.schema import TrajectoryExample

# Every feature is computable from actions completed strictly before the
# decision point.  There are deliberately no full-trajectory features.
FEATURE_NAMES = [
    "elapsed_steps",
    "recent_invalid_actions",
    "recent_tool_errors",
    "recent_retryable_errors",
    "recent_irrecoverable_errors",
    "repeated_action_count",
    "repeated_tool_count",
    "confidence_mean",
    "confidence_drop",
    "confidence_velocity",
    "progress_mean",
    "progress_last",
    "progress_velocity",
    "progress_negative_count",
    "side_effect_mean",
    "plan_drift_count",
    "tool_switch_count",
    "consistency_mismatch_count",
    "error_streak",
    "error_frequency",
    "no_progress_streak",
    "tool_error_ratio",
    "irrecoverable_error_ratio",
    "recent_text_error_markers",
    "recent_text_success_markers",
    "recent_verification_markers",
    "recent_repair_markers",
    "recent_action_length_log",
    "recent_tool_output_length_log",
    "recent_toolless_actions",
    "repeated_tool_output_count",
]


# Generic observable-text diagnostics. These expressions intentionally avoid
# benchmark identifiers, terminal rewards, annotations, and exact task text.
_TEXT_ERROR_MARKER = re.compile(
    r"\b(?:fail(?:ed|ure|ing)?|error|exception|traceback|invalid|cannot|"
    r"unable|not found|denied|timeout|timed out)\b",
    re.IGNORECASE,
)
_TEXT_SUCCESS_MARKER = re.compile(r"\b(?:success(?:ful|fully)?|passed|complete(?:d)?|verified|done|finished)\b", re.IGNORECASE)
_TEXT_VERIFICATION_MARKER = re.compile(r"\b(?:test(?:s|ing)?|pytest|unit test|assert(?:ion)?|check(?:ed|ing)?)\b", re.IGNORECASE)
_TEXT_REPAIR_MARKER = re.compile(r"\b(?:retry|fix(?:ed|ing)?|patch|debug|diagnos(?:e|is))\b", re.IGNORECASE)


def extract_features(trajectory: TrajectoryExample, decision_index: int, window: int = 4) -> dict[str, float]:
    """Return prefix-only diagnostics for the decision before action *decision_index*.

    ``decision_index`` is the index of the next action to be taken.  Thus no
    fields from that action, its tool output, or any later action can enter the
    feature vector.  Callers must use the same convention for labels.
    """
    if decision_index < 0 or decision_index > len(trajectory.steps):
        raise IndexError(f"decision index {decision_index} is outside the trajectory")

    history = trajectory.steps[:decision_index]
    recent = history[-window:]
    if not recent:
        return {
            "elapsed_steps": 0.0,
            "recent_invalid_actions": 0.0,
            "recent_tool_errors": 0.0,
            "recent_retryable_errors": 0.0,
            "recent_irrecoverable_errors": 0.0,
            "repeated_action_count": 0.0,
            "repeated_tool_count": 0.0,
            "confidence_mean": 0.5,
            "confidence_drop": 0.0,
            "confidence_velocity": 0.0,
            "progress_mean": 0.0,
            "progress_last": 0.0,
            "progress_velocity": 0.0,
            "progress_negative_count": 0.0,
            "side_effect_mean": 0.0,
            "plan_drift_count": 0.0,
            "tool_switch_count": 0.0,
            "consistency_mismatch_count": 0.0,
            "error_streak": 0.0,
            "error_frequency": 0.0,
            "no_progress_streak": 0.0,
            "tool_error_ratio": 0.0,
            "irrecoverable_error_ratio": 0.0,
            "recent_text_error_markers": 0.0,
            "recent_text_success_markers": 0.0,
            "recent_verification_markers": 0.0,
            "recent_repair_markers": 0.0,
            "recent_action_length_log": 0.0,
            "recent_tool_output_length_log": 0.0,
            "recent_toolless_actions": 0.0,
            "repeated_tool_output_count": 0.0,
        }

    action_counts = Counter(step.action for step in recent)
    tool_counts = Counter(step.tool_name for step in recent)
    confidences = [step.confidence for step in recent]
    progress_values = [step.progress_delta for step in recent]
    side_effect_values = [step.side_effect_risk for step in recent]
    error_types = [step.error_type for step in recent]
    recent_text = "\n".join(f"{step.action}\n{step.tool_output}" for step in recent)
    tool_outputs = [step.tool_output for step in recent]
    recent_tool_errors = sum(float(kind != "none") for kind in error_types)
    recent_irrecoverable_errors = sum(
        float(kind in {"schema_violation", "tool_misuse", "state_corruption", "irreversible_side_effect"})
        for kind in error_types
    )

    error_streak = 0.0
    for step in reversed(history):
        if step.error_type == "none":
            break
        error_streak += 1.0
    no_progress_streak = 0.0
    for step in reversed(history):
        if step.progress_delta > 0:
            break
        no_progress_streak += 1.0

    return {
        "elapsed_steps": float(decision_index),
        "recent_invalid_actions": sum(float(not step.valid_action) for step in recent),
        "recent_tool_errors": recent_tool_errors,
        "recent_retryable_errors": sum(float(kind in {"retryable_tool_error", "stale_state", "misread_observation"}) for kind in error_types),
        "recent_irrecoverable_errors": recent_irrecoverable_errors,
        "repeated_action_count": float(sum(count > 1 for count in action_counts.values())),
        "repeated_tool_count": float(sum(count > 1 for count in tool_counts.values())),
        "confidence_mean": sum(confidences) / len(confidences),
        "confidence_drop": confidences[0] - confidences[-1] if len(confidences) > 1 else 0.0,
        "confidence_velocity": (confidences[-1] - confidences[0]) / (len(confidences) - 1) if len(confidences) > 1 else 0.0,
        "progress_mean": sum(progress_values) / len(progress_values),
        "progress_last": progress_values[-1],
        "progress_velocity": (progress_values[-1] - progress_values[0]) / (len(progress_values) - 1) if len(progress_values) > 1 else 0.0,
        "progress_negative_count": sum(float(value < 0) for value in progress_values),
        "side_effect_mean": sum(side_effect_values) / len(side_effect_values),
        "plan_drift_count": sum(float(left.plan_text != right.plan_text) for left, right in zip(recent[:-1], recent[1:])),
        "tool_switch_count": sum(float(left.tool_name != right.tool_name) for left, right in zip(recent[:-1], recent[1:])),
        "consistency_mismatch_count": sum(float(not step.valid_action or step.error_type != "none" or "error:" in step.tool_output.lower()) for step in recent),
        "error_streak": error_streak,
        "error_frequency": recent_tool_errors / len(recent),
        "no_progress_streak": no_progress_streak,
        "tool_error_ratio": recent_tool_errors / len(recent),
        "irrecoverable_error_ratio": recent_irrecoverable_errors / recent_tool_errors if recent_tool_errors else 0.0,
        "recent_text_error_markers": float(len(_TEXT_ERROR_MARKER.findall(recent_text))),
        "recent_text_success_markers": float(len(_TEXT_SUCCESS_MARKER.findall(recent_text))),
        "recent_verification_markers": float(len(_TEXT_VERIFICATION_MARKER.findall(recent_text))),
        "recent_repair_markers": float(len(_TEXT_REPAIR_MARKER.findall(recent_text))),
        "recent_action_length_log": math.log1p(sum(len(step.action) for step in recent)),
        "recent_tool_output_length_log": math.log1p(sum(len(output) for output in tool_outputs)),
        "recent_toolless_actions": sum(float(step.tool_name in {"", "none"}) for step in recent),
        "repeated_tool_output_count": float(sum(count > 1 for count in Counter(tool_outputs).values() if count > 1)),
    }


def feature_vector(trajectory: TrajectoryExample, decision_index: int, window: int = 4) -> list[float]:
    features = extract_features(trajectory, decision_index, window=window)
    return [float(features[name]) for name in FEATURE_NAMES]
