from __future__ import annotations

import importlib.util
from pathlib import Path


def _module():
    path = Path(__file__).parents[1] / "scripts" / "import_rootse.py"
    spec = importlib.util.spec_from_file_location("import_rootse", path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _payload() -> dict[str, object]:
    return {
        "repo": "org/repo",
        "instance_id": "org__repo-1",
        "base_commit": "abc",
        "agent": "agent-x",
        "model": "model-y",
        "failure_id": "1",
        "gold_patch": "FORBIDDEN_GOLD_PATCH",
        "test_patch": "FORBIDDEN_TEST_PATCH",
        "failed_tests": {"x": "FORBIDDEN_TEST_OUTPUT"},
        "failure_reason": "FORBIDDEN_ANNOTATOR_REASON",
        "original_mission_prompt": "FORBIDDEN_MISSION_PROMPT",
        "original_traj": [
            {
                "index": "0",
                "thought": "plan",
                "response": "inspect source",
                "action": {"func_name": "search", "arguments": {"q": "foo"}, "call_ok": True},
                "observation": "source result",
                "state": "state 0",
            },
            {
                "index": "1",
                "thought": "bad plan",
                "response": "edit source",
                "action": [{"func_name": "edit", "arguments": {}, "call_ok": False}],
                "observation": "tool rejected action",
                "state": "state 1",
            },
        ],
    }


def test_rootse_maps_human_failure_id_without_irrecoverability_claim() -> None:
    module = _module()
    record = module._record_from_payload(
        _payload(), revision="rev", source_relative_path="data/a.json", source_sha256="a" * 64
    )
    assert record["failure_step"] == 1
    assert record["irrecoverable_step"] is None
    assert record["metadata"]["label_kind"] == "human_critical_error"
    assert record["metadata"]["failure_index_conversion"] == "none (source zero-based index preserved)"


def test_rootse_preserves_source_step_order_and_raw_action_signal() -> None:
    module = _module()
    record = module._record_from_payload(
        _payload(), revision="rev", source_relative_path="data/a.json", source_sha256="b" * 64
    )
    assert [step["step_id"] for step in record["steps"]] == [0, 1]
    assert record["steps"][0]["tool_name"] == "search"
    assert record["steps"][1]["error_type"] == "observed_call_failure"
    assert record["steps"][1]["valid_action"] is False
    assert record["steps"][0]["plan_text"] == ""


def test_rootse_excludes_gold_and_annotation_fields_from_steps() -> None:
    module = _module()
    record = module._record_from_payload(
        _payload(), revision="rev", source_relative_path="data/a.json", source_sha256="c" * 64
    )
    rendered_steps = str(record["steps"])
    assert "FORBIDDEN_GOLD_PATCH" not in rendered_steps
    assert "FORBIDDEN_TEST_PATCH" not in rendered_steps
    assert "FORBIDDEN_TEST_OUTPUT" not in rendered_steps
    assert "FORBIDDEN_ANNOTATOR_REASON" not in rendered_steps
    assert "FORBIDDEN_MISSION_PROMPT" not in rendered_steps


def test_rootse_rejects_noncontiguous_source_indices() -> None:
    module = _module()
    payload = _payload()
    payload["original_traj"][1]["index"] = "2"  # type: ignore[index]
    try:
        module._record_from_payload(
            payload, revision="rev", source_relative_path="data/a.json", source_sha256="d" * 64
        )
    except ValueError as exc:
        assert "disagrees with order" in str(exc)
    else:
        raise AssertionError("expected noncontiguous source index to be rejected")
