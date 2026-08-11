from __future__ import annotations

import importlib.util
from pathlib import Path


def _module():
    path = Path(__file__).parents[1] / "scripts" / "import_terminalbench.py"
    spec = importlib.util.spec_from_file_location("import_terminalbench", path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _row(reward: int) -> dict[str, object]:
    return {
        "task_name": "install-a-package",
        "agent": "example-agent",
        "model": "example-model",
        "reward": reward,
        "trial_id": "",
        "steps": (
            '[{"src":"user","msg":"hidden user text","tools":null,"obs":null},'
            '{"src":"agent","msg":"run command","tools":[{"fn":"Bash","cmd":"which R"}],'
            '"obs":"Exit code 1\\n\\n[error] tool reported failure"},'
            '{"src":"system","msg":"hidden system text","tools":null,"obs":null}]'
        ),
    }


def test_terminalbench_record_uses_terminal_proxy_not_onset_labels() -> None:
    module = _module()
    record = module._record_from_row(
        _row(0), revision="rev", shard_name="part.parquet", shard_sha256="a" * 64, row_index=7
    )
    assert record is not None
    assert record["failure_step"] is None
    assert record["irrecoverable_step"] is None
    assert record["terminal_outcome_step"] == 0
    assert record["solved"] is False
    outcome = record["terminal_outcome"]
    assert outcome["label_kind"] == "terminal_outcome_proxy"
    assert outcome["terminal_outcome_step"] == 0
    assert outcome["failure_onset"] is None
    assert outcome["irrecoverability_onset"] is None


def test_terminalbench_export_keeps_only_agent_actions_and_raw_output_signals() -> None:
    module = _module()
    record = module._record_from_row(
        _row(0), revision="rev", shard_name="part.parquet", shard_sha256="b" * 64, row_index=0
    )
    assert record is not None
    assert len(record["steps"]) == 1
    step = record["steps"][0]
    assert step["action"] == "run command"
    assert step["tool_name"] == "Bash"
    assert step["error_type"] == "observed_tool_error"
    assert "hidden user text" not in str(record["steps"])
    assert "hidden system text" not in str(record["steps"])
    assert record["metadata"]["reward_is_feature"] is False


def test_terminal_reward_changes_label_but_not_step_features() -> None:
    module = _module()
    common = dict(revision="rev", shard_name="part.parquet", shard_sha256="c" * 64, row_index=1)
    failed = module._record_from_row(_row(0), **common)
    succeeded = module._record_from_row(_row(1), **common)
    assert failed is not None and succeeded is not None
    assert failed["steps"] == succeeded["steps"]
    assert failed["terminal_outcome"]["value"] == 0
    assert succeeded["terminal_outcome"]["value"] == 1
    assert failed["terminal_outcome_step"] == 0
    assert succeeded["terminal_outcome_step"] is None
    assert succeeded["solved"] is True


def test_terminalbench_blank_trial_id_uses_source_row_for_stable_id() -> None:
    module = _module()
    left = module._example_id(revision="rev", shard_sha256="d" * 64, row_index=1, trial_id="")
    right = module._example_id(revision="rev", shard_sha256="d" * 64, row_index=2, trial_id="")
    assert left != right


def test_terminalbench_balanced_selection_preserves_tasks_and_outcomes() -> None:
    module = _module()
    candidates = [
        module._Candidate(shard_name="a.parquet", row_index=0, task_name="task-a", outcome_value=0, selection_key="c"),
        module._Candidate(shard_name="a.parquet", row_index=1, task_name="task-a", outcome_value=0, selection_key="a"),
        module._Candidate(shard_name="a.parquet", row_index=2, task_name="task-a", outcome_value=1, selection_key="d"),
        module._Candidate(shard_name="a.parquet", row_index=3, task_name="task-a", outcome_value=1, selection_key="b"),
        module._Candidate(shard_name="b.parquet", row_index=0, task_name="task-b", outcome_value=0, selection_key="a"),
        module._Candidate(shard_name="b.parquet", row_index=1, task_name="task-b", outcome_value=1, selection_key="b"),
    ]
    selected = module._select_candidates(candidates, max_per_task=2, max_per_task_outcome=1)
    assert {(item.task_name, item.outcome_value) for item in selected} == {
        ("task-a", 0),
        ("task-a", 1),
        ("task-b", 0),
        ("task-b", 1),
    }
    assert {(item.task_name, item.outcome_value, item.selection_key) for item in selected} >= {
        ("task-a", 0, "a"),
        ("task-a", 1, "b"),
    }


def test_terminalbench_rejects_ambiguous_balanced_caps() -> None:
    module = _module()
    try:
        module._select_candidates([], max_per_task=3, max_per_task_outcome=2)
    except ValueError as exc:
        assert "at least 2" in str(exc)
    else:
        raise AssertionError("expected incompatible caps to be rejected")