# Terminal-event annotation protocol

This protocol is required before a benchmark is used for publication results.

## Unit and timing

Annotate an episode as a sequence of action indices starting at 0. The label is the index of the first action that creates the event, not the index at which an evaluator later notices it. Preserve the raw action and tool-output timestamps. Do not expose model scores to annotators.

## Failure onset (`failure_step`)

Use the earliest action after which the task cannot reach its success criterion without a repair, rollback, restart, or new information not available to the agent at that point. Examples include a malformed API mutation rejected by the service, editing the wrong file such that tests can no longer pass without another repair, or navigating to a state from which the benchmark task is abandoned.

## Irrecoverability onset (`irrecoverable_step`)

Use the earliest action after which the episode cannot return to a successful state through actions allowed by the task policy. This may be the same as `failure_step` or later. Do not label an event irrecoverable merely because the current agent did not recover. A missing irrecoverability label means no verified irrecoverable event, not unknown.

## Independent annotation

Two trained annotators independently label every failed trajectory. They record a short rationale and evidence pointer (action, environment state, test result, or immutable side effect). A third adjudicator resolves disagreements. Report raw agreement and Cohen's kappa for event existence and onset within one action.

## Split and provenance rules

Use immutable episode IDs. Split before model development, group near-duplicates by task, repository, or website domain, and record agent model, prompt, benchmark version, and logging configuration in `metadata`. Never derive labels from AgentTripWire's feature values or scores.

## Required schema example

```json
{
  "example_id": "webarena-2026-001",
  "benchmark": "webarena",
  "task_family": "web_navigation",
  "steps": [{"step_id": 0, "observation": "...", "action": "...", "tool_name": "browser", "tool_args": "{}", "tool_output": "...", "confidence": 0.7, "valid_action": true, "progress_delta": 0.1, "side_effect_risk": 0.0, "error_type": "none"}],
  "solved": false,
  "failure_step": 4,
  "irrecoverable_step": 5,
  "metadata": {"source": "raw trace URI or hash", "label_protocol": "v1", "annotator_count": 2, "adjudicated": true}
}
```
