# Real-study provenance

This directory tracks the small provenance and split manifests for two public data paths. Large third-party sources and reconstructible JSONL exports are intentionally excluded from Git.

## TerminalBench terminal-outcome proxy

`terminalbench_terminal_outcome_proxy.jsonl.manifest.json` records the pinned public source revision, shard hashes, deterministic task/outcome selection policy, label scope, and exported-data hash for the main study. `terminalbench/split_manifest.json` records the exact group-disjoint allocation and split counts.

The target is explicit terminal non-success (`terminal_outcome_step`) from published reward-zero records. It is not failure onset or irrecoverability. Follow the root `README.md` to reconstruct the omitted JSONL files.

## RootSE human-critical-error feasibility cohort

`rootse_human_critical_error.jsonl.manifest.json` records the pinned source revision and per-file hashes. `rootse/split_manifest.json` records the repository-disjoint allocation. The public cohort is failure-only, so it supports schema/provenance and onset-label feasibility checks but cannot estimate false-alert rates or specificity.

## Future adjudicated study data

For a future onset-label study, prepare immutable source provenance, a declared `split_group`, two independent annotations, and adjudication metadata. Follow `docs/annotation_protocol.md` before splitting or model development.
