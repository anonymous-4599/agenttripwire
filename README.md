# AgentTripWire

AgentTripWire is a leakage-audited, prefix-only forecasting baseline for monitoring tool-using agents. It predicts whether an explicitly declared event will occur within a short action horizon while blocking the next action, future observations, final reward, solution status, and event annotations from model features.

This repository is the reviewer-facing code and result artifact. It does **not** claim state-of-the-art performance, causal failure prevention, or general deployment safety. Manuscript sources are intentionally excluded.

## Reported study

The main experiment forecasts an explicit TerminalBench terminal non-success proxy. This is a final reward-zero event located at the last retained agent action; it is **not** an independently adjudicated failure-onset or irrecoverability label.

The selected public cohort contains 3,313 trajectories and 119,790 agent steps across 89 task groups. The group-disjoint test split contains 497 trajectories, 260 terminal non-success events, 237 success controls, and 16,475 action decisions.

The exact five-seed protocol-2.3 output is committed at:

- `artifacts/terminalbench_terminal_outcome_protocol23_final/study_results.json`
- `artifacts/terminalbench_terminal_outcome_protocol23_final/study_results.csv`

Validation-only model-selection records are under `artifacts/model_selection/`. They are not test-set tuning results.

At one action ahead, AgentTripWire obtains AUROC 0.609 (95% grouped percentile interval 0.553--0.652), average precision 0.032 against action-level prevalence 0.016, and ECE 0.006. The matched linear model has AUROC 0.625, AP 0.031, and ECE 0.049. Longer-horizon results degrade and should not be interpreted as a deployment recommendation.

## Repository layout

- `src/agenttripwire/`: schema, prefix features, models, calibration, metrics, grouped bootstrap, and experiment runner.
- `scripts/`: public-data importers, grouped splitting, reproducibility, and result utilities.
- `tests/`: timing, leakage-contract, importer, grouping, sampling, serialization, metric, and bootstrap regression tests.
- `docs/annotation_protocol.md`: protocol for a future independently annotated onset-label study.
- `docs/evaluation_semantics.md`: exact label, horizon, alert, and uncertainty definitions.
- `docs/model_selection.md`: validation-only selection record and final configuration.
- `data/real/`: tracked source and split manifests; large reconstructible JSONL files are intentionally omitted.
- `data/synthetic/`: controlled development data, not evidence of real-world generalization.
- `artifacts/`: committed final results and validation-only selection records.

## Installation

Python 3.12 or newer is required. From the repository root in PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -e ".[dev,data]"
```

Run the regression suite:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

The expected result for this revision is `41 passed`.

## Reconstruct the TerminalBench study data

The original Parquet shards are not duplicated in Git. Download the two pinned Apache-2.0 source shards:

```powershell
$revision = "04e8940f5b6736a7ce8d22224fe2f2af74163ed2"
$sourceDir = "data\external\terminalbench-trajectories"
New-Item -ItemType Directory -Force -Path $sourceDir | Out-Null
$baseUrl = "https://huggingface.co/datasets/yoonholee/terminalbench-trajectories/resolve/$revision"
Invoke-WebRequest "$baseUrl/train-00000-of-00002.parquet?download=true" -OutFile "$sourceDir\train-00000-of-00002.parquet"
Invoke-WebRequest "$baseUrl/train-00001-of-00002.parquet?download=true" -OutFile "$sourceDir\train-00001-of-00002.parquet"
```

Import the deterministic task-balanced cohort and reconstruct the declared group split:

```powershell
.\.venv\Scripts\python.exe scripts\import_terminalbench.py `
  --source-dir data\external\terminalbench-trajectories `
  --output data\real\terminalbench_terminal_outcome_proxy.jsonl `
  --revision 04e8940f5b6736a7ce8d22224fe2f2af74163ed2 `
  --max-per-task 40 `
  --max-per-task-outcome 20

.\.venv\Scripts\python.exe scripts\prepare_grouped_study.py `
  --input data\real\terminalbench_terminal_outcome_proxy.jsonl `
  --output-dir data\real\terminalbench `
  --targets terminal_outcome `
  --seed 2026 `
  --minimum-events 100 `
  --minimum-controls 60 `
  --minimum-groups 10 `
  --attempts 256 `
  --allow-published-benchmark-labels
```

The reconstructed files are checked against hashes and counts recorded in the tracked manifests.

## Reproduce the reported result

After reconstructing the TerminalBench split, run:

```powershell
.\scripts\run_reproducibility.ps1
```

This runs the full test suite, audits the group-disjoint data partitions, and reruns the declared five-seed study with 500 held-out-group bootstrap replicates. It overwrites only the final result directory.

The equivalent study command is:

```powershell
.\.venv\Scripts\python.exe -m agenttripwire study `
  --train data\real\terminalbench\train.jsonl `
  --valid data\real\terminalbench\valid.jsonl `
  --test data\real\terminalbench\test.jsonl `
  --output-dir artifacts\terminalbench_terminal_outcome_protocol23_final `
  --targets terminal_outcome `
  --seeds 13,17,19,23,29 `
  --epochs 8 --learning-rate 0.05 --l2 0.001 `
  --hidden-dim 12 --window 6 --max-negative-prefixes 8 `
  --bootstrap-replicates 500 --bootstrap-seed 20260807 `
  --no-ablations
```

## Train and evaluate one model

For a quick single-model run after data preparation:

```powershell
.\.venv\Scripts\python.exe -m agenttripwire train `
  --train data\real\terminalbench\train.jsonl `
  --valid data\real\terminalbench\valid.jsonl `
  --model-out artifacts\tripwire_model.json `
  --targets terminal_outcome `
  --epochs 8 --learning-rate 0.05 --l2 0.001 --seed 13

.\.venv\Scripts\python.exe -m agenttripwire evaluate `
  --data data\real\terminalbench\test.jsonl `
  --model artifacts\tripwire_model.json `
  --targets terminal_outcome
```

Use `study`, rather than a single-model run, for publication-level comparisons.

## Evaluation safeguards

- Features are computed from completed prefix steps `[0,t)` only.
- Normalization is fitted on training prefixes only.
- Calibration and alert thresholds are selected on validation data only.
- Real-data splits are disjoint by declared task or repository group.
- Random-seed variability is reported separately from held-out-group bootstrap uncertainty.
- Terminal non-success is kept distinct from failure onset and irrecoverability onset.
- Missing onset labels remain missing and are never inferred from terminal reward.

See `docs/evaluation_semantics.md` for precise definitions and `docs/annotation_protocol.md` for the requirements of a stronger adjudicated follow-up study.
