# Fixed configuration selection

This project treats the synthetic corpus as a controlled pilot, not as evidence
of real-world generalisation.  It was nevertheless used once to choose a
prefix-context length before any final synthetic test or public-log study was
run.

## Selection rule

The candidates differed only in the number of completed actions visible at a
decision point: four actions (the original default) versus six actions.  Both
used the same 24-hidden-unit MLP, 30 epochs, learning rate 0.03, L2=0.001,
features, calibration procedure, horizons (1, 3, and 5), and seeds
13, 17, 19, 23, and 29.  Training used `data/synthetic/train.jsonl`; selection
used only `data/synthetic/valid.jsonl`.  The criterion was macro average
precision across the two labelled targets and three horizons, then averaged
over the five initialization seeds.  The test file was not read.

| Context window | Mean validation AP |
| --- | ---: |
| 4 actions | 0.711501 |
| 6 actions | 0.723838 |

The six-action context improved the pre-specified selection criterion by
0.012337.  It is therefore fixed as `TripwireConfig.window=6` for all
subsequent reruns.  No claim of a confidence interval or out-of-sample gain is
made from this selection exercise; final papers must report the resulting test
studies separately and identify this choice as validation-only model
selection.

## TerminalBench development check (protocol implementation verification)

After adding generic observable-text diagnostics and the residual linear path, we
ran a three-seed check on the TerminalBench training/development partitions only
(`artifacts/model_selection/terminalbench_residual_validation.json`). It used
hidden dimension 12, 8 epochs, learning rate 0.05, L2=0.001, window 6, and a
negative-prefix cap of 8. This check deliberately did **not** read the held-out
test partition. It did not show a stable nonlinear advantage over the matched
linear baseline, so it is retained as a development record rather than presented
as a hyperparameter win. The final study keeps that fixed implementation
configuration and reports the held-out comparison without selecting a winner
post hoc.

## Additional validation-only robustness checks

Two later exploratory checks were run on TerminalBench train/validation only and
were **not** permitted to inspect the held-out test split.

1. Capacity/training sweep (`terminalbench_capacity_sweep_validation.json`):
   hidden width 12 versus 24 and 8 versus 16 epochs did not improve the
   seed-13 macro AP beyond the retained 12-width, 8-epoch configuration.
2. Class-balanced-loss sweep (`terminalbench_class_weight_multiseed_validation.json`):
   a positive-class weight of 4 raised three-seed validation macro AP only
   from 0.0450 to 0.0473, but raised macro ECE from 0.0243 to 0.1794 and
   showed substantial seed instability. It was rejected.

The final paper therefore retains the original unweighted configuration and
its already completed held-out study. These files are development records, not
reported test results and must not be presented as independent benchmarks.
