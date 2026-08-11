# Evaluation semantics

## Split integrity

Before fitting any model, the study audit checks that episode identifiers are unique within each partition and disjoint across train, validation, and test. Every non-synthetic trajectory must also declare a non-empty `metadata.split_group`. A declared group - such as a task, repository, website domain, or other near-duplicate family - may occur in only one partition. The audit records both identifier and declared-group overlap counts and aborts on either kind of overlap.

## Alert timing

For an event at action index $e$ and a reported horizon $H$, `any_prior_warning_recall` counts an episode when at least one alert occurs at or before $e$. This is an operational early-warning measure and may include alerts more than $H$ actions before the event. `timely_event_recall` is the horizon-correct measure: it counts an episode only when an alert occurs at a decision index $t$ satisfying $t \le e < t + H$. Mean lead actions are reported separately for all prior warnings and for horizon-timely warnings. Alert thresholds are selected on validation data only using the explicitly named any-prior-warning utility; test labels are never used for threshold selection.
## Probability constraints

For a fixed target and decision point, the reported probability of an event within
$H$ actions is projected to be non-decreasing as $H$ grows. No ordering is
imposed between distinct onset targets. In particular, an irrecoverability onset
can be within the next action after a failure onset has already fallen outside
that horizon; clamping irrecoverability risk by failure-onset risk would
therefore be incorrect.
## Uncertainty and method comparisons

The `summary` section reports the mean and sample standard deviation across
random model seeds on one fixed test split. These values describe optimization
variation, not population-level confidence intervals.

`heldout_group_bootstrap` separately reports deterministic percentile intervals
from resampling declared held-out `metadata.split_group` values with
replacement. Every action-level decision from a sampled group is retained,
preserving within-trajectory/task dependence. Synthetic fixtures fall back to
their `example_id` because each is independently generated. Before resampling,
aligned action scores are averaged across the reported model seeds. Paired
method differences use the same bootstrap group draws for both methods and are
oriented as `tripwire - comparator`; positive AUROC/AP differences favour
TripWire, while negative Brier/ECE differences favour TripWire.