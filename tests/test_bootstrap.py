from agenttripwire.eval.bootstrap import group_cluster_bootstrap


def test_group_cluster_bootstrap_is_deterministic_and_uses_paired_draws() -> None:
    # Every group contains both classes, so every resample can estimate all
    # discrimination metrics while preserving within-group dependence.
    labels = [0, 1, 0, 1, 0, 1]
    groups = ["task-a", "task-a", "task-b", "task-b", "task-c", "task-c"]
    scores = {
        "tripwire": [0.05, 0.95, 0.10, 0.90, 0.15, 0.85],
        "linear_prefix": [0.70, 0.30, 0.60, 0.40, 0.55, 0.45],
    }
    first = group_cluster_bootstrap(labels, scores, groups, replicates=80, seed=77)
    second = group_cluster_bootstrap(labels, scores, groups, replicates=80, seed=77)

    assert first == second
    tripwire_auc = first["method_metrics"]["tripwire"]["roc_auc"]
    difference_auc = first["paired_differences_vs_reference"]["linear_prefix"]["roc_auc"]
    assert tripwire_auc["estimate"] == 1.0
    assert tripwire_auc["bootstrap_valid_replicates"] == 80
    assert difference_auc["estimate"] > 0.0
    assert difference_auc["bootstrap_valid_replicates"] == 80


def test_group_cluster_bootstrap_refuses_to_invent_interval_from_one_group() -> None:
    result = group_cluster_bootstrap(
        [0, 1],
        {"tripwire": [0.1, 0.9]},
        ["only-group", "only-group"],
        replicates=20,
    )
    interval = result["method_metrics"]["tripwire"]["roc_auc"]
    assert interval["estimate"] == 1.0
    assert interval["ci95_percentile_low"] is None
    assert interval["ci95_percentile_high"] is None
    assert interval["bootstrap_valid_replicates"] == 0
