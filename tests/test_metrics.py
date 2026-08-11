from agenttripwire.eval.metrics import average_precision, classification_metrics, roc_auc_score


def test_tied_scores_have_chance_auroc() -> None:
    assert roc_auc_score([0, 1, 0, 1], [0.5, 0.5, 0.5, 0.5]) == 0.5


def test_classification_metrics_are_bounded() -> None:
    metrics = classification_metrics([0, 1, 1], [0.1, 0.8, 0.9])
    assert 0.0 <= metrics["roc_auc"] <= 1.0
    assert 0.0 <= metrics["ece"] <= 1.0
    assert "lead_time" not in metrics


def test_average_precision_is_invariant_to_tie_order() -> None:
    # A constant score contains no ranking information. AP must therefore be
    # the positive prevalence, not an artifact of input order.
    assert average_precision([1, 0, 0, 1], [0.5, 0.5, 0.5, 0.5]) == 0.5
    assert average_precision([0, 1, 1, 0], [0.5, 0.5, 0.5, 0.5]) == 0.5


def test_average_precision_handles_mixed_tie_groups() -> None:
    # At score 0.9, precision is 1/2 and recall rises by 1/2. At score 0.1,
    # precision is 2/4 and recall rises by 1/2, giving AP = 0.5.
    assert average_precision([1, 0, 1, 0], [0.9, 0.9, 0.1, 0.1]) == 0.5