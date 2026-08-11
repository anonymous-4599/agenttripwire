from agenttripwire.data.synthetic import generate_synthetic_dataset
from agenttripwire.features import FEATURE_NAMES, extract_features


def test_feature_extractor_returns_expected_names() -> None:
    example = generate_synthetic_dataset(1, seed=3)[0]
    features = extract_features(example, 0)
    assert set(features) == set(FEATURE_NAMES)
    assert features["elapsed_steps"] == 0.0


def test_features_do_not_see_the_action_being_predicted() -> None:
    example = generate_synthetic_dataset(1, seed=4)[0]
    before = extract_features(example, 1)
    example.steps[1].error_type = "irreversible_side_effect"
    example.steps[1].tool_output = "error:irreversible_side_effect"
    after = extract_features(example, 1)
    assert before == after
