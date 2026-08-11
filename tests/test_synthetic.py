from agenttripwire.data.synthetic import generate_synthetic_dataset


def test_synthetic_generator_produces_examples() -> None:
    dataset = generate_synthetic_dataset(8, seed=7)
    assert len(dataset) == 8
    assert all(example.steps for example in dataset)
    assert any(example.failure_step is not None for example in dataset)
