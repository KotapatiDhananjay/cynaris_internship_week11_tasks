
from src.train import train_model


def test_training_metrics():

    metrics = train_model(
        C=1.0,
        max_iter=300,
        solver="liblinear"
    )

    assert 0 <= metrics["accuracy"] <= 1
    assert 0 <= metrics["precision"] <= 1
    assert 0 <= metrics["recall"] <= 1
    assert 0 <= metrics["f1_score"] <= 1
