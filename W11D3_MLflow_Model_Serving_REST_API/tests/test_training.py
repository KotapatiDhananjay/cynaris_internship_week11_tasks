from src.train import train_model

def test_training_metrics():
    model, X_train, X_test, y_train, metrics = train_model()

    assert model is not None
    assert len(metrics) == 4

    for metric in metrics.values():
        assert 0 <= metric <= 1
