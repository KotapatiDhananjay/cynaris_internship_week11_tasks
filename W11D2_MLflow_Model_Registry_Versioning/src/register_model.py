
import mlflow

from mlflow.tracking import MlflowClient
from src.train import (
    configure_mlflow,
    EXPERIMENT_NAME,
    MODEL_NAME
)


def register_best_model():

    configure_mlflow()

    client = MlflowClient()

    experiment = client.get_experiment_by_name(
        EXPERIMENT_NAME
    )

    if experiment is None:
        raise RuntimeError("Experiment not found.")

    runs = client.search_runs(
        experiment_ids=[experiment.experiment_id],
        order_by=["metrics.f1_score DESC"],
        max_results=100
    )

    if not runs:
        raise RuntimeError("No experiment runs found.")

    best_run = runs[0]

    print("Best Run ID:", best_run.info.run_id)
    print("Best F1 Score:", best_run.data.metrics["f1_score"])

    model_uri = f"runs:/{best_run.info.run_id}/model"

    registered_model = mlflow.register_model(
        model_uri=model_uri,
        name=MODEL_NAME
    )

    print("\nModel registered successfully.")
    print("Model Name:", MODEL_NAME)
    print("Model Version:", registered_model.version)

    loaded_model = mlflow.sklearn.load_model(
        f"models:/{MODEL_NAME}/{registered_model.version}"
    )

    print("\nRegistered model loaded successfully.")

    return registered_model.version


if __name__ == "__main__":
    register_best_model()
