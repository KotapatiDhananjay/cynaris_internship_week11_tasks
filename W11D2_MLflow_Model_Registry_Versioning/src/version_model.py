
import mlflow

from mlflow.tracking import MlflowClient
from src.train import (
    configure_mlflow,
    EXPERIMENT_NAME,
    MODEL_NAME
)


def manage_versions():

    configure_mlflow()

    client = MlflowClient()

    experiment = client.get_experiment_by_name(
        EXPERIMENT_NAME
    )

    runs = client.search_runs(
        experiment_ids=[experiment.experiment_id],
        order_by=["metrics.f1_score DESC"],
        max_results=100
    )

    if len(runs) < 2:
        raise RuntimeError("At least two experiment runs are required.")

    # Find the best and second-best runs
    best_run = runs[0]
    second_best_run = runs[1]

    # Find the registered best model version
    versions = client.search_model_versions(
        f"name='{MODEL_NAME}'"
    )

    best_version = max(
        int(version.version) for version in versions
        if version.run_id == best_run.info.run_id
    )

    # Register second-best experiment as another version
    second_model_uri = (
        f"runs:/{second_best_run.info.run_id}/model"
    )

    new_version = mlflow.register_model(
        model_uri=second_model_uri,
        name=MODEL_NAME
    )

    print("New model version created:", new_version.version)

    # Assign champion alias to the best model
    client.set_registered_model_alias(
        name=MODEL_NAME,
        alias="champion",
        version=str(best_version)
    )

    print("Champion alias assigned successfully.")
    print("Champion version:", best_version)

    # Display registered model versions
    print("\nRegistered Model Versions:")

    for version in client.search_model_versions(
        f"name='{MODEL_NAME}'"
    ):
        print(
            "Version:", version.version,
            "| Run ID:", version.run_id,
            "| Status:", version.status
        )

    # Load champion model
    champion_model = mlflow.sklearn.load_model(
        f"models:/{MODEL_NAME}@champion"
    )

    print("\nChampion model loaded successfully.")


if __name__ == "__main__":
    manage_versions()
