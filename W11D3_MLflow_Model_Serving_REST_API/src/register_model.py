import mlflow
from mlflow.tracking import MlflowClient

from src.train import (
    TRACKING_URI,
    EXPERIMENT_NAME,
    MODEL_NAME
)

mlflow.set_tracking_uri(TRACKING_URI)
client = MlflowClient()

experiment = client.get_experiment_by_name(EXPERIMENT_NAME)

if experiment is None:
    raise RuntimeError("Experiment not found. Run training first.")

runs = client.search_runs(
    experiment_ids=[experiment.experiment_id],
    order_by=["metrics.f1_score DESC"],
    max_results=1
)

if not runs:
    raise RuntimeError("No experiment runs found.")

best_run = runs[0]
model_uri = f"runs:/{best_run.info.run_id}/model"

registered = mlflow.register_model(
    model_uri=model_uri,
    name=MODEL_NAME
)

client.set_registered_model_alias(
    MODEL_NAME,
    "champion",
    registered.version
)

loaded_model = mlflow.sklearn.load_model(
    f"models:/{MODEL_NAME}@champion"
)

print("Best run:", best_run.info.run_id)
print("Best F1:", best_run.data.metrics["f1_score"])
print("Registered model:", registered.name)
print("Model version:", registered.version)
print("Alias: champion")
print("Model loaded successfully:", loaded_model is not None)
