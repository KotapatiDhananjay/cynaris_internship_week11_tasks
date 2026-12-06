
import mlflow
from mlflow import MlflowClient

from src.train import EXPERIMENT_NAME


MODEL_NAME = "W11D1_Best_Cancer_Classifier"

client = MlflowClient()

experiment = client.get_experiment_by_name(EXPERIMENT_NAME)

if experiment is None:
    raise RuntimeError("Experiment not found. Run compare_experiments.py first.")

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
