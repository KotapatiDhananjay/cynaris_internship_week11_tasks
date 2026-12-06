import mlflow
from src.train import TRACKING_URI, EXPERIMENT_NAME

mlflow.set_tracking_uri(TRACKING_URI)

experiment = mlflow.get_experiment_by_name(EXPERIMENT_NAME)

if experiment is None:
    raise RuntimeError("Run the experiments before comparing them.")

runs = mlflow.search_runs(
    experiment_ids=[experiment.experiment_id],
    order_by=["metrics.f1_score DESC"]
)

print("\nW11D3 EXPERIMENT COMPARISON")
print(runs[[
    "run_id",
    "params.C",
    "params.max_iter",
    "metrics.accuracy",
    "metrics.f1_score"
]].to_string(index=False))
