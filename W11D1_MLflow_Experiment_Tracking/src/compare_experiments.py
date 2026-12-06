
import mlflow

from src.train import train_model, EXPERIMENT_NAME


mlflow.set_experiment(EXPERIMENT_NAME)

experiments = [
    {"C": 0.01, "max_iter": 200, "solver": "liblinear"},
    {"C": 0.1, "max_iter": 300, "solver": "liblinear"},
    {"C": 1.0, "max_iter": 500, "solver": "liblinear"},
    {"C": 10.0, "max_iter": 500, "solver": "lbfgs"},
    {"C": 100.0, "max_iter": 700, "solver": "lbfgs"}
]

for index, params in enumerate(experiments, start=1):

    print(f"\nRunning Experiment {index}")
    train_model(**params)

print("\nAll five experiments completed successfully.")
