import mlflow
import mlflow.sklearn
import pandas as pd

from mlflow.models import infer_signature
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

TRACKING_URI = "sqlite:///mlflow.db"
EXPERIMENT_NAME = "W11D3_Model_Serving_REST_API"
MODEL_NAME = "W11D3_Cancer_Classifier"

def load_data():
    dataset = load_breast_cancer(as_frame=True)
    X = dataset.data
    y = dataset.target

    return train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

def train_model(C=1.0, max_iter=500):
    X_train, X_test, y_train, y_test = load_data()

    model = Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(
            C=C, max_iter=max_iter, solver="liblinear"
        ))
    ])

    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    metrics = {
        "accuracy": accuracy_score(y_test, predictions),
        "precision": precision_score(y_test, predictions),
        "recall": recall_score(y_test, predictions),
        "f1_score": f1_score(y_test, predictions)
    }

    return model, X_train, X_test, y_train, metrics

def run_experiments():
    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)

    configurations = [
        {"C": 0.01, "max_iter": 200},
        {"C": 0.1, "max_iter": 300},
        {"C": 1.0, "max_iter": 500},
        {"C": 10.0, "max_iter": 700},
        {"C": 100.0, "max_iter": 1000}
    ]

    for config in configurations:
        model, X_train, X_test, y_train, metrics = train_model(**config)

        with mlflow.start_run(run_name=f"C_{config['C']}") as run:
            mlflow.log_params(config)
            mlflow.log_metrics(metrics)

            signature = infer_signature(X_train, model.predict(X_train))

            mlflow.sklearn.log_model(
                model,
                artifact_path="model",
                signature=signature,
                input_example=X_test.head(2)
            )

            print(
                f"Run: {run.info.run_id} | "
                f"C={config['C']} | F1={metrics['f1_score']:.4f}"
            )

if __name__ == "__main__":
    run_experiments()
