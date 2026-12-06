
import mlflow
import mlflow.sklearn

from mlflow.models import infer_signature
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

TRACKING_URI = "sqlite:///mlflow.db"
EXPERIMENT_NAME = "W11D2_Model_Registry_Versioning"
MODEL_NAME = "W11D2_Cancer_Classifier"


def configure_mlflow():
    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_registry_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)


def train_model(C=1.0, max_iter=300, solver="liblinear"):

    configure_mlflow()

    data = load_breast_cancer()

    X_train, X_test, y_train, y_test = train_test_split(
        data.data,
        data.target,
        test_size=0.2,
        random_state=42,
        stratify=data.target
    )

    model = Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(
            C=C,
            max_iter=max_iter,
            solver=solver,
            random_state=42
        ))
    ])

    with mlflow.start_run() as run:

        model.fit(X_train, y_train)

        predictions = model.predict(X_test)

        metrics = {
            "accuracy": accuracy_score(y_test, predictions),
            "precision": precision_score(y_test, predictions),
            "recall": recall_score(y_test, predictions),
            "f1_score": f1_score(y_test, predictions)
        }

        mlflow.log_params({
            "model": "LogisticRegression",
            "C": C,
            "max_iter": max_iter,
            "solver": solver,
            "dataset": "Breast Cancer Wisconsin"
        })

        mlflow.log_metrics(metrics)

        signature = infer_signature(X_train, model.predict(X_train))

        mlflow.sklearn.log_model(
            sk_model=model,
            artifact_path="model",
            signature=signature,
            input_example=X_train[:5]
        )

        print("\nExperiment completed")
        print("Run ID:", run.info.run_id)
        print("Parameters:", C, max_iter, solver)
        print("Metrics:", metrics)

    return metrics


if __name__ == "__main__":
    train_model()
