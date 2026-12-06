
# W11D2 - MLflow Model Registry & Versioning

## Objective
Implement MLflow experiment tracking, model registration,
versioning and model serving using Scikit-learn.

## Technology Stack
- Python
- Scikit-learn
- MLflow
- Pandas
- NumPy
- Pytest

## Dataset
Breast Cancer Wisconsin dataset from Scikit-learn.

## Implementation
1. Train Logistic Regression classifier.
2. Log parameters, metrics and model artifacts.
3. Execute five hyperparameter experiments.
4. Compare experiments using F1-score.
5. Register the best-performing model.
6. Create an additional model version.
7. Assign the champion alias.
8. Load the registered model.
9. Serve the model through MLflow REST API.

## Model Registry
Model name: W11D2_Cancer_Classifier

Champion alias: Best-performing registered version.

## Run Instructions

```powershell
pip install -r requirements.txt

python -m src.compare_experiments

python -m src.register_model

python -m src.version_model

mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000
```

## Model Evaluation
Models are compared using:
- Accuracy
- Precision
- Recall
- F1-score

## Learning Outcomes
- MLflow tracking
- Model Registry
- Model versioning
- Model aliases
- Model loading
- Model deployment
