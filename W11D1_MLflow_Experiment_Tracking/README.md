
# W11D1 - MLflow Experiment Tracking

## Objective
Implement MLflow experiment tracking and model registration
using a Scikit-learn classification model.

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
1. Train Logistic Regression model.
2. Log parameters using MLflow.
3. Log accuracy, precision, recall and F1-score.
4. Store trained model artifacts.
5. Execute five hyperparameter experiments.
6. Compare experiments using MLflow UI.
7. Register the best model.
8. Load the registered model.

## Run Instructions

```powershell
pip install -r requirements.txt

python -m src.compare_experiments

mlflow ui --port 5000

python -m src.register_model

python -m pytest tests -v
```

## Model Evaluation
The best experiment is selected using F1-score.

## Learning Outcomes
- MLflow experiment tracking
- Hyperparameter comparison
- Model artifact logging
- MLflow Model Registry
- Model loading and serving
