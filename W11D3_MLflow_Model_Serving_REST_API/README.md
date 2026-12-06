# W11D3 - MLflow Model Serving and REST API

## Objective
Train and track a scikit-learn model using MLflow, compare five experiments, register the best model and serve it through a REST API.

## Technology
- Python
- Scikit-learn
- MLflow
- Pandas
- NumPy
- Pytest

## Run
1. Install requirements.
2. Run five experiments.
3. Compare experiment results.
4. Register the best model.
5. Serve the champion model using MLflow.
6. Test the REST API.

## Commands

python -m src.train
python -m src.compare_experiments
python -m src.register_model
python -m pytest tests -v

## REST API

mlflow models serve -m "models:/W11D3_Cancer_Classifier@champion" -p 5003 --env-manager local

Endpoint: http://127.0.0.1:5003/invocations
