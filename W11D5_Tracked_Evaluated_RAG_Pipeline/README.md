# W11D5 - Tracked and Evaluated RAG Pipeline

## Objective
Integrate CrewAI, LangGraph, ChromaDB, Ollama, MLflow, Ragas and MLOps practices into one local RAG application.

## Workflow
1. Load and split the knowledge base.
2. Generate embeddings using Ollama.
3. Store chunks in ChromaDB.
4. Retrieve relevant context.
5. Generate grounded answers through a CrewAI agent.
6. Orchestrate retrieval and generation with LangGraph.
7. Track parameters and artifacts in MLflow.
8. Evaluate answers with Ragas.
9. Run automated tests.

## Setup
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt

## Run
python -m src.tracking
python -m src.evaluation
python -m pytest tests -v

## Local models
- qwen2.5:3b
- nomic-embed-text

## MLflow UI
mlflow ui --backend-store-uri ./mlruns --port 5000
