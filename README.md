# Cynaris AI/ML Internship – Week 11

## Overview

This repository contains the hands-on tasks completed during Week 11 of the Cynaris AI/ML Internship.

The week focuses on **MLflow, Model Registry, REST API deployment, RAG evaluation, and building an end-to-end tracked RAG pipeline**.

## Technologies Used

- Python
- Scikit-learn
- MLflow
- LangChain
- LangGraph
- CrewAI
- ChromaDB
- Ragas
- Ollama
- Pytest
- Git and GitHub

## Week 11 Tasks

### W11D1 – MLflow Experiment Tracking
- Built a machine learning classification pipeline using the Breast Cancer dataset.
- Used StandardScaler and Logistic Regression.
- Tracked multiple experiments using MLflow.
- Compared model performance and registered the best model.

### W11D2 – MLflow Model Registry and Versioning
- Registered trained models in the MLflow Model Registry.
- Managed model versions.
- Compared experiments and selected a champion model.
- Used model aliases for version management.

### W11D3 – MLflow Model Serving and REST API
- Served a trained ML model using MLflow.
- Created a REST API for model predictions.
- Tested prediction requests using JSON input.
- Explored model deployment and inference.

### W11D4 – Ragas Evaluation Metrics and Benchmarks
- Implemented a Retrieval-Augmented Generation (RAG) pipeline.
- Used LangChain and ChromaDB for document retrieval.
- Created a question-answer evaluation dataset.
- Evaluated the pipeline using Ragas metrics:
  - Faithfulness
  - Answer Relevancy
  - Context Precision
  - Context Recall
- Explored retrieval optimization.

### W11D5 – Tracked and Evaluated RAG Pipeline
- Built an end-to-end RAG pipeline.
- Integrated CrewAI and LangGraph.
- Used ChromaDB for vector storage and retrieval.
- Used Ollama for local language model inference and embeddings.
- Integrated MLflow for experiment tracking.
- Used Ragas to evaluate RAG performance.
- Added automated tests using Pytest.

## Repository Structure

```text
Cynaris_Internship_Week11_Tasks/
│
├── W11D1_MLflow_Experiment_Tracking/
│
├── W11D2_MLflow_Model_Registry_Versioning/
│
├── W11D3_MLflow_Model_Serving_REST_API/
│
├── W11D4_Ragas_Evaluation_Metrics_Benchmarks/
│
├── W11D5_Tracked_Evaluated_RAG_Pipeline/
│
├── .gitignore
└── README.md
```

Each task folder contains its respective implementation, source code, tests, and documentation.

## Installation and Setup

### Prerequisites

- Python 3.10 or later
- Git
- Ollama (required for local LLM tasks)
- Required Python packages listed in each task's `requirements.txt`

### Clone the Repository

```bash
git clone https://github.com/KotapatiDhananjay/cynaris_internship_week11_tasks.git
cd cynaris_internship_week11_tasks
```

### Install Dependencies

Navigate to the required task folder and install its dependencies:

```bash
pip install -r requirements.txt
```

For W11D5, start Ollama and ensure these models are available:

```bash
ollama pull qwen2.5:3b
ollama pull nomic-embed-text
```

## Running the Projects

Run each day's implementation from its respective task folder, following the commands in that folder's README.

For W11D5, the main commands are:

```bash
python -m src.tracking
python -m src.evaluation
python -m pytest tests -v
```

To view the MLflow tracking dashboard for W11D5:

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000
```

Open `http://localhost:5000` in your browser.

## Testing

Pytest is used to validate the implementations.

Run the tests from the relevant task folder:

```bash
python -m pytest tests -v
```

## Key Learning Outcomes

- Experiment tracking with MLflow.
- Model registration and version management.
- Machine learning model serving through REST APIs.
- Building RAG pipelines using LangChain and ChromaDB.
- Evaluating retrieval and generation quality using Ragas.
- Building workflows using LangGraph and CrewAI.
- Tracking RAG experiments and evaluation results.
- Writing automated tests with Pytest.
- Managing projects using Git and GitHub.

## Author

**Kotapati Dhananjay**

B.Tech – Information Technology  
Garden City University

GitHub: [KotapatiDhananjay](https://github.com/KotapatiDhananjay)

## Repository

[GitHub – Cynaris Internship Week 11 Tasks](https://github.com/KotapatiDhananjay/cynaris_internship_week11_tasks)
