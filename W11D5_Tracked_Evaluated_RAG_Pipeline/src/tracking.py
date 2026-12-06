import json
import mlflow
from pathlib import Path

from src.workflow import build_workflow, run_question

ROOT = Path(__file__).resolve().parent.parent
OUTPUT = ROOT / "outputs"
EVIDENCE = OUTPUT / "evidence"

QUESTIONS = [
    "What is Retrieval Augmented Generation?",
    "What are the main stages of a RAG pipeline?",
    "What is ChromaDB?",
    "What is LangChain used for?",
    "What does LangGraph do?",
    "What is CrewAI?",
    "What is the purpose of Ollama?",
    "What does MLflow track?",
    "What are the four main Ragas metrics?",
    "What does MLOps include?"
]

REFERENCES = [
    "RAG combines information retrieval and language generation.",
    "A RAG pipeline loads documents, splits them, creates embeddings, stores and retrieves chunks, and generates answers.",
    "ChromaDB is a vector database for storing and retrieving text embeddings.",
    "LangChain provides components for document loading, splitting, embeddings, vector stores and language models.",
    "LangGraph represents AI workflows as graphs of nodes and edges.",
    "CrewAI provides agents and tasks that work together to complete objectives.",
    "Ollama runs language models locally.",
    "MLflow tracks parameters, metrics, artifacts and model information.",
    "The four Ragas metrics are faithfulness, answer relevancy, context precision and context recall.",
    "MLOps includes version control, testing, experiment tracking, monitoring, documentation and reproducibility."
]

def main():
    OUTPUT.mkdir(exist_ok=True)
    EVIDENCE.mkdir(parents=True, exist_ok=True)

    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("W11D5_Tracked_Evaluated_RAG")

    workflow = build_workflow()
    records = []

    with mlflow.start_run(run_name="LangGraph_CrewAI_RAG"):
        mlflow.log_param("llm", "qwen2.5:3b")
        mlflow.log_param("embedding", "nomic-embed-text")
        mlflow.log_param("retrieval_k", 3)
        mlflow.log_param("chunk_size", 500)
        mlflow.log_param("workflow", "LangGraph + CrewAI")

        for index, question in enumerate(QUESTIONS):
            result = run_question(workflow, question)

            record = {
                "question": question,
                "answer": result["answer"],
                "contexts": result["contexts"],
                "ground_truth": REFERENCES[index]
            }

            records.append(record)
            print(f"\nQuestion {index + 1}: {question}")
            print("Answer:", result["answer"])

        output_file = OUTPUT / "rag_results.json"
        output_file.write_text(
            json.dumps(records, indent=4),
            encoding="utf-8"
        )

        mlflow.log_artifact(str(output_file))
        mlflow.log_metric("questions_processed", len(records))

        print("\nRAG pipeline completed.")
        print("Results saved:", output_file)

if __name__ == "__main__":
    main()
