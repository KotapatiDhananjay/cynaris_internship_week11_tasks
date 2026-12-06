import json
from pathlib import Path
from datasets import Dataset
import mlflow

from ragas import evaluate
from ragas.metrics import (
    faithfulness,
    answer_relevancy,
    context_precision,
    context_recall
)
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper
from langchain_ollama import ChatOllama, OllamaEmbeddings

ROOT = Path(__file__).resolve().parent.parent
RESULT_FILE = ROOT / "outputs" / "rag_results.json"

def main():
    records = json.loads(
        RESULT_FILE.read_text(encoding="utf-8")
    )

    dataset = Dataset.from_list(records)

    llm = LangchainLLMWrapper(
        ChatOllama(model="qwen2.5:3b", temperature=0)
    )

    embeddings = LangchainEmbeddingsWrapper(
        OllamaEmbeddings(model="nomic-embed-text")
    )

    result = evaluate(
        dataset,
        metrics=[
            faithfulness,
            answer_relevancy,
            context_precision,
            context_recall
        ],
        llm=llm,
        embeddings=embeddings,
        raise_exceptions=False
    )

    df = result.to_pandas()
    df.to_csv(ROOT / "outputs" / "ragas_scores.csv", index=False)

    scores = {}
    for metric in [
        "faithfulness",
        "answer_relevancy",
        "context_precision",
        "context_recall"
    ]:
        scores[metric] = float(df[metric].mean())

    (ROOT / "outputs" / "ragas_summary.json").write_text(
        json.dumps(scores, indent=4),
        encoding="utf-8"
    )

    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("W11D5_Tracked_Evaluated_RAG")

    with mlflow.start_run(run_name="Ragas_Evaluation"):
        for name, value in scores.items():
            mlflow.log_metric(name, value)

        mlflow.log_artifact(
            str(ROOT / "outputs" / "ragas_scores.csv")
        )

    print("RAGAS evaluation results:")
    print(json.dumps(scores, indent=4))

if __name__ == "__main__":
    main()
