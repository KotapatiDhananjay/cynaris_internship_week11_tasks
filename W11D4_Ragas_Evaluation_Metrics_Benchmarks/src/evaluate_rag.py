import json
from pathlib import Path

from datasets import Dataset
from ragas import evaluate
from ragas.metrics import (
    faithfulness,
    answer_relevancy,
    context_precision,
    context_recall
)
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper
from langchain_ollama import ChatOllama

from src.rag_pipeline import (
    ROOT,
    LLM_MODEL,
    get_embeddings,
    build_vectorstore,
    answer_question
)

QA_FILE = ROOT / "outputs" / "qa_pairs.json"
OUTPUT_DIR = ROOT / "outputs"
METRIC_NAMES = [
    "faithfulness",
    "answer_relevancy",
    "context_precision",
    "context_recall"
]

def prepare_records(k, chunk_size, label):
    qa_pairs = json.loads(QA_FILE.read_text(encoding="utf-8"))

    vectorstore = build_vectorstore(
        chunk_size=chunk_size,
        chunk_overlap=100,
        collection_name=label
    )

    records = []

    for index, qa in enumerate(qa_pairs, start=1):
        result = answer_question(
            vectorstore,
            qa["question"],
            k=k
        )

        records.append({
            "question": qa["question"],
            "answer": result["answer"],
            "contexts": result["contexts"],
            "ground_truth": qa["ground_truth"]
        })

        print(f"{label}: answered {index}/{len(qa_pairs)}")

    return records

def evaluate_records(records, label):
    dataset = Dataset.from_list(records)

    evaluator_model = ChatOllama(
        model=LLM_MODEL,
        temperature=0
    )

    evaluator_llm = LangchainLLMWrapper(evaluator_model)
    evaluator_embeddings = LangchainEmbeddingsWrapper(get_embeddings())

    result = evaluate(
        dataset=dataset,
        metrics=[
            faithfulness,
            answer_relevancy,
            context_precision,
            context_recall
        ],
        llm=evaluator_llm,
        embeddings=evaluator_embeddings,
        raise_exceptions=False
    )

    scores_df = result.to_pandas()
    scores_df.to_csv(
        OUTPUT_DIR / f"{label}_detailed_scores.csv",
        index=False
    )

    averages = {}

    for metric in METRIC_NAMES:
        if metric in scores_df.columns:
            averages[metric] = float(scores_df[metric].mean())
        else:
            averages[metric] = None

    (OUTPUT_DIR / f"{label}_summary.json").write_text(
        json.dumps(averages, indent=4),
        encoding="utf-8"
    )

    print(f"\n{label.upper()} RAGAS SCORES")
    for metric, score in averages.items():
        print(f"{metric}: {score}")

    return averages

def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Baseline: larger chunks and top-2 retrieval
    baseline_records = prepare_records(
        k=2,
        chunk_size=750,
        label="baseline"
    )

    baseline_scores = evaluate_records(
        baseline_records,
        "baseline"
    )

    valid_scores = {
        name: score
        for name, score in baseline_scores.items()
        if score is not None and score == score
    }

    if not valid_scores:
        raise RuntimeError(
            "Ragas returned no valid baseline scores. Check the Ollama model and evaluation output."
        )

    lowest_metric = min(valid_scores, key=valid_scores.get)
    print(f"\nLowest baseline metric: {lowest_metric}")

    # Optimisation based on the lowest metric
    optimized_k = 2
    optimized_chunk_size = 750

    if lowest_metric == "context_recall":
        optimized_k = 4
    elif lowest_metric == "context_precision":
        optimized_k = 1
    else:
        optimized_chunk_size = 450

    print(
        f"Optimisation: chunk_size={optimized_chunk_size}, k={optimized_k}"
    )

    optimized_records = prepare_records(
        k=optimized_k,
        chunk_size=optimized_chunk_size,
        label="optimized"
    )

    optimized_scores = evaluate_records(
        optimized_records,
        "optimized"
    )

    comparison = {
        "lowest_baseline_metric": lowest_metric,
        "baseline_configuration": {
            "chunk_size": 750,
            "retrieval_k": 2
        },
        "optimized_configuration": {
            "chunk_size": optimized_chunk_size,
            "retrieval_k": optimized_k
        },
        "baseline_scores": baseline_scores,
        "optimized_scores": optimized_scores
    }

    (OUTPUT_DIR / "optimization_comparison.json").write_text(
        json.dumps(comparison, indent=4),
        encoding="utf-8"
    )

    print("\nBASELINE VS OPTIMIZED")
    for metric in METRIC_NAMES:
        before = baseline_scores.get(metric)
        after = optimized_scores.get(metric)
        print(f"{metric}: {before} -> {after}")

    print("\nRAGAS EVALUATION FINISHED.")

if __name__ == "__main__":
    main()
