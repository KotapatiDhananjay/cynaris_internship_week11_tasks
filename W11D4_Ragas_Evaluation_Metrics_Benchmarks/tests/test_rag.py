from pathlib import Path
import json

ROOT = Path(__file__).resolve().parent.parent

def test_knowledge_base_exists():
    assert (ROOT / "data" / "knowledge_base.txt").exists()

def test_ten_question_answer_pairs():
    from src.generate_qa import QA_PAIRS

    assert len(QA_PAIRS) == 10

    for item in QA_PAIRS:
        assert item["question"]
        assert item["ground_truth"]

def test_required_metrics():
    from src.evaluate_rag import METRIC_NAMES

    assert set(METRIC_NAMES) == {
        "faithfulness",
        "answer_relevancy",
        "context_precision",
        "context_recall"
    }
