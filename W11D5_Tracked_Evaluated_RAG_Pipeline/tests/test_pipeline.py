from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

def test_knowledge_base_exists():
    assert (ROOT / "data" / "knowledge_base.txt").exists()

def test_question_count():
    from src.tracking import QUESTIONS
    assert len(QUESTIONS) == 10

def test_reference_count():
    from src.tracking import REFERENCES
    assert len(REFERENCES) == 10

def test_workflow_module():
    from src.workflow import build_workflow, run_question
    assert callable(build_workflow)
    assert callable(run_question)

def test_required_stack():
    from src import rag_pipeline, crew_agents, workflow, evaluation
    assert rag_pipeline is not None
    assert crew_agents is not None
    assert workflow is not None
    assert evaluation is not None
