# W11D4 - RAG Evaluation with Ragas

## Objective
Build a LangChain and ChromaDB RAG pipeline, generate ten Q&A pairs, evaluate with four Ragas metrics and optimise retrieval.

## Stack
- LangChain
- ChromaDB
- Ragas
- Ollama
- Qwen 2.5 3B
- nomic-embed-text
- Python

## Run
python -m src.generate_qa
python -m src.evaluate_rag
python -m pytest tests -v

## Evaluation metrics
- Faithfulness
- Answer relevancy
- Context precision
- Context recall

## Optimisation
The script identifies the lowest baseline metric and changes retrieval k or chunk size before evaluating again.

## Evidence
All generated QA pairs, per-question scores and baseline-versus-optimised results are saved in outputs.
