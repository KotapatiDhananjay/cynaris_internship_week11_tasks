import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_FILE = PROJECT_ROOT / "data" / "knowledge_base.txt"
OUTPUT_FILE = PROJECT_ROOT / "outputs" / "qa_pairs.json"

QA_PAIRS = [
    {
        "question": "What is Retrieval Augmented Generation?",
        "ground_truth": "Retrieval Augmented Generation combines information retrieval with a language model. A retriever finds relevant documents and supplies them to the language model to generate an answer."
    },
    {
        "question": "What are the main stages of a RAG pipeline?",
        "ground_truth": "The main stages are document loading, text splitting, embedding generation, vector storage and retrieval, and answer generation."
    },
    {
        "question": "What is document chunking?",
        "ground_truth": "Document chunking divides long documents into smaller pieces so that relevant information can be retrieved more effectively."
    },
    {
        "question": "Why is chunk overlap useful?",
        "ground_truth": "Chunk overlap preserves information at the boundaries between adjacent chunks and helps prevent important context from being lost."
    },
    {
        "question": "What are embeddings in a RAG system?",
        "ground_truth": "Embeddings convert text into numerical vectors. Similar meanings are represented by vectors that are close in the embedding space."
    },
    {
        "question": "What is ChromaDB used for?",
        "ground_truth": "ChromaDB is a vector database that stores embeddings and associated documents and supports similarity search."
    },
    {
        "question": "What does retrieval top k control?",
        "ground_truth": "Retrieval k controls how many document chunks are returned for a question. A small value can miss useful information, while a large value can introduce irrelevant information."
    },
    {
        "question": "What is faithfulness in Ragas?",
        "ground_truth": "Faithfulness measures whether claims in a generated answer are supported by the retrieved context. A high score indicates fewer unsupported claims."
    },
    {
        "question": "What is the difference between context precision and context recall?",
        "ground_truth": "Context precision evaluates the relevance and ranking of retrieved chunks. Context recall evaluates whether the retrieved context contains the information needed to answer the reference question."
    },
    {
        "question": "How can a RAG pipeline be optimised?",
        "ground_truth": "A RAG pipeline can be optimised by changing chunk size, chunk overlap, embedding models and retrieval k, then comparing evaluation metrics."
    }
]

def main():
    if not DATA_FILE.exists():
        raise FileNotFoundError(DATA_FILE)

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_FILE.write_text(
        json.dumps(QA_PAIRS, indent=4),
        encoding="utf-8"
    )

    print(f"Generated {len(QA_PAIRS)} Q&A pairs.")
    print(f"Saved to: {OUTPUT_FILE}")

if __name__ == "__main__":
    main()
