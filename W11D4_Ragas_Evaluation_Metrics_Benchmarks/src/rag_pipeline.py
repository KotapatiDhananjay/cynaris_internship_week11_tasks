from pathlib import Path

from langchain_chroma import Chroma
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

ROOT = Path(__file__).resolve().parent.parent
DATA_FILE = ROOT / "data" / "knowledge_base.txt"

LLM_MODEL = "qwen2.5:3b"
EMBEDDING_MODEL = "nomic-embed-text"

def get_embeddings():
    return OllamaEmbeddings(model=EMBEDDING_MODEL)

def build_vectorstore(chunk_size=750, chunk_overlap=100, collection_name="rag_baseline"):
    text = DATA_FILE.read_text(encoding="utf-8")

    document = Document(
        page_content=text,
        metadata={"source": "knowledge_base.txt"}
    )

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap
    )

    chunks = splitter.split_documents([document])

    persist_dir = ROOT / f".chroma_{collection_name}"

    if persist_dir.exists():
        import shutil
        shutil.rmtree(persist_dir)

    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=get_embeddings(),
        persist_directory=str(persist_dir),
        collection_name=collection_name
    )

    return vectorstore

def answer_question(vectorstore, question, k=2):
    retriever = vectorstore.as_retriever(
        search_kwargs={"k": k}
    )

    documents = retriever.invoke(question)
    contexts = [doc.page_content for doc in documents]

    context_text = "\n\n".join(contexts)

    prompt = f"""
You are a factual question-answering assistant.

Answer the question using ONLY the supplied context.
Do not invent facts.
Give a short, direct answer.
If the context does not contain the answer, say that the information is unavailable.

Context:
{context_text}

Question:
{question}

Answer:
"""

    llm = ChatOllama(
        model=LLM_MODEL,
        temperature=0
    )

    response = llm.invoke(prompt)

    return {
        "answer": response.content,
        "contexts": contexts
    }
