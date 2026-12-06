from pathlib import Path
from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

ROOT = Path(__file__).resolve().parent.parent
DATA_FILE = ROOT / "data" / "knowledge_base.txt"
DB_DIR = ROOT / ".chroma"

def build_vectorstore():
    text = DATA_FILE.read_text(encoding="utf-8")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=80
    )

    documents = splitter.split_documents([
        Document(
            page_content=text,
            metadata={"source": "knowledge_base.txt"}
        )
    ])

    embeddings = OllamaEmbeddings(model="nomic-embed-text")

    if DB_DIR.exists():
        import shutil
        shutil.rmtree(DB_DIR)

    return Chroma.from_documents(
        documents=documents,
        embedding=embeddings,
        persist_directory=str(DB_DIR),
        collection_name="w11d5_rag"
    )

def retrieve_context(vectorstore, question, k=3):
    retriever = vectorstore.as_retriever(
        search_kwargs={"k": k}
    )
    return retriever.invoke(question)
