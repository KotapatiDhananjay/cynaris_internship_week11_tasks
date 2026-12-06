from typing import TypedDict, List
from langgraph.graph import StateGraph, START, END

from src.rag_pipeline import build_vectorstore, retrieve_context
from src.crew_agents import create_answer_agent, generate_answer

class RAGState(TypedDict):
    question: str
    contexts: List[str]
    answer: str

def build_workflow():
    vectorstore = build_vectorstore()
    agent = create_answer_agent()

    def retrieve_node(state: RAGState):
        documents = retrieve_context(
            vectorstore,
            state["question"],
            k=3
        )
        return {
            "contexts": [doc.page_content for doc in documents]
        }

    def generate_node(state: RAGState):
        context = "\n\n".join(state["contexts"])
        answer = generate_answer(
            agent,
            state["question"],
            context
        )
        return {"answer": answer}

    graph = StateGraph(RAGState)

    graph.add_node("retrieve", retrieve_node)
    graph.add_node("generate", generate_node)

    graph.add_edge(START, "retrieve")
    graph.add_edge("retrieve", "generate")
    graph.add_edge("generate", END)

    return graph.compile()

def run_question(workflow, question):
    return workflow.invoke({
        "question": question,
        "contexts": [],
        "answer": ""
    })
