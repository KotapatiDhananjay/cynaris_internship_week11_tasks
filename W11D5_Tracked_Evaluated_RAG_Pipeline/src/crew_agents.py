from crewai import Agent, Task, Crew, Process, LLM

def create_answer_agent():
    local_llm = LLM(
        model="ollama/qwen2.5:3b",
        base_url="http://localhost:11434",
        temperature=0
    )

    return Agent(
        role="Grounded RAG Question Answering Specialist",
        goal="Answer questions accurately using only the retrieved context",
        backstory=(
            "You are a careful knowledge assistant. "
            "You never invent facts and use only supplied source context."
        ),
        llm=local_llm,
        verbose=False,
        allow_delegation=False
    )

def generate_answer(agent, question, context):
    task = Task(
        description=f"""
Answer the following question using ONLY the supplied context.

Question:
{question}

Retrieved context:
{context}

Instructions:
- Give a direct and concise answer.
- Do not invent information.
- If the context is insufficient, state that clearly.
""",
        expected_output="A concise factual answer grounded in the retrieved context.",
        agent=agent
    )

    crew = Crew(
        agents=[agent],
        tasks=[task],
        process=Process.sequential,
        verbose=False
    )

    result = crew.kickoff()
    return str(result)
