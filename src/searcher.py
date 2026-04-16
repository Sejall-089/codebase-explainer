import os
from typing import Any, Dict, List

from dotenv import load_dotenv
from groq import Groq


load_dotenv()


SYSTEM_PROMPT = """You are an expert code assistant that helps developers
understand unfamiliar codebases.

You will be given relevant code chunks from a repository and a question.
Answer the question based ONLY on the provided code chunks.
Cite sources inline using this format: [file_path:start_line-end_line].
For each point you make, mention the file name and line numbers.
If the answer cannot be found in the provided chunks, say so clearly.
Do not guess or hallucinate code that is not shown."""

try:
    from src.embedder import (
        DEFAULT_EMBEDDING_MODEL,
        _validate_table_name,
        get_embedding_model,
        get_neon_connection,
    )
except ModuleNotFoundError:
    from embedder import (
        DEFAULT_EMBEDDING_MODEL,
        _validate_table_name,
        get_embedding_model,
        get_neon_connection,
    )


def search_codebase(
    question: str,
    repo_name: str,
    top_k: int = 5,
    table_name: str = "code_embeddings",
    model_name: str = DEFAULT_EMBEDDING_MODEL,
) -> List[Dict[str, Any]]:
    """Search a repo's stored code chunks using cosine similarity in Neon."""
    if not question.strip():
        raise ValueError("question cannot be empty.")
    if not repo_name.strip():
        raise ValueError("repo_name cannot be empty.")
    if top_k <= 0:
        raise ValueError("top_k must be greater than 0.")

    table_identifier = _validate_table_name(table_name)
    model = get_embedding_model(model_name)
    question_embedding = model.encode(question, normalize_embeddings=True).tolist()

    with get_neon_connection() as connection:
        with connection.cursor() as cursor:
            cursor.execute(
                f"""
                SELECT
                    file_path,
                    start_line,
                    end_line,
                    chunk,
                    1 - (embedding <=> %s::vector) AS similarity
                FROM {table_identifier}
                WHERE repo_name = %s
                ORDER BY embedding <=> %s::vector
                LIMIT %s
                """,
                (question_embedding, repo_name, question_embedding, top_k),
            )
            rows = cursor.fetchall()

    return [
        {
            "file_path": row["file_path"],
            "start_line": row["start_line"],
            "end_line": row["end_line"],
            "chunk": row["chunk"],
            "similarity": float(row["similarity"]),
        }
        for row in rows
    ]


def _build_codebase_prompt(
    question: str,
    repo_name: str,
    chunks: List[Dict[str, Any]]
) -> str:
    """Build the user message — question + code context only."""
    context_sections = []
    for index, chunk in enumerate(chunks, start=1):
        context_sections.append(
            "\n".join([
                f"Context {index}",
                f"File: {chunk['file_path']}",
                f"Lines: {chunk['start_line']}-{chunk['end_line']}",
                "Code:",
                chunk["chunk"],
            ])
        )

    context_text = (
        "\n\n".join(context_sections)
        if context_sections
        else "No relevant code context found."
    )

    # Clean separation — question first, context second
    return f"Repository: {repo_name}\n\nQuestion: {question}\n\nCode context:\n{context_text}"

def ask_codebase(
    question: str,
    repo_name: str,
    top_k: int = 5,
    table_name: str = "code_embeddings",
    embedding_model_name: str = DEFAULT_EMBEDDING_MODEL,
    groq_model: str = "llama-3.1-8b-instant",
) -> str:
    """Answer a codebase question using retrieved chunks and a Groq LLM."""
    groq_api_key = os.getenv("GROQ_API_KEY")
    if not groq_api_key:
        raise ValueError("Missing GROQ_API_KEY in .env.")

    chunks = search_codebase(
        question=question,
        repo_name=repo_name,
        top_k=top_k,
        table_name=table_name,
        model_name=embedding_model_name,
    )
    if not chunks:
        return f"No relevant code chunks found for repo '{repo_name}'."

    client = Groq(api_key=groq_api_key)
    prompt = _build_codebase_prompt(question=question, repo_name=repo_name, chunks=chunks)

    response = client.chat.completions.create(
        model=groq_model,
        messages=[
            {
                "role": "system",
                "content": SYSTEM_PROMPT,
            },
            {
                "role": "user",
                "content": prompt,
            },
        ],
        temperature=0.2,
    )

    answer = response.choices[0].message.content
    if not answer:
        raise ValueError("Groq returned an empty response.")

    return answer


if __name__ == "__main__":
    answer = ask_codebase(
        question="what does DemoService do?",
        repo_name="lydtechconsulting/kafka-transactions",
    )
    #print(answer)
    
    results = search_codebase(
    question="what does DemoService do?",
    repo_name="lydtechconsulting/kafka-transactions",
    top_k=5
    )
    
    for r in results:
        print(f"{r['similarity']:.3f} — {r['file_path']}")
