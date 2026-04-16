import os
import re
from typing import Any, Dict, List, Optional, Sequence

from dotenv import load_dotenv
from pgvector.psycopg import register_vector
from psycopg import connect
from psycopg.rows import dict_row
from sentence_transformers import SentenceTransformer
from contextlib import contextmanager


load_dotenv()


MIN_CHUNK_TOKENS = 300
MAX_CHUNK_TOKENS = 500
CHUNK_OVERLAP_TOKENS = 50
TARGET_CHUNK_TOKENS = 400
DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def _tokenize_text(text: str) -> List[str]:
    """Approximate tokens with whitespace and punctuation-aware splitting."""
    return re.findall(r"\w+|[^\w\s]", text, re.UNICODE)


def _detokenize_text(tokens: List[str]) -> str:
    """Rebuild text from approximate tokens in a readable way."""
    text = ""

    for token in tokens:
        if not text:
            text = token
            continue

        if re.match(r"[^\w\s]", token):
            text += token
        elif text[-1] in "([{":
            text += token
        else:
            text += f" {token}"

    return text


def _token_count(text: str) -> int:
    return len(_tokenize_text(text))


def chunk_code_text(
    text: str,
    min_tokens: int = MIN_CHUNK_TOKENS,
    max_tokens: int = MAX_CHUNK_TOKENS,
    overlap_tokens: int = CHUNK_OVERLAP_TOKENS,
    target_tokens: int = TARGET_CHUNK_TOKENS,
) -> List[Dict[str, Any]]:
    """Split code text into overlapping line-aware chunks sized for embedding."""
    if min_tokens <= 0 or max_tokens <= 0 or overlap_tokens < 0:
        raise ValueError("Chunk sizes must be positive and overlap cannot be negative.")
    if min_tokens > max_tokens:
        raise ValueError("min_tokens cannot be greater than max_tokens.")
    if overlap_tokens >= max_tokens:
        raise ValueError("overlap_tokens must be smaller than max_tokens.")

    lines = text.splitlines()
    if not lines:
        return []

    line_token_counts = [_token_count(line) for line in lines]
    if sum(line_token_counts) <= max_tokens:
        return [
            {
                "chunk": text,
                "start_line": 1,
                "end_line": len(lines),
            }
        ]

    chunks: List[Dict[str, Any]] = []
    start_index = 0

    while start_index < len(lines):
        token_total = 0
        end_index = start_index

        while end_index < len(lines):
            next_total = token_total + line_token_counts[end_index]
            if next_total > max_tokens and token_total >= min_tokens:
                break
            if next_total > max_tokens and token_total > 0:
                break

            token_total = next_total
            end_index += 1

            if token_total >= target_tokens:
                break

        if end_index == start_index:
            end_index += 1

        chunk_lines = lines[start_index:end_index]
        chunks.append(
            {
                "chunk": "\n".join(chunk_lines),
                "start_line": start_index + 1,
                "end_line": end_index,
            }
        )

        if end_index >= len(lines):
            break

        overlap_total = 0
        next_start_index = end_index
        while next_start_index > start_index:
            previous_index = next_start_index - 1
            if overlap_total + line_token_counts[previous_index] > overlap_tokens and overlap_total > 0:
                break
            overlap_total += line_token_counts[previous_index]
            next_start_index = previous_index
            if overlap_total >= overlap_tokens:
                break

        if next_start_index == start_index:
            next_start_index = max(start_index + 1, end_index - 1)

        start_index = next_start_index

    return chunks


def prepare_code_chunks_for_embedding(
    files: List[Dict[str, str]],
    min_tokens: int = MIN_CHUNK_TOKENS,
    max_tokens: int = MAX_CHUNK_TOKENS,
    overlap_tokens: int = CHUNK_OVERLAP_TOKENS,
    target_tokens: int = TARGET_CHUNK_TOKENS,
) -> List[Dict[str, str]]:
    """Convert extracted code files into chunk records ready for embedding and DB storage."""
    chunk_records: List[Dict[str, str]] = []

    for file_info in files:
        filename = file_info["filename"]
        content = file_info["content"]
        chunks = chunk_code_text(
            content,
            min_tokens=min_tokens,
            max_tokens=max_tokens,
            overlap_tokens=overlap_tokens,
            target_tokens=target_tokens,
        )

        for chunk_index, chunk_info in enumerate(chunks):
            chunk_records.append(
                {
                    "chunk_id": f"{filename}::chunk-{chunk_index}",
                    "file_path": filename,
                    "chunk_index": str(chunk_index),
                    "chunk": chunk_info["chunk"],
                    "start_line": str(chunk_info["start_line"]),
                    "end_line": str(chunk_info["end_line"]),
                }
            )

    return chunk_records

_cached_model: Optional[SentenceTransformer] = None

def get_embedding_model(model_name: str = DEFAULT_EMBEDDING_MODEL) -> SentenceTransformer:
    """Load a sentence-transformers embedding model."""
    global _cached_model
    if _cached_model is None:
        _cached_model = SentenceTransformer(model_name)
    return _cached_model


def attach_embeddings_to_chunks(
    chunks: List[Dict[str, str]],
    model: Optional[SentenceTransformer] = None,
    model_name: str = DEFAULT_EMBEDDING_MODEL,
    batch_size: int = 32,
) -> List[Dict[str, Any]]:
    """Generate embeddings for each chunk and attach them to the chunk records."""
    if not chunks:
        return []

    embedding_model = model or get_embedding_model(model_name)
    texts = [chunk["chunk"] for chunk in chunks]
    vectors = embedding_model.encode(texts, batch_size=batch_size, normalize_embeddings=True)

    embedded_chunks: List[Dict[str, Any]] = []
    for chunk, vector in zip(chunks, vectors):
        embedded_chunk = dict(chunk)
        embedded_chunk["embedding"] = vector.tolist()
        embedded_chunk["embedding_model"] = model_name
        embedded_chunks.append(embedded_chunk)

    return embedded_chunks

@contextmanager
def get_neon_connection():
    """Create a Neon Postgres connection from NEON_DATABASE_URL."""
    database_url = os.getenv("NEON_DATABASE_URL")
    if not database_url:
        raise ValueError("Missing NEON_DATABASE_URL in .env.")
    if "://" not in database_url or not database_url.startswith(("postgresql://", "postgres://")):
        raise ValueError(
            "NEON_DATABASE_URL must be a full Postgres connection string, for example "
            "'postgresql://user:password@host/database?sslmode=require'."
        )

    connection = connect(database_url, row_factory=dict_row)
    register_vector(connection)
    try:
        yield connection
    finally:
        connection.close()
    return connection


def ensure_embeddings_table(table_name: str = "code_embeddings") -> None:
    """Create the pgvector extension and embeddings table if they do not exist."""
    table_identifier = _validate_table_name(table_name)

    with get_neon_connection() as connection:
        with connection.cursor() as cursor:
            cursor.execute("CREATE EXTENSION IF NOT EXISTS vector")
            cursor.execute(
                f"""
                CREATE TABLE IF NOT EXISTS {table_identifier} (
                    chunk_id TEXT PRIMARY KEY,
                    repo_name TEXT NOT NULL,
                    file_path TEXT NOT NULL,
                    chunk_index INTEGER NOT NULL,
                    chunk TEXT NOT NULL,
                    start_line INTEGER NOT NULL,
                    end_line INTEGER NOT NULL,
                    embedding_model TEXT NOT NULL,
                    embedding VECTOR(384) NOT NULL,
                    created_at TIMESTAMPTZ DEFAULT NOW()
                )
                """
            )
        connection.commit()


def store_embeddings_in_neon(
    embedded_chunks: Sequence[Dict[str, Any]],
    repo_name: str,
    table_name: str = "code_embeddings",
) -> None:
    """Insert or update embedded chunks in Neon Postgres."""
    if not embedded_chunks:
        return

    table_identifier = _validate_table_name(table_name)
    ensure_embeddings_table(table_name=table_identifier)

    with get_neon_connection() as connection:
        with connection.cursor() as cursor:
            cursor.executemany(
                f"""
                INSERT INTO {table_identifier} (
                    chunk_id,
                    repo_name,
                    file_path,
                    chunk_index,
                    chunk,
                    start_line,
                    end_line,
                    embedding_model,
                    embedding
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (chunk_id) DO UPDATE SET
                    repo_name = EXCLUDED.repo_name,
                    file_path = EXCLUDED.file_path,
                    chunk_index = EXCLUDED.chunk_index,
                    chunk = EXCLUDED.chunk,
                    start_line = EXCLUDED.start_line,
                    end_line = EXCLUDED.end_line,
                    embedding_model = EXCLUDED.embedding_model,
                    embedding = EXCLUDED.embedding
                """,
                [
                    (
                        chunk["chunk_id"],
                        repo_name,
                        chunk["file_path"],
                        int(chunk["chunk_index"]),
                        chunk["chunk"],
                        int(chunk["start_line"]),
                        int(chunk["end_line"]),
                        chunk["embedding_model"],
                        chunk["embedding"],
                    )
                    for chunk in embedded_chunks
                ],
            )
        connection.commit()


def embed_and_store_code_chunks(
    files: List[Dict[str, str]],
    repo_name: str,
    model_name: str = DEFAULT_EMBEDDING_MODEL,
    table_name: str = "code_embeddings",
) -> List[Dict[str, Any]]:
    """Chunk files, generate embeddings, and store them in Neon."""
    chunks = prepare_code_chunks_for_embedding(files)
    embedded_chunks = attach_embeddings_to_chunks(chunks, model_name=model_name)
    store_embeddings_in_neon(embedded_chunks, repo_name=repo_name, table_name=table_name)
    return embedded_chunks


def _validate_table_name(table_name: str) -> str:
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", table_name):
        raise ValueError("table_name must contain only letters, numbers, and underscores.")
    return table_name
