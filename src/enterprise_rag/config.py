from __future__ import annotations

from dataclasses import dataclass
import os


def _int_env(name: str, default: int) -> int:
    raw_value = os.getenv(name)
    if raw_value is None:
        return default
    try:
        return int(raw_value)
    except ValueError:
        return default


@dataclass(frozen=True)
class AppConfig:
    gemini_generation_model: str = os.getenv("GEMINI_GENERATION_MODEL", "gemini-2.5-flash")
    gemini_embedding_model: str = os.getenv("GEMINI_EMBEDDING_MODEL", "gemini-embedding-2")
    gemini_output_dimensionality: int = _int_env("GEMINI_OUTPUT_DIMENSIONALITY", 768)
    gemini_embedding_max_retries: int = _int_env("GEMINI_EMBEDDING_MAX_RETRIES", 3)
    gemini_embedding_cache_path: str = os.getenv(
        "GEMINI_EMBEDDING_CACHE_PATH",
        "artifacts/gemini_embedding_cache.json",
    )
    chunk_size: int = _int_env("RAG_CHUNK_SIZE", 900)
    chunk_overlap: int = _int_env("RAG_CHUNK_OVERLAP", 150)
    top_k: int = _int_env("RAG_TOP_K", 4)
    max_new_tokens: int = _int_env("RAG_MAX_NEW_TOKENS", 450)


DEFAULT_SYSTEM_PROMPT = """You are an enterprise document intelligence assistant.
Answer only from the retrieved context. If the context does not contain the
answer, say that the uploaded documents do not provide enough information.
Return valid GitHub-flavored Markdown. Prefer short headings, bullet points,
tables, or numbered steps when they make the answer easier to read. Cite sources
inline using the provided source numbers, for example: [Source 1]."""
