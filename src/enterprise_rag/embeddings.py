from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import time


class EmbeddingModel:
    """Gemini Embedding 2 wrapper using task-specific RAG prefixes."""

    def __init__(
        self,
        model_name: str = "gemini-embedding-2",
        output_dimensionality: int = 768,
        max_retries: int = 3,
        cache_path: str = "artifacts/gemini_embedding_cache.json",
    ) -> None:
        self.model_name = model_name
        self.output_dimensionality = output_dimensionality
        self.max_retries = max_retries
        self.cache_path = Path(cache_path)
        self._cache: dict[str, list[float]] | None = None
        self._gemini_client = None

    def embed(self, texts: list[str]) -> list[list[float]]:
        return self.embed_documents(texts)

    def embed_documents(self, texts: list[str], titles: list[str] | None = None) -> list[list[float]]:
        prepared = [
            prepare_document(text, title=titles[index] if titles else None)
            for index, text in enumerate(texts)
        ]
        return self._embed_prepared(prepared)

    def embed_query(self, query: str, task: str = "question answering") -> list[float]:
        return self._embed_prepared([prepare_query(query, task=task)])[0]

    def _embed_prepared(self, texts: list[str]) -> list[list[float]]:
        client = self._get_gemini_client()
        return [self._embed_one_with_gemini(client, text) for text in texts]

    def _get_gemini_client(self):
        if self._gemini_client is not None:
            return self._gemini_client
        api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
        if not api_key:
            raise RuntimeError("Gemini embeddings require GEMINI_API_KEY or GOOGLE_API_KEY in .env.")
        from google import genai

        self._gemini_client = genai.Client(api_key=api_key)
        return self._gemini_client

    def _embed_one_with_gemini(self, client: object, text: str) -> list[float]:
        cache_key = self._cache_key(text)
        cache = self._load_cache()
        if cache_key in cache:
            return cache[cache_key]

        for attempt in range(self.max_retries + 1):
            try:
                result = client.models.embed_content(
                    model=self.model_name,
                    contents=text,
                    config={"output_dimensionality": self.output_dimensionality},
                )
                vector = _coerce_embedding_values(result.embeddings[0])
                cache[cache_key] = vector
                self._save_cache()
                return vector
            except Exception as exc:
                if not _is_quota_error(exc) or attempt >= self.max_retries:
                    raise RuntimeError(_friendly_embedding_error(exc)) from exc
                time.sleep(_retry_delay_seconds(exc))

        raise RuntimeError("Gemini embedding failed after retries.")

    def _cache_key(self, text: str) -> str:
        payload = f"{self.model_name}|{self.output_dimensionality}|{text}"
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def _load_cache(self) -> dict[str, list[float]]:
        if self._cache is not None:
            return self._cache
        if not self.cache_path.exists():
            self._cache = {}
            return self._cache
        try:
            self._cache = json.loads(self.cache_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            self._cache = {}
        return self._cache

    def _save_cache(self) -> None:
        if self._cache is None:
            return
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.cache_path.write_text(json.dumps(self._cache), encoding="utf-8")


def prepare_query(content: str, task: str = "question answering") -> str:
    return f"task: {task} | query: {content}"


def prepare_document(content: str, title: str | None = None) -> str:
    safe_title = title or "none"
    return f"title: {safe_title} | text: {content}"


def _coerce_embedding_values(embedding: object) -> list[float]:
    values = getattr(embedding, "values", embedding)
    return [float(value) for value in values]


def _is_quota_error(exc: Exception) -> bool:
    message = str(exc)
    return "429" in message or "RESOURCE_EXHAUSTED" in message


def _retry_delay_seconds(exc: Exception) -> float:
    message = str(exc)
    match = re.search(r"retry in ([0-9.]+)s", message, flags=re.IGNORECASE)
    if match:
        return min(float(match.group(1)) + 1.0, 65.0)
    match = re.search(r"retryDelay['\"]?: ['\"]?([0-9.]+)s", message)
    if match:
        return min(float(match.group(1)) + 1.0, 65.0)
    return 20.0


def _friendly_embedding_error(exc: Exception) -> str:
    if _is_quota_error(exc):
        return (
            "Gemini embedding quota was exhausted while building the index. "
            "Please wait about a minute and click Build index again. Already-created "
            "embeddings are cached locally, so retrying will continue with fewer API calls."
        )
    return f"Gemini embedding failed: {type(exc).__name__}: {exc}"
