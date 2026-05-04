from __future__ import annotations

from dataclasses import asdict
import json
import math
from pathlib import Path

from .schema import Chunk, RetrievalResult


class JsonVectorStore:
    def __init__(self) -> None:
        self._items: list[tuple[Chunk, list[float]]] = []

    def add(self, chunks: list[Chunk], embeddings: list[list[float]]) -> None:
        if len(chunks) != len(embeddings):
            raise ValueError("chunks and embeddings must have the same length")
        self._items.extend(zip(chunks, embeddings))

    def search(self, query_embedding: list[float], top_k: int = 4) -> list[RetrievalResult]:
        scored = [
            RetrievalResult(chunk=chunk, score=cosine_similarity(query_embedding, embedding))
            for chunk, embedding in self._items
        ]
        return sorted(scored, key=lambda result: result.score, reverse=True)[:top_k]

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = [
            {"chunk": asdict(chunk), "embedding": embedding}
            for chunk, embedding in self._items
        ]
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "JsonVectorStore":
        store = cls()
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        for item in payload:
            store._items.append((Chunk(**item["chunk"]), item["embedding"]))
        return store

    @property
    def size(self) -> int:
        return len(self._items)


def cosine_similarity(left: list[float], right: list[float]) -> float:
    if not left or not right or len(left) != len(right):
        return 0.0
    numerator = sum(a * b for a, b in zip(left, right))
    left_norm = math.sqrt(sum(a * a for a in left))
    right_norm = math.sqrt(sum(b * b for b in right))
    if left_norm == 0 or right_norm == 0:
        return 0.0
    return numerator / (left_norm * right_norm)
