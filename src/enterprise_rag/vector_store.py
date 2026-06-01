from __future__ import annotations

import atexit
from pathlib import Path
from threading import RLock

from .embeddings import EmbeddingModel
from .schema import Chunk, RetrievalResult


_QDRANT_CLIENTS: dict[str, object] = {}
_QDRANT_CLIENT_LOCK = RLock()


class QdrantVectorStoreAdapter:
    """Small app-facing adapter around LangChain's Qdrant vector store."""

    def __init__(
        self,
        embedding_model: EmbeddingModel,
        collection_name: str = "enterprise-documents",
        path: str = "artifacts/qdrant_db",
    ) -> None:
        self.embedding_model = embedding_model
        self.collection_name = collection_name
        self.path = Path(path)
        self._client = None
        self._store = None

    def reset(self, vector_size: int) -> None:
        with _QDRANT_CLIENT_LOCK:
            client = self._get_client()
            if self._collection_exists():
                client.delete_collection(collection_name=self.collection_name)

            from qdrant_client.http import models as qdrant_models

            client.create_collection(
                collection_name=self.collection_name,
                vectors_config=qdrant_models.VectorParams(
                    size=vector_size,
                    distance=qdrant_models.Distance.COSINE,
                ),
            )
            self._store = self._create_store()

    def add_chunks(self, chunks: list[Chunk]) -> None:
        if not chunks:
            return
        with _QDRANT_CLIENT_LOCK:
            store = self._get_store()
            store.add_documents([_chunk_to_langchain_document(chunk) for chunk in chunks])

    def search(self, question: str, top_k: int = 4) -> list[RetrievalResult]:
        with _QDRANT_CLIENT_LOCK:
            if not self._collection_exists():
                return []

            store = self._get_store()
            documents_with_scores = store.similarity_search_with_score(question, k=top_k)
        return [
            RetrievalResult(
                chunk=_langchain_document_to_chunk(document),
                score=float(score),
            )
            for document, score in documents_with_scores
        ]

    @property
    def size(self) -> int:
        with _QDRANT_CLIENT_LOCK:
            if not self._collection_exists():
                return 0
            return int(self._get_client().count(collection_name=self.collection_name).count)

    def _get_client(self):
        if self._client is None:
            self._client = _get_shared_qdrant_client(self.path)
        return self._client

    def _get_store(self):
        if self._store is None:
            self._store = self._create_store()
        return self._store

    def _create_store(self):
        try:
            from langchain_qdrant import QdrantVectorStore
        except ImportError as exc:
            raise RuntimeError(
                "LangChain Qdrant retrieval requires langchain-qdrant. "
                "Install project dependencies with: pip install -r requirements.txt"
            ) from exc

        return QdrantVectorStore(
            client=self._get_client(),
            collection_name=self.collection_name,
            embedding=self.embedding_model.langchain_embedding,
        )

    def _collection_exists(self) -> bool:
        try:
            self._get_client().get_collection(collection_name=self.collection_name)
        except Exception:
            return False
        return True


def _get_shared_qdrant_client(path: Path):
    cache_key = _qdrant_cache_key(path)
    with _QDRANT_CLIENT_LOCK:
        if cache_key not in _QDRANT_CLIENTS:
            try:
                from qdrant_client import QdrantClient
            except ImportError as exc:
                raise RuntimeError(
                    "Qdrant retrieval requires qdrant-client. "
                    "Install project dependencies with: pip install -r requirements.txt"
                ) from exc

            path.parent.mkdir(parents=True, exist_ok=True)
            _QDRANT_CLIENTS[cache_key] = QdrantClient(
                path=str(path),
                force_disable_check_same_thread=True,
            )
        return _QDRANT_CLIENTS[cache_key]


def _qdrant_cache_key(path: Path) -> str:
    return str(path.expanduser().resolve())


def _close_shared_qdrant_clients() -> None:
    with _QDRANT_CLIENT_LOCK:
        for client in _QDRANT_CLIENTS.values():
            close = getattr(client, "close", None)
            if callable(close):
                close()
        _QDRANT_CLIENTS.clear()


atexit.register(_close_shared_qdrant_clients)


def _chunk_to_langchain_document(chunk: Chunk):
    from langchain_core.documents import Document as LangChainDocument

    metadata = dict(chunk.metadata)
    metadata.update(
        {
            "source": chunk.source,
            "page": chunk.page,
            "chunk_id": chunk.chunk_id,
        }
    )
    return LangChainDocument(page_content=chunk.text, metadata=metadata)


def _langchain_document_to_chunk(document: object) -> Chunk:
    metadata = dict(getattr(document, "metadata", {}) or {})
    source = str(metadata.pop("source", "uploaded document"))
    page = metadata.pop("page", None)
    chunk_id = str(metadata.pop("chunk_id", ""))
    page_content = str(getattr(document, "page_content", ""))
    return Chunk(
        text=page_content,
        source=source,
        page=page,
        chunk_id=chunk_id,
        metadata=metadata,
    )
