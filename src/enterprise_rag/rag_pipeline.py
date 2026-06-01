from __future__ import annotations

from pathlib import Path

from .config import AppConfig
from .document_loader import load_documents
from .embeddings import EmbeddingModel
from .llm import generate_answer
from .schema import RagAnswer
from .text_splitter import split_documents
from .vector_store import QdrantVectorStoreAdapter


class RagPipeline:
    def __init__(
        self,
        config: AppConfig | None = None,
        embedding_model: EmbeddingModel | None = None,
        vector_store: QdrantVectorStoreAdapter | None = None,
    ) -> None:
        self.config = config or AppConfig()
        self.embedding_model = embedding_model or EmbeddingModel(
            model_name=self.config.quant_embedding_model,
            cache_path=self.config.quant_embedding_cache_path,
        )
        self.vector_store = vector_store or QdrantVectorStoreAdapter(
            embedding_model=self.embedding_model,
            collection_name=self.config.qdrant_collection_name,
            path=self.config.qdrant_path,
        )
        self.last_ingest_errors: list[str] = []

    def ingest(self, paths: list[str | Path]) -> int:
        self.last_ingest_errors = []
        documents = load_documents(paths, errors=self.last_ingest_errors)
        chunks = split_documents(
            documents,
            chunk_size=self.config.chunk_size,
            chunk_overlap=self.config.chunk_overlap,
        )
        if not chunks:
            return 0
        vector_size = len(self.embedding_model.embed_query("embedding dimension probe"))
        self.vector_store.reset(vector_size=vector_size)
        self.vector_store.add_chunks(chunks)
        return len(chunks)

    def ask(self, question: str) -> RagAnswer:
        sources = self.vector_store.search(question, top_k=self.config.top_k)
        answer = generate_answer(question, sources, self.config)
        return RagAnswer(question=question, answer=answer, sources=sources)

    def save_index(self, path: str | Path) -> None:
        raise NotImplementedError(
            "Indexes are persisted automatically by Qdrant. Configure QDRANT_PATH instead."
        )

    @classmethod
    def from_index(cls, path: str | Path, config: AppConfig | None = None) -> "RagPipeline":
        config = config or AppConfig()
        return cls(
            config=config,
            vector_store=QdrantVectorStoreAdapter(
                embedding_model=EmbeddingModel(
                    model_name=config.quant_embedding_model,
                    cache_path=config.quant_embedding_cache_path,
                ),
                collection_name=config.qdrant_collection_name,
                path=str(path),
            ),
        )
