from __future__ import annotations

from pathlib import Path

from .config import AppConfig
from .document_loader import load_documents
from .embeddings import EmbeddingModel
from .llm import generate_answer
from .schema import RagAnswer
from .text_splitter import split_documents
from .vector_store import JsonVectorStore


class RagPipeline:
    def __init__(
        self,
        config: AppConfig | None = None,
        embedding_model: EmbeddingModel | None = None,
        vector_store: JsonVectorStore | None = None,
    ) -> None:
        self.config = config or AppConfig()
        self.embedding_model = embedding_model or EmbeddingModel(
            model_name=self.config.gemini_embedding_model,
            output_dimensionality=self.config.gemini_output_dimensionality,
            max_retries=self.config.gemini_embedding_max_retries,
            cache_path=self.config.gemini_embedding_cache_path,
        )
        self.vector_store = vector_store or JsonVectorStore()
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
        embeddings = self.embedding_model.embed_documents(
            [chunk.text for chunk in chunks],
            titles=[chunk.source for chunk in chunks],
        )
        self.vector_store.add(chunks, embeddings)
        return len(chunks)

    def ask(self, question: str) -> RagAnswer:
        query_embedding = self.embedding_model.embed_query(question)
        sources = self.vector_store.search(query_embedding, top_k=self.config.top_k)
        answer = generate_answer(question, sources, self.config)
        return RagAnswer(question=question, answer=answer, sources=sources)

    def save_index(self, path: str | Path) -> None:
        self.vector_store.save(path)

    @classmethod
    def from_index(cls, path: str | Path, config: AppConfig | None = None) -> "RagPipeline":
        return cls(config=config, vector_store=JsonVectorStore.load(path))
