from __future__ import annotations

from pathlib import Path


class EmbeddingModel:
    """LangChain wrapper for FastEmbed's quantized local embedding models."""

    def __init__(
        self,
        model_name: str = "BAAI/bge-small-en-v1.5",
        cache_path: str = "artifacts/fastembed_cache",
    ) -> None:
        self.model_name = model_name
        self.cache_path = Path(cache_path)
        self._langchain_embedding = None

    @property
    def langchain_embedding(self):
        if self._langchain_embedding is None:
            try:
                from langchain_community.embeddings.fastembed import FastEmbedEmbeddings
            except ImportError as exc:
                raise RuntimeError(
                    "Quantized embeddings require langchain-community and fastembed. "
                    "Install project dependencies with: pip install -r requirements.txt"
                ) from exc

            self._langchain_embedding = FastEmbedEmbeddings(
                model_name=self.model_name,
                cache_dir=str(self.cache_path),
                doc_embed_type="passage",
            )
        return self._langchain_embedding

    def embed(self, texts: list[str]) -> list[list[float]]:
        return self.embed_documents(texts)

    def embed_documents(self, texts: list[str], titles: list[str] | None = None) -> list[list[float]]:
        prepared = [
            prepare_document(text, title=titles[index] if titles else None)
            for index, text in enumerate(texts)
        ]
        return self.langchain_embedding.embed_documents(prepared)

    def embed_query(self, query: str, task: str = "question answering") -> list[float]:
        return self.langchain_embedding.embed_query(prepare_query(query, task=task))


def prepare_query(content: str, task: str = "question answering") -> str:
    return f"task: {task} | query: {content}"


def prepare_document(content: str, title: str | None = None) -> str:
    safe_title = title or "none"
    return f"title: {safe_title} | text: {content}"
