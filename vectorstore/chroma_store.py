"""
vectorstore/chroma_store.py
=============================
Persistent ChromaDB wrapper used to store and query document chunk
embeddings. Wraps LangChain's `Chroma` vector store class, adding:
  - automatic reload of existing persisted collections on startup
  - deterministic chunk IDs (so re-indexing the same file is idempotent)
  - a thin abstraction so the rest of the app never imports chromadb
    or langchain_community directly.
"""

from __future__ import annotations

from langchain_chroma import Chroma
from langchain_core.documents import Document

from config import settings
from models.embeddings import GeminiEmbeddingClient
from utils.logger import get_logger

logger = get_logger(__name__)

DEFAULT_COLLECTION_NAME = "docsensei_documents"


class VectorStoreError(RuntimeError):
    """Raised when a vector store operation fails."""


class ChromaVectorStore:
    """Persistent ChromaDB-backed vector store for document chunks."""

    def __init__(
        self,
        embedding_client: GeminiEmbeddingClient | None = None,
        persist_directory: str | None = None,
        collection_name: str = DEFAULT_COLLECTION_NAME,
    ) -> None:
        self.persist_directory = persist_directory or settings.chroma_persist_dir
        self.collection_name = collection_name
        self._embedding_client = embedding_client or GeminiEmbeddingClient()

        try:
            self._store = Chroma(
                collection_name=self.collection_name,
                embedding_function=self._embedding_client.langchain_embeddings,
                persist_directory=self.persist_directory,
            )
        except Exception as exc:  # noqa: BLE001
            logger.exception("Failed to initialize Chroma vector store")
            raise VectorStoreError(f"Could not initialize the vector store: {exc}") from exc

        logger.info(
            "Chroma vector store ready (collection='%s', dir='%s').",
            self.collection_name,
            self.persist_directory,
        )

    def add_documents(self, chunks: list[Document]) -> int:
        """Embed and persist a list of chunked Documents.

        Uses each chunk's `chunk_id` metadata field as its ChromaDB ID,
        so re-indexing an identical file will overwrite rather than
        duplicate existing entries.

        Returns:
            The number of chunks added.
        """
        if not chunks:
            return 0

        ids = [c.metadata.get("chunk_id") or f"chunk_{i}" for i, c in enumerate(chunks)]

        try:
            self._store.add_documents(documents=chunks, ids=ids)
        except Exception as exc:  # noqa: BLE001
            logger.exception("Failed to add %d chunk(s) to the vector store", len(chunks))
            raise VectorStoreError(f"Failed to index document chunks: {exc}") from exc

        logger.info("Indexed %d chunk(s) into the vector store.", len(chunks))
        return len(chunks)

    def similarity_search_with_score(
        self, query: str, k: int | None = None
    ) -> list[tuple[Document, float]]:
        """Return the top-k most similar chunks with their similarity scores.

        Chroma returns a distance (lower = more similar) for the default
        cosine/L2 space; we convert it to a 0-1 similarity score where
        1.0 is a perfect match, which is more intuitive for the UI and
        for threshold-based filtering.
        """
        top_k = k or settings.retrieval_top_k
        try:
            results = self._store.similarity_search_with_score(query, k=top_k)
        except Exception as exc:  # noqa: BLE001
            logger.exception("Similarity search failed")
            raise VectorStoreError(f"Vector similarity search failed: {exc}") from exc

        scored: list[tuple[Document, float]] = []
        for doc, distance in results:
            similarity = 1.0 / (1.0 + max(distance, 0.0))
            scored.append((doc, similarity))
        return scored

    def document_count(self) -> int:
        """Return the total number of chunks currently indexed."""
        try:
            return self._store._collection.count()  # noqa: SLF001 - no public count() API
        except Exception:  # noqa: BLE001
            return 0

    def list_source_files(self) -> list[str]:
        """Return the distinct set of original filenames currently indexed."""
        try:
            data = self._store._collection.get(include=["metadatas"])  # noqa: SLF001
        except Exception:  # noqa: BLE001
            return []
        sources = {m.get("source") for m in data.get("metadatas", []) if m and m.get("source")}
        return sorted(sources)

    def delete_collection(self) -> None:
        """Delete all vectors in the current collection (used for re-indexing)."""
        try:
            self._store.delete_collection()
            self._store = Chroma(
                collection_name=self.collection_name,
                embedding_function=self._embedding_client.langchain_embeddings,
                persist_directory=self.persist_directory,
            )
            logger.info("Cleared vector store collection '%s'.", self.collection_name)
        except Exception as exc:  # noqa: BLE001
            logger.exception("Failed to clear vector store collection")
            raise VectorStoreError(f"Failed to clear the vector store: {exc}") from exc
