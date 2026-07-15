"""
models/embeddings.py
======================
Wraps Google's Gemini embedding model (`text-embedding-004` by default)
via LangChain's `GoogleGenerativeAIEmbeddings`, providing a single point
of configuration and error handling for all embedding calls used when
indexing documents and encoding queries.
"""

from __future__ import annotations

from langchain_google_genai import GoogleGenerativeAIEmbeddings

from config import settings
from utils.logger import get_logger

logger = get_logger(__name__)


class EmbeddingClientError(RuntimeError):
    """Raised when the embedding model cannot be reached or fails."""


class GeminiEmbeddingClient:
    """Wraps Gemini embeddings for both document and query embedding."""

    def __init__(self, model_name: str | None = None) -> None:
        if not settings.google_api_key:
            raise EmbeddingClientError(
                "GOOGLE_API_KEY is not set. Add it to your .env file before making requests."
            )

        self.model_name = model_name or settings.gemini_embedding_model
        try:
            self._embeddings = GoogleGenerativeAIEmbeddings(
                model=self.model_name,
                google_api_key=settings.google_api_key,
            )
        except Exception as exc:  # noqa: BLE001
            logger.exception("Failed to initialize Gemini embedding model '%s'", self.model_name)
            raise EmbeddingClientError(f"Could not initialize embedding model: {exc}") from exc

    @property
    def langchain_embeddings(self) -> GoogleGenerativeAIEmbeddings:
        """Expose the underlying LangChain embeddings object.

        Chroma's LangChain wrapper expects an `Embeddings` instance directly,
        so the vector store module consumes this property rather than
        re-implementing embedding calls.
        """
        return self._embeddings

    def embed_query(self, text: str) -> list[float]:
        """Embed a single query string."""
        try:
            return self._embeddings.embed_query(text)
        except Exception as exc:  # noqa: BLE001
            logger.exception("Failed to embed query")
            raise EmbeddingClientError(f"Failed to embed query text: {exc}") from exc

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed a batch of document chunks."""
        try:
            return self._embeddings.embed_documents(texts)
        except Exception as exc:  # noqa: BLE001
            logger.exception("Failed to embed %d document chunk(s)", len(texts))
            raise EmbeddingClientError(f"Failed to embed document chunks: {exc}") from exc
