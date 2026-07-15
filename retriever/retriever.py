"""
retriever/retriever.py
========================
Retrieval layer that queries the ChromaVectorStore and applies a
similarity-score threshold, so chunks that are only weakly related to
the question are filtered out before being handed to the language
model. This is a key part of preventing hallucination: if nothing
clears the bar, the RAG pipeline is told there is no relevant context,
which triggers the "I don't know" refusal.
"""

from __future__ import annotations

from dataclasses import dataclass

from langchain_core.documents import Document

from config import settings
from utils.logger import get_logger
from vectorstore.chroma_store import ChromaVectorStore

logger = get_logger(__name__)


@dataclass
class RetrievedChunk:
    """A retrieved chunk paired with its similarity score."""

    document: Document
    score: float


class Retriever:
    """Retrieves and filters relevant chunks for a given query."""

    def __init__(
        self,
        vector_store: ChromaVectorStore,
        top_k: int | None = None,
        similarity_threshold: float | None = None,
    ) -> None:
        self._vector_store = vector_store
        self.top_k = top_k or settings.retrieval_top_k
        self.similarity_threshold = (
            similarity_threshold if similarity_threshold is not None else settings.similarity_threshold
        )

    def retrieve(self, query: str) -> list[RetrievedChunk]:
        """Return the top-k chunks for `query` that pass the similarity threshold.

        Args:
            query: The user's natural-language question.

        Returns:
            A list of RetrievedChunk, sorted by descending similarity score.
            Empty if no chunk clears the similarity threshold.
        """
        if not query or not query.strip():
            return []

        raw_results = self._vector_store.similarity_search_with_score(query, k=self.top_k)

        filtered = [
            RetrievedChunk(document=doc, score=score)
            for doc, score in raw_results
            if score >= self.similarity_threshold
        ]
        filtered.sort(key=lambda r: r.score, reverse=True)

        logger.info(
            "Retrieved %d/%d chunk(s) above threshold %.2f for query: %r",
            len(filtered),
            len(raw_results),
            self.similarity_threshold,
            query[:80],
        )
        return filtered
