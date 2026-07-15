"""
rag/pipeline.py
=================
Orchestrates the full Retrieval-Augmented Generation flow:

    upload -> load -> chunk -> embed -> store  (indexing phase)
    question -> retrieve -> prompt -> generate -> cite  (query phase)

This module is the single object the Streamlit UI (and the evaluation
harness) talks to. It is deliberately free of any Streamlit imports so
it can be reused headlessly (e.g. in tests or the evaluation module).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from langchain_core.documents import Document

from config import settings
from loaders.document_loader import DocumentLoader, LoadResult
from models.embeddings import GeminiEmbeddingClient
from models.gemini_client import GeminiChatClient, GeminiClientError
from prompts.system_prompt import REFUSAL_MESSAGE, SYSTEM_PROMPT, build_user_prompt
from rag.chunking import ChunkingStrategy, chunk_documents
from retriever.retriever import Retriever
from utils.helpers import timer
from utils.logger import get_logger
from vectorstore.chroma_store import ChromaVectorStore

logger = get_logger(__name__)

_CITATION_PATTERN = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")


@dataclass
class Citation:
    """A single citation resolved back to its human-readable source location."""

    marker: str
    source: str
    location: str
    excerpt: str
    score: float


@dataclass
class RAGResponse:
    """Full result of answering a question through the RAG pipeline."""

    answer: str
    is_refusal: bool
    citations: list[Citation]
    confidence: float
    retrieval_latency_seconds: float
    generation_latency_seconds: float


@dataclass
class IndexingResult:
    """Result of indexing a batch of uploaded files."""

    total_files: int
    successful_files: list[str] = field(default_factory=list)
    failed_files: list[tuple[str, str]] = field(default_factory=list)
    total_chunks: int = 0
    indexing_time_seconds: float = 0.0


class RAGPipeline:
    """End-to-end Retrieval-Augmented Generation pipeline for DocSensei."""

    def __init__(
        self,
        chunking_strategy: ChunkingStrategy | str = ChunkingStrategy.RECURSIVE,
        top_k: int | None = None,
        similarity_threshold: float | None = None,
        persist_directory: str | None = None,
    ) -> None:
        self.chunking_strategy = ChunkingStrategy(chunking_strategy)
        self._loader = DocumentLoader()
        self._embedding_client = GeminiEmbeddingClient()
        self._vector_store = ChromaVectorStore(
            embedding_client=self._embedding_client,
            persist_directory=persist_directory,
        )
        self._retriever = Retriever(
            vector_store=self._vector_store,
            top_k=top_k,
            similarity_threshold=similarity_threshold,
        )
        self._chat_client: GeminiChatClient | None = None

    def _get_chat_client(self) -> GeminiChatClient:
        if self._chat_client is None:
            self._chat_client = GeminiChatClient()
        return self._chat_client

    # ------------------------------------------------------------------
    # Indexing phase
    # ------------------------------------------------------------------
    def index_files(self, files: list[tuple[bytes, str]]) -> IndexingResult:
        """Load, chunk, embed, and persist a batch of uploaded files.

        Args:
            files: List of (file_bytes, filename) tuples.

        Returns:
            An IndexingResult summarizing successes, failures, and timing.
        """
        result = IndexingResult(total_files=len(files))

        with timer() as t:
            load_results: list[LoadResult] = self._loader.load_many(files)

            all_documents: list[Document] = []
            for lr in load_results:
                if lr.success:
                    all_documents.extend(lr.documents)
                    result.successful_files.append(lr.filename)
                else:
                    result.failed_files.append((lr.filename, lr.error or "Unknown error"))

            if all_documents:
                chunks = chunk_documents(all_documents, strategy=self.chunking_strategy)
                result.total_chunks = self._vector_store.add_documents(chunks)

        result.indexing_time_seconds = t["elapsed"]
        logger.info(
            "Indexing complete: %d/%d file(s) succeeded, %d chunk(s) indexed in %.2fs.",
            len(result.successful_files),
            result.total_files,
            result.total_chunks,
            result.indexing_time_seconds,
        )
        return result

    def reset_index(self) -> None:
        """Wipe the current vector store collection entirely."""
        self._vector_store.delete_collection()

    def indexed_document_count(self) -> int:
        return self._vector_store.document_count()

    def indexed_source_files(self) -> list[str]:
        return self._vector_store.list_source_files()

    # ------------------------------------------------------------------
    # Query phase
    # ------------------------------------------------------------------
    def answer(self, question: str) -> RAGResponse:
        """Answer a question using only the indexed documents.

        Args:
            question: The user's natural-language question.

        Returns:
            A RAGResponse with the grounded answer, resolved citations,
            a confidence score, and timing information.
        """
        with timer() as retrieval_timer:
            retrieved = self._retriever.retrieve(question)

        if not retrieved:
            logger.info("No chunks passed the similarity threshold; returning refusal.")
            return RAGResponse(
                answer=REFUSAL_MESSAGE,
                is_refusal=True,
                citations=[],
                confidence=0.0,
                retrieval_latency_seconds=retrieval_timer["elapsed"],
                generation_latency_seconds=0.0,
            )

        chunk_docs = [r.document for r in retrieved]
        user_prompt = build_user_prompt(question, chunk_docs)

        with timer() as generation_timer:
            try:
                raw_answer = self._get_chat_client().generate(SYSTEM_PROMPT, user_prompt)
            except GeminiClientError as exc:
                logger.error("Generation failed: %s", exc)
                return RAGResponse(
                    answer=f"An error occurred while generating the answer: {exc}",
                    is_refusal=False,
                    citations=[],
                    confidence=0.0,
                    retrieval_latency_seconds=retrieval_timer["elapsed"],
                    generation_latency_seconds=generation_timer["elapsed"],
                )

        is_refusal = REFUSAL_MESSAGE.strip().lower() in raw_answer.strip().lower()
        citations = [] if is_refusal else self._resolve_citations(raw_answer, retrieved)
        confidence = self._compute_confidence(retrieved, is_refusal)

        return RAGResponse(
            answer=raw_answer,
            is_refusal=is_refusal,
            citations=citations,
            confidence=confidence,
            retrieval_latency_seconds=retrieval_timer["elapsed"],
            generation_latency_seconds=generation_timer["elapsed"],
        )

    @staticmethod
    def _resolve_citations(answer: str, retrieved: list) -> list[Citation]:
        """Map [n] markers in the answer back to their source chunk metadata."""
        cited_indices: set[int] = set()
        for match in _CITATION_PATTERN.finditer(answer):
            for num in match.group(1).split(","):
                num = num.strip()
                if num.isdigit():
                    cited_indices.add(int(num))

        citations: list[Citation] = []
        for idx in sorted(cited_indices):
            if 1 <= idx <= len(retrieved):
                chunk = retrieved[idx - 1]
                meta = chunk.document.metadata
                source = meta.get("source", "unknown source")
                if meta.get("file_type") == "pdf":
                    location = f"page {meta.get('page', '?')}"
                else:
                    location = meta.get("section", f"chunk {meta.get('chunk_index', '?')}")
                excerpt = chunk.document.page_content[:280].strip()
                citations.append(
                    Citation(
                        marker=f"[{idx}]",
                        source=source,
                        location=location,
                        excerpt=excerpt,
                        score=chunk.score,
                    )
                )
        return citations

    @staticmethod
    def _compute_confidence(retrieved: list, is_refusal: bool) -> float:
        """Derive a simple 0-1 confidence score from retrieval similarity scores."""
        if is_refusal or not retrieved:
            return 0.0
        scores = [r.score for r in retrieved]
        avg_score = sum(scores) / len(scores)
        return round(min(avg_score, 1.0), 3)
