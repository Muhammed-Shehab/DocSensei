"""
tests/test_rag.py
====================
Integration tests for the full RAG pipeline.

Two test classes are provided:

  - TestRAGPipelineMocked: Runs against a fake embedding/chat model so the
    suite passes in CI without needing a real GOOGLE_API_KEY or network
    access. This verifies the wiring between loaders, chunking, the
    vector store, retrieval, and citation-resolution logic.

  - TestRAGPipelineLive: Exercises the pipeline against the real Gemini
    API. Skipped automatically unless a real GOOGLE_API_KEY is present
    in the environment, so `pytest` remains runnable offline.
"""

from __future__ import annotations

import os
import shutil
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from config import settings
from prompts.system_prompt import REFUSAL_MESSAGE
from rag.chunking import ChunkingStrategy

SAMPLE_DIR = Path(__file__).parent / "sample_docs"
SAMPLE_PDF = SAMPLE_DIR / "architecture_overview.pdf"
SAMPLE_DOCX = SAMPLE_DIR / "remote_work_policy.docx"

HAS_REAL_KEY = bool(settings.google_api_key) and settings.google_api_key != "your_google_gemini_api_key_here"


class _FakeEmbeddings:
    """Deterministic fake embeddings: hashes text into a fixed-size vector
    so that similar/identical text yields similar/identical vectors,
    without calling any external API."""

    def _vector(self, text: str) -> list[float]:
        import hashlib

        h = hashlib.sha256(text.encode("utf-8")).digest()
        return [b / 255.0 for b in h[:32]]

    def embed_query(self, text: str) -> list[float]:
        return self._vector(text)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vector(t) for t in texts]


@pytest.fixture()
def temp_persist_dir():
    d = tempfile.mkdtemp(prefix="docsensei_test_chroma_")
    yield d
    shutil.rmtree(d, ignore_errors=True)


class _FakeEmbeddingClient:
    """Drop-in replacement for GeminiEmbeddingClient that never touches the network."""

    def __init__(self, *args, **kwargs) -> None:
        self._fake = _FakeEmbeddings()

    @property
    def langchain_embeddings(self) -> _FakeEmbeddings:
        return self._fake

    def embed_query(self, text: str) -> list[float]:
        return self._fake.embed_query(text)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._fake.embed_documents(texts)


@pytest.fixture()
def mocked_pipeline(temp_persist_dir):
    """Build a RAGPipeline with the embedding and chat clients replaced by
    fakes/mocks, so tests run fully offline."""
    from rag.pipeline import RAGPipeline

    # Patch the name as imported into rag.pipeline, since that's where it is
    # instantiated and then passed down into ChromaVectorStore.
    with patch("rag.pipeline.GeminiEmbeddingClient", _FakeEmbeddingClient):
        pipeline = RAGPipeline(
            chunking_strategy=ChunkingStrategy.RECURSIVE,
            persist_directory=temp_persist_dir,
            # The fake embeddings are hash-based (not semantic), so we disable
            # the similarity threshold here to test pipeline wiring in isolation
            # from real embedding quality, which is covered by the live tests.
            similarity_threshold=0.0,
        )

    fake_chat = MagicMock()
    fake_chat.generate.return_value = (
        "Remote employees may work from home up to three days per week [1]."
    )
    pipeline._chat_client = fake_chat  # noqa: SLF001 - intentional test injection
    return pipeline


class TestRAGPipelineMocked:
    def test_index_and_answer_grounded_question(self, mocked_pipeline):
        files = [(SAMPLE_DOCX.read_bytes(), SAMPLE_DOCX.name)]
        indexing_result = mocked_pipeline.index_files(files)

        assert indexing_result.total_chunks > 0
        assert SAMPLE_DOCX.name in indexing_result.successful_files

        response = mocked_pipeline.answer("How many days per week can employees work remotely?")

        assert not response.is_refusal
        assert "[1]" in response.answer
        assert len(response.citations) >= 1
        assert response.citations[0].source == SAMPLE_DOCX.name

    def test_refuses_when_no_documents_indexed(self, mocked_pipeline):
        response = mocked_pipeline.answer("What is the reimbursement stipend amount?")
        assert response.is_refusal
        assert response.answer == REFUSAL_MESSAGE
        assert response.citations == []
        assert response.confidence == 0.0

    def test_indexing_reports_failed_files(self, mocked_pipeline):
        files = [
            (SAMPLE_DOCX.read_bytes(), SAMPLE_DOCX.name),
            (b"not a real docx", "broken.docx"),
        ]
        result = mocked_pipeline.index_files(files)
        assert SAMPLE_DOCX.name in result.successful_files
        assert any(fname == "broken.docx" for fname, _ in result.failed_files)

    def test_reset_index_clears_documents(self, mocked_pipeline):
        files = [(SAMPLE_DOCX.read_bytes(), SAMPLE_DOCX.name)]
        mocked_pipeline.index_files(files)
        assert mocked_pipeline.indexed_document_count() > 0

        mocked_pipeline.reset_index()
        assert mocked_pipeline.indexed_document_count() == 0


@pytest.mark.skipif(not HAS_REAL_KEY, reason="Requires a real GOOGLE_API_KEY for live API integration test")
class TestRAGPipelineLive:
    def test_live_pdf_question_and_citation(self, temp_persist_dir):
        from rag.pipeline import RAGPipeline

        pipeline = RAGPipeline(chunking_strategy=ChunkingStrategy.RECURSIVE, persist_directory=temp_persist_dir)
        pipeline.index_files([(SAMPLE_PDF.read_bytes(), SAMPLE_PDF.name)])

        response = pipeline.answer("What database does the system use to store embeddings?")
        assert not response.is_refusal
        assert response.citations

    def test_live_refusal_on_unrelated_question(self, temp_persist_dir):
        from rag.pipeline import RAGPipeline

        pipeline = RAGPipeline(chunking_strategy=ChunkingStrategy.RECURSIVE, persist_directory=temp_persist_dir)
        pipeline.index_files([(SAMPLE_PDF.read_bytes(), SAMPLE_PDF.name)])

        response = pipeline.answer("What is the boiling point of mercury on Jupiter?")
        assert response.is_refusal
        assert response.answer == REFUSAL_MESSAGE
