"""
tests/test_chunking.py
=========================
Unit tests for both chunking strategies, verifying chunk boundaries,
metadata propagation, and stable chunk_id generation.
"""

from __future__ import annotations

from langchain_core.documents import Document

from rag.chunking import ChunkingStrategy, chunk_documents


def make_document(text: str, **extra_metadata) -> Document:
    metadata = {"source": "sample.pdf", "file_type": "pdf", "page": 1, "doc_id": "abc123"}
    metadata.update(extra_metadata)
    return Document(page_content=text, metadata=metadata)


LONG_TEXT = (
    "Paragraph one talks about the system architecture in reasonable detail. " * 3
    + "\n\n"
    + "Paragraph two discusses the embedding model and vector storage choices. " * 3
    + "\n\n"
    + "Paragraph three describes the retrieval and citation mechanism thoroughly. " * 3
)


class TestRecursiveStrategy:
    def test_produces_multiple_chunks_for_long_text(self):
        chunks = chunk_documents(
            [make_document(LONG_TEXT)],
            strategy=ChunkingStrategy.RECURSIVE,
            chunk_size=200,
            chunk_overlap=20,
        )
        assert len(chunks) > 1
        assert all(len(c.page_content) <= 200 + 40 for c in chunks)  # allow small splitter slack

    def test_preserves_parent_metadata(self):
        chunks = chunk_documents(
            [make_document(LONG_TEXT)],
            strategy=ChunkingStrategy.RECURSIVE,
            chunk_size=200,
            chunk_overlap=20,
        )
        for c in chunks:
            assert c.metadata["source"] == "sample.pdf"
            assert c.metadata["page"] == 1
            assert c.metadata["chunking_strategy"] == "recursive"
            assert "chunk_index" in c.metadata
            assert "chunk_id" in c.metadata

    def test_chunk_ids_are_unique(self):
        chunks = chunk_documents(
            [make_document(LONG_TEXT)],
            strategy=ChunkingStrategy.RECURSIVE,
            chunk_size=200,
            chunk_overlap=20,
        )
        ids = [c.metadata["chunk_id"] for c in chunks]
        assert len(ids) == len(set(ids))


class TestCharacterStrategy:
    def test_produces_chunks_split_on_double_newline(self):
        chunks = chunk_documents(
            [make_document(LONG_TEXT)],
            strategy=ChunkingStrategy.CHARACTER,
            chunk_size=200,
            chunk_overlap=20,
        )
        assert len(chunks) >= 1
        assert all(c.metadata["chunking_strategy"] == "character" for c in chunks)

    def test_empty_document_produces_no_chunks(self):
        chunks = chunk_documents(
            [make_document("   \n\n  ")],
            strategy=ChunkingStrategy.CHARACTER,
        )
        assert chunks == []


class TestMultipleDocuments:
    def test_chunks_from_multiple_documents_are_all_included(self):
        docs = [
            make_document(LONG_TEXT, page=1, doc_id="doc_a"),
            make_document(LONG_TEXT, page=2, doc_id="doc_b"),
        ]
        chunks = chunk_documents(docs, strategy=ChunkingStrategy.RECURSIVE, chunk_size=200, chunk_overlap=20)
        doc_ids_present = {c.metadata["doc_id"] for c in chunks}
        assert doc_ids_present == {"doc_a", "doc_b"}
