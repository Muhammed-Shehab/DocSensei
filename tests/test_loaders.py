"""
tests/test_loaders.py
=======================
Unit tests for the PDF and DOCX loaders, and the unified DocumentLoader
dispatcher. Uses the sample documents bundled in tests/sample_docs/.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from loaders.docx_loader import DOCXLoader, DOCXLoadError
from loaders.document_loader import DocumentLoader, UnsupportedFileTypeError
from loaders.pdf_loader import PDFLoader, PDFLoadError

SAMPLE_DIR = Path(__file__).parent / "sample_docs"
SAMPLE_PDF = SAMPLE_DIR / "architecture_overview.pdf"
SAMPLE_DOCX = SAMPLE_DIR / "remote_work_policy.docx"


class TestPDFLoader:
    def test_loads_all_pages_with_text(self):
        loader = PDFLoader()
        pages = loader.load(SAMPLE_PDF.read_bytes(), SAMPLE_PDF.name)
        assert len(pages) >= 5  # 7 sections, each on ~its own page
        assert all(p.text.strip() for p in pages)

    def test_page_metadata_is_populated(self):
        loader = PDFLoader()
        pages = loader.load(SAMPLE_PDF.read_bytes(), SAMPLE_PDF.name)
        first = pages[0]
        assert first.metadata["source"] == SAMPLE_PDF.name
        assert first.metadata["file_type"] == "pdf"
        assert first.metadata["page"] == 1
        assert first.metadata["total_pages"] >= len(pages)

    def test_invalid_pdf_raises(self):
        loader = PDFLoader()
        with pytest.raises(PDFLoadError):
            loader.load(b"not a real pdf file", "fake.pdf")


class TestDOCXLoader:
    def test_loads_sections_by_heading(self):
        loader = DOCXLoader()
        sections = loader.load(SAMPLE_DOCX.read_bytes(), SAMPLE_DOCX.name)
        # 1 leading "Document Start" section for the title paragraph + 5 Heading-1 sections
        assert len(sections) == 6
        assert all(s.text.strip() for s in sections)

    def test_section_metadata_is_populated(self):
        loader = DOCXLoader()
        sections = loader.load(SAMPLE_DOCX.read_bytes(), SAMPLE_DOCX.name)
        first = sections[0]
        assert first.metadata["source"] == SAMPLE_DOCX.name
        assert first.metadata["file_type"] == "docx"
        assert "section" in first.metadata

    def test_invalid_docx_raises(self):
        loader = DOCXLoader()
        with pytest.raises(DOCXLoadError):
            loader.load(b"not a real docx file", "fake.docx")


class TestDocumentLoader:
    def test_dispatches_pdf_correctly(self):
        loader = DocumentLoader()
        result = loader.load_file(SAMPLE_PDF.read_bytes(), SAMPLE_PDF.name)
        assert result.success
        assert all(doc.metadata["file_type"] == "pdf" for doc in result.documents)
        assert all("doc_id" in doc.metadata for doc in result.documents)

    def test_dispatches_docx_correctly(self):
        loader = DocumentLoader()
        result = loader.load_file(SAMPLE_DOCX.read_bytes(), SAMPLE_DOCX.name)
        assert result.success
        assert all(doc.metadata["file_type"] == "docx" for doc in result.documents)

    def test_unsupported_extension_returns_error_result(self):
        loader = DocumentLoader()
        result = loader.load_file(b"hello world", "notes.txt")
        assert not result.success
        assert "Unsupported file type" in result.error

    def test_load_many_preserves_order_and_reports_failures(self):
        loader = DocumentLoader()
        results = loader.load_many(
            [
                (SAMPLE_PDF.read_bytes(), SAMPLE_PDF.name),
                (b"bad data", "broken.docx"),
                (SAMPLE_DOCX.read_bytes(), SAMPLE_DOCX.name),
            ]
        )
        assert len(results) == 3
        assert results[0].success
        assert not results[1].success
        assert results[2].success
