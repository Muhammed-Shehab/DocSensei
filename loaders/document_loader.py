"""
loaders/document_loader.py
============================
Unified entry point for loading uploaded files, regardless of type.
Dispatches to PDFLoader or DOCXLoader, normalizes the result into
LangChain `Document` objects with rich, citation-friendly metadata,
and preserves the original filename for every chunk that is later
produced from it.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import BinaryIO

from langchain_core.documents import Document

from loaders.docx_loader import DOCXLoadError, DOCXLoader
from loaders.pdf_loader import PDFLoadError, PDFLoader
from utils.helpers import file_hash, sanitize_filename
from utils.logger import get_logger

logger = get_logger(__name__)

SUPPORTED_EXTENSIONS = {".pdf", ".docx"}


class UnsupportedFileTypeError(RuntimeError):
    """Raised when a file extension is not supported."""


@dataclass
class LoadResult:
    """Outcome of loading a single uploaded file."""

    filename: str
    documents: list[Document]
    error: str | None = None

    @property
    def success(self) -> bool:
        return self.error is None


class DocumentLoader:
    """Loads PDF and DOCX files into a common `Document` representation."""

    def __init__(self) -> None:
        self._pdf_loader = PDFLoader()
        self._docx_loader = DOCXLoader()

    def load_file(self, file_bytes: bytes, filename: str) -> LoadResult:
        """Load a single uploaded file into LangChain Documents.

        Args:
            file_bytes: Raw bytes of the uploaded file.
            filename: Original filename, used to determine file type and
                for citation metadata.

        Returns:
            A LoadResult containing either the parsed documents, or an
            error message describing why loading failed.
        """
        clean_name = sanitize_filename(filename)
        extension = "." + clean_name.rsplit(".", 1)[-1].lower() if "." in clean_name else ""
        doc_id = file_hash(file_bytes)

        if extension not in SUPPORTED_EXTENSIONS:
            msg = f"Unsupported file type '{extension}'. Only PDF and DOCX are supported."
            logger.error(msg)
            return LoadResult(filename=clean_name, documents=[], error=msg)

        try:
            if extension == ".pdf":
                pages = self._pdf_loader.load(file_bytes, clean_name)
                documents = [
                    Document(
                        page_content=page.text,
                        metadata={**page.metadata, "doc_id": doc_id},
                    )
                    for page in pages
                ]
            else:  # .docx
                sections = self._docx_loader.load(file_bytes, clean_name)
                documents = [
                    Document(
                        page_content=section.text,
                        metadata={**section.metadata, "doc_id": doc_id},
                    )
                    for section in sections
                ]
        except (PDFLoadError, DOCXLoadError) as exc:
            logger.error("Error loading '%s': %s", clean_name, exc)
            return LoadResult(filename=clean_name, documents=[], error=str(exc))
        except Exception as exc:  # noqa: BLE001 - final safety net for unexpected parser errors
            logger.exception("Unexpected error loading '%s'", clean_name)
            return LoadResult(
                filename=clean_name,
                documents=[],
                error=f"Unexpected error while reading '{clean_name}': {exc}",
            )

        if not documents:
            msg = f"No extractable text was found in '{clean_name}'. It may be a scanned image without OCR text."
            logger.warning(msg)
            return LoadResult(filename=clean_name, documents=[], error=msg)

        return LoadResult(filename=clean_name, documents=documents)

    def load_many(self, files: list[tuple[bytes, str]]) -> list[LoadResult]:
        """Load multiple uploaded files.

        Args:
            files: A list of (file_bytes, filename) tuples.

        Returns:
            A list of LoadResult, one per input file, preserving order.
        """
        results = [self.load_file(file_bytes, filename) for file_bytes, filename in files]
        succeeded = sum(1 for r in results if r.success)
        logger.info("Loaded %d/%d file(s) successfully.", succeeded, len(results))
        return results
