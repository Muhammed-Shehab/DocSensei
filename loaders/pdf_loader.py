"""
loaders/pdf_loader.py
======================
Extracts text from PDF files page-by-page, preserving page number
metadata so answers can later be cited as "page N".
"""

from __future__ import annotations

from dataclasses import dataclass, field
from io import BytesIO
from typing import BinaryIO

from pypdf import PdfReader
from pypdf.errors import PdfReadError

from utils.logger import get_logger

logger = get_logger(__name__)


@dataclass
class LoadedPage:
    """A single page of extracted text with associated metadata."""

    text: str
    metadata: dict = field(default_factory=dict)


class PDFLoadError(RuntimeError):
    """Raised when a PDF file cannot be parsed."""


class PDFLoader:
    """Loads a PDF file and returns per-page text with metadata."""

    def load(self, file: BinaryIO | bytes, source_name: str) -> list[LoadedPage]:
        """Extract text from every page of a PDF.

        Args:
            file: A file-like object or raw bytes containing the PDF.
            source_name: The original filename, stored in metadata for citations.

        Returns:
            A list of LoadedPage objects, one per PDF page that contains text.

        Raises:
            PDFLoadError: if the file cannot be parsed as a PDF at all.
        """
        stream = BytesIO(file) if isinstance(file, (bytes, bytearray)) else file

        try:
            reader = PdfReader(stream)
        except (PdfReadError, ValueError) as exc:
            logger.error("Failed to open PDF '%s': %s", source_name, exc)
            raise PDFLoadError(f"'{source_name}' is not a valid or readable PDF file.") from exc

        if reader.is_encrypted:
            try:
                reader.decrypt("")
            except Exception as exc:  # noqa: BLE001 - pypdf raises various types
                logger.error("PDF '%s' is password-protected: %s", source_name, exc)
                raise PDFLoadError(
                    f"'{source_name}' is password-protected and could not be opened."
                ) from exc

        pages: list[LoadedPage] = []
        total_pages = len(reader.pages)

        for page_index, page in enumerate(reader.pages, start=1):
            try:
                text = page.extract_text() or ""
            except Exception as exc:  # noqa: BLE001 - defensive, extraction can throw various errors
                logger.warning(
                    "Could not extract text from page %d of '%s': %s", page_index, source_name, exc
                )
                text = ""

            text = text.strip()
            if not text:
                continue

            pages.append(
                LoadedPage(
                    text=text,
                    metadata={
                        "source": source_name,
                        "file_type": "pdf",
                        "page": page_index,
                        "total_pages": total_pages,
                    },
                )
            )

        if not pages:
            logger.warning("No extractable text found in PDF '%s'.", source_name)

        logger.info("Loaded %d page(s) with text from '%s'.", len(pages), source_name)
        return pages
