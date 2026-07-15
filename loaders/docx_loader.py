"""
loaders/docx_loader.py
=======================
Extracts text from DOCX files. Word documents do not have a reliable
concept of a fixed "page" (pagination is a rendering-time property), so
this loader instead splits the document into logical sections based on
heading paragraphs, and falls back to fixed-size pseudo-pages when no
headings are present. This keeps citation metadata meaningful even
though PDFs and DOCX files use different citation styles downstream
(page number vs. chunk/section reference).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from io import BytesIO
from typing import BinaryIO

import zipfile

import docx
from docx.opc.exceptions import PackageNotFoundError

from utils.logger import get_logger

logger = get_logger(__name__)

# Number of paragraphs grouped into one pseudo-page when no headings exist.
_PARAGRAPHS_PER_PSEUDO_PAGE = 25


@dataclass
class LoadedSection:
    """A logical section of a DOCX file (by heading or pseudo-page)."""

    text: str
    metadata: dict = field(default_factory=dict)


class DOCXLoadError(RuntimeError):
    """Raised when a DOCX file cannot be parsed."""


class DOCXLoader:
    """Loads a DOCX file and returns logical sections with metadata."""

    def load(self, file: BinaryIO | bytes, source_name: str) -> list[LoadedSection]:
        """Extract text from a DOCX file, grouped into sections.

        Args:
            file: A file-like object or raw bytes containing the DOCX.
            source_name: The original filename, stored in metadata for citations.

        Returns:
            A list of LoadedSection objects.

        Raises:
            DOCXLoadError: if the file cannot be parsed as a DOCX file.
        """
        stream = BytesIO(file) if isinstance(file, (bytes, bytearray)) else file

        try:
            document = docx.Document(stream)
        except (PackageNotFoundError, ValueError, KeyError, zipfile.BadZipFile) as exc:
            logger.error("Failed to open DOCX '%s': %s", source_name, exc)
            raise DOCXLoadError(f"'{source_name}' is not a valid or readable DOCX file.") from exc

        paragraphs = [p for p in document.paragraphs if p.text.strip()]

        if not paragraphs:
            logger.warning("No extractable text found in DOCX '%s'.", source_name)
            return []

        has_headings = any(p.style.name.lower().startswith("heading") for p in paragraphs)

        if has_headings:
            sections = self._split_by_headings(paragraphs, source_name)
        else:
            sections = self._split_by_pseudo_pages(paragraphs, source_name)

        logger.info("Loaded %d section(s) from '%s'.", len(sections), source_name)
        return sections

    @staticmethod
    def _split_by_headings(paragraphs, source_name: str) -> list[LoadedSection]:
        sections: list[LoadedSection] = []
        current_heading = "Document Start"
        current_texts: list[str] = []
        section_index = 0

        def flush() -> None:
            nonlocal section_index
            text = "\n".join(current_texts).strip()
            if text:
                section_index += 1
                sections.append(
                    LoadedSection(
                        text=text,
                        metadata={
                            "source": source_name,
                            "file_type": "docx",
                            "section": current_heading,
                            "section_index": section_index,
                        },
                    )
                )

        for p in paragraphs:
            if p.style.name.lower().startswith("heading"):
                flush()
                current_texts = []
                current_heading = p.text.strip()
            else:
                current_texts.append(p.text)

        flush()
        return sections

    @staticmethod
    def _split_by_pseudo_pages(paragraphs, source_name: str) -> list[LoadedSection]:
        sections: list[LoadedSection] = []
        for i in range(0, len(paragraphs), _PARAGRAPHS_PER_PSEUDO_PAGE):
            group = paragraphs[i : i + _PARAGRAPHS_PER_PSEUDO_PAGE]
            text = "\n".join(p.text for p in group).strip()
            if not text:
                continue
            pseudo_page = (i // _PARAGRAPHS_PER_PSEUDO_PAGE) + 1
            sections.append(
                LoadedSection(
                    text=text,
                    metadata={
                        "source": source_name,
                        "file_type": "docx",
                        "section": f"Section {pseudo_page}",
                        "section_index": pseudo_page,
                    },
                )
            )
        return sections
