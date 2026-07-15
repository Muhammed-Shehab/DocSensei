"""
rag/chunking.py
=================
Implements two interchangeable chunking strategies, both operating on
LangChain `Document` objects while preserving and enriching metadata
(page numbers, section names, chunk index) so citations can always be
traced back to their exact source location.

Strategy A: RecursiveCharacterTextSplitter
    Splits on a prioritized list of separators (paragraphs, then
    sentences, then words), which tends to produce more semantically
    coherent chunks.

Strategy B: CharacterTextSplitter
    Splits on a single separator (default: double newline), which is
    simpler and faster but can produce less coherent chunk boundaries
    on unstructured text.
"""

from __future__ import annotations

from enum import Enum

from langchain.text_splitter import CharacterTextSplitter, RecursiveCharacterTextSplitter
from langchain_core.documents import Document

from config import settings
from utils.logger import get_logger

logger = get_logger(__name__)


class ChunkingStrategy(str, Enum):
    RECURSIVE = "recursive"
    CHARACTER = "character"


STRATEGY_LABELS = {
    ChunkingStrategy.RECURSIVE: "Recursive Character Splitter (semantic-aware)",
    ChunkingStrategy.CHARACTER: "Character Splitter (fixed separator)",
}


def _build_splitter(strategy: ChunkingStrategy, chunk_size: int, chunk_overlap: int):
    if strategy == ChunkingStrategy.RECURSIVE:
        return RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""],
            length_function=len,
        )
    if strategy == ChunkingStrategy.CHARACTER:
        return CharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separator="\n\n",
            length_function=len,
        )
    raise ValueError(f"Unknown chunking strategy: {strategy}")


def chunk_documents(
    documents: list[Document],
    strategy: ChunkingStrategy | str = ChunkingStrategy.RECURSIVE,
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
) -> list[Document]:
    """Split a list of Documents into smaller, citation-friendly chunks.

    Each output chunk carries all of the parent document's metadata,
    plus a `chunk_index` (position within its parent) and a stable
    `chunk_id` derived from `doc_id` + `chunk_index`, used as the
    ChromaDB primary key.

    Args:
        documents: Page- or section-level Documents from the loaders.
        strategy: Which splitter to use ("recursive" or "character").
        chunk_size: Override the configured default chunk size (chars).
        chunk_overlap: Override the configured default chunk overlap (chars).

    Returns:
        A flat list of chunked Documents ready for embedding.
    """
    strategy = ChunkingStrategy(strategy)
    size = chunk_size or settings.chunk_size
    overlap = chunk_overlap or settings.chunk_overlap

    splitter = _build_splitter(strategy, size, overlap)

    all_chunks: list[Document] = []
    for doc in documents:
        # CharacterTextSplitter raises a warning (not an error) if the
        # separator isn't found and falls back to returning the whole
        # text as one chunk when it exceeds chunk_size; this is expected
        # and acceptable behavior for that strategy.
        pieces = splitter.split_text(doc.page_content)
        doc_id = doc.metadata.get("doc_id", "unknown")

        for i, piece in enumerate(pieces):
            if not piece.strip():
                continue
            chunk_metadata = dict(doc.metadata)
            chunk_metadata["chunk_index"] = i
            chunk_metadata["chunk_id"] = f"{doc_id}_{doc.metadata.get('page', doc.metadata.get('section_index', 0))}_{i}"
            chunk_metadata["chunking_strategy"] = strategy.value
            all_chunks.append(Document(page_content=piece, metadata=chunk_metadata))

    logger.info(
        "Chunked %d document(s) into %d chunk(s) using '%s' strategy (size=%d, overlap=%d).",
        len(documents),
        len(all_chunks),
        strategy.value,
        size,
        overlap,
    )
    return all_chunks
