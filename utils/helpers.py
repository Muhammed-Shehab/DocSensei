"""
utils/helpers.py
=================
Small, reusable utility functions shared across the DocSensei codebase.
"""

from __future__ import annotations

import hashlib
import re
import time
from contextlib import contextmanager
from typing import Iterator


def sanitize_filename(filename: str) -> str:
    """Strip path components and unsafe characters from an uploaded filename."""
    name = filename.replace("\\", "/").split("/")[-1]
    name = re.sub(r"[^A-Za-z0-9._\-]", "_", name)
    return name or "unnamed_file"


def file_hash(file_bytes: bytes) -> str:
    """Return a short, stable SHA-256 hash for a file's contents.

    Used to detect duplicate uploads and to build deterministic
    document IDs for ChromaDB.
    """
    return hashlib.sha256(file_bytes).hexdigest()[:16]


def truncate_text(text: str, max_chars: int = 240) -> str:
    """Truncate text to `max_chars`, adding an ellipsis if shortened."""
    text = text.strip().replace("\n", " ")
    if len(text) <= max_chars:
        return text
    return text[: max_chars - 1].rstrip() + "…"


@contextmanager
def timer() -> Iterator[dict]:
    """Context manager that measures wall-clock elapsed time in seconds.

    Usage:
        with timer() as t:
            do_work()
        print(t["elapsed"])
    """
    result: dict = {"elapsed": 0.0}
    start = time.perf_counter()
    try:
        yield result
    finally:
        result["elapsed"] = time.perf_counter() - start


def format_seconds(seconds: float) -> str:
    """Format a duration in seconds as a human-readable string."""
    if seconds < 1:
        return f"{seconds * 1000:.0f} ms"
    return f"{seconds:.2f} s"


def clamp(value: float, low: float, high: float) -> float:
    """Clamp `value` into the inclusive range [low, high]."""
    return max(low, min(high, value))
