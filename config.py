"""
config.py
=========
Central configuration module for DocSensei.

Loads environment variables via python-dotenv and exposes a single
`Settings` object that the rest of the application imports from.
Keeping configuration in one place makes the system easy to audit
and deploy (e.g. on Streamlit Community Cloud, where secrets are
injected as environment variables).
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

# Load the .env file (if present) into the process environment.
# This is a no-op in production environments (e.g. Streamlit Cloud)
# where secrets are already injected as real environment variables.
load_dotenv()

BASE_DIR = Path(__file__).resolve().parent


def _get_bool(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _get_int(name: str, default: int) -> int:
    value = os.getenv(name)
    try:
        return int(value) if value is not None else default
    except ValueError:
        return default


def _get_float(name: str, default: float) -> float:
    value = os.getenv(name)
    try:
        return float(value) if value is not None else default
    except ValueError:
        return default


@dataclass(frozen=True)
class Settings:
    """Immutable application settings, populated from environment variables."""

    # --- API credentials -----------------------------------------------
    google_api_key: str = field(default_factory=lambda: os.getenv("GOOGLE_API_KEY", ""))

    # --- Model configuration ---------------------------------------------
    gemini_chat_model: str = field(
        default_factory=lambda: os.getenv("GEMINI_CHAT_MODEL", "gemini-1.5-flash")
    )
    gemini_embedding_model: str = field(
        default_factory=lambda: os.getenv("GEMINI_EMBEDDING_MODEL", "models/gemini-embedding-001")
    )

    # --- Vector store -----------------------------------------------------
    chroma_persist_dir: str = field(
        default_factory=lambda: os.getenv(
            "CHROMA_PERSIST_DIR", str(BASE_DIR / "vectorstore" / "chroma_db")
        )
    )

    # --- Chunking -----------------------------------------------------------
    default_chunk_strategy: str = field(
        default_factory=lambda: os.getenv("DEFAULT_CHUNK_STRATEGY", "recursive")
    )
    chunk_size: int = field(default_factory=lambda: _get_int("CHUNK_SIZE", 1000))
    chunk_overlap: int = field(default_factory=lambda: _get_int("CHUNK_OVERLAP", 150))

    # --- Retrieval -----------------------------------------------------------
    retrieval_top_k: int = field(default_factory=lambda: _get_int("RETRIEVAL_TOP_K", 4))
    similarity_threshold: float = field(
        default_factory=lambda: _get_float("SIMILARITY_THRESHOLD", 0.35)
    )

    # --- Logging -----------------------------------------------------------
    log_level: str = field(default_factory=lambda: os.getenv("LOG_LEVEL", "INFO"))

    # --- Paths -----------------------------------------------------------
    base_dir: Path = BASE_DIR
    upload_dir: Path = BASE_DIR / "data" / "uploads"
    sample_docs_dir: Path = BASE_DIR / "data" / "sample_documents"
    logs_dir: Path = BASE_DIR / "logs"

    def validate(self) -> list[str]:
        """Return a list of human-readable configuration problems, if any."""
        problems: list[str] = []
        if not self.google_api_key or self.google_api_key == "your_google_gemini_api_key_here":
            problems.append(
                "GOOGLE_API_KEY is missing or is still the placeholder value. "
                "Set a real Gemini API key in your .env file."
            )
        if self.default_chunk_strategy not in {"recursive", "character"}:
            problems.append(
                f"DEFAULT_CHUNK_STRATEGY='{self.default_chunk_strategy}' is invalid. "
                "Use 'recursive' or 'character'."
            )
        if self.chunk_overlap >= self.chunk_size:
            problems.append("CHUNK_OVERLAP must be smaller than CHUNK_SIZE.")
        return problems


settings = Settings()

# Ensure required runtime directories exist.
settings.upload_dir.mkdir(parents=True, exist_ok=True)
settings.sample_docs_dir.mkdir(parents=True, exist_ok=True)
settings.logs_dir.mkdir(parents=True, exist_ok=True)
Path(settings.chroma_persist_dir).mkdir(parents=True, exist_ok=True)
