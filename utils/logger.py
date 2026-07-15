"""
utils/logger.py
================
Centralized logging configuration for DocSensei.

Provides a single `get_logger(name)` factory so every module logs in a
consistent format, both to the console and to a rotating log file under
`logs/docsensei.log`.
"""

from __future__ import annotations

import logging
import sys
from logging.handlers import RotatingFileHandler
from pathlib import Path

from config import settings

_LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"

_configured_loggers: set[str] = set()


def get_logger(name: str) -> logging.Logger:
    """Return a configured logger for the given module name.

    Idempotent: calling this multiple times with the same name will not
    duplicate handlers.
    """
    logger = logging.getLogger(name)

    if name in _configured_loggers:
        return logger

    level = getattr(logging, settings.log_level.upper(), logging.INFO)
    logger.setLevel(level)
    logger.propagate = False

    formatter = logging.Formatter(_LOG_FORMAT, datefmt=_DATE_FORMAT)

    # Console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)
    console_handler.setLevel(level)
    logger.addHandler(console_handler)

    # Rotating file handler (5 MB per file, keep 3 backups)
    try:
        log_path = Path(settings.logs_dir) / "docsensei.log"
        file_handler = RotatingFileHandler(
            log_path, maxBytes=5 * 1024 * 1024, backupCount=3, encoding="utf-8"
        )
        file_handler.setFormatter(formatter)
        file_handler.setLevel(level)
        logger.addHandler(file_handler)
    except OSError:
        # File system may be read-only in some deployment environments
        # (e.g. certain container platforms). Console logging still works.
        logger.warning("Could not attach file log handler; continuing with console logging only.")

    _configured_loggers.add(name)
    return logger
