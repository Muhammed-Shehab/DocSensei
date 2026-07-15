"""
evaluation/metrics.py
=======================
Metric computation helpers used by the chunking-strategy evaluation
harness (evaluation/evaluate.py). Kept separate from the harness itself
so metrics can be unit tested in isolation.
"""

from __future__ import annotations

from dataclasses import dataclass

from langchain_core.documents import Document


@dataclass
class RetrievalCase:
    """A single evaluation test case: a question with a known expected answer
    keyword/phrase that should appear in correctly retrieved context."""

    question: str
    expected_keyword: str
    should_be_answerable: bool = True


def keyword_hit(chunks: list[Document], expected_keyword: str) -> bool:
    """Return True if `expected_keyword` (case-insensitive) appears in any
    retrieved chunk's text. Used as a simple, fast proxy for retrieval
    accuracy without requiring a human-labeled gold retrieval set."""
    keyword = expected_keyword.lower()
    return any(keyword in chunk.page_content.lower() for chunk in chunks)


def retrieval_accuracy(hits: list[bool]) -> float:
    """Fraction of test cases where the expected keyword was retrieved."""
    if not hits:
        return 0.0
    return round(sum(hits) / len(hits), 4)


def average(values: list[float]) -> float:
    """Simple average, safe against empty lists."""
    if not values:
        return 0.0
    return round(sum(values) / len(values), 4)


def response_quality_score(answer: str, is_refusal: bool, expected_answerable: bool) -> float:
    """A lightweight heuristic response-quality score in [0, 1].

    This is NOT a substitute for human evaluation or an LLM-as-judge
    pipeline (both are noted as future scope in the report), but gives
    a reproducible, deterministic signal for comparing chunking
    strategies during automated evaluation runs:
      - 1.0 if the refusal behavior matches expectation
        (refused when it should, answered when it should)
      - 0.0 if the refusal behavior is wrong (hallucination risk, or
        an over-eager refusal on an answerable question)
      - partial credit based on answer length/citation presence for
        correctly-answered cases.
    """
    behaves_correctly = is_refusal != expected_answerable
    if not behaves_correctly:
        return 0.0

    if is_refusal:
        return 1.0

    has_citation = "[" in answer and "]" in answer
    length_ok = 20 <= len(answer) <= 2000
    score = 0.5
    score += 0.3 if has_citation else 0.0
    score += 0.2 if length_ok else 0.0
    return round(score, 4)
