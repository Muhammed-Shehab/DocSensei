"""
evaluation/evaluate.py
=========================
Evaluation harness that compares the two chunking strategies
(RecursiveCharacterTextSplitter vs. CharacterTextSplitter) across:

  - Retrieval accuracy   (keyword-hit proxy against labeled test cases)
  - Response quality      (heuristic score, see metrics.py)
  - Number of chunks produced
  - Indexing time
  - Retrieval latency

Can be run standalone:

    python -m evaluation.evaluate --files data/sample_documents/*.pdf

Or imported and driven from the Streamlit "Evaluation" tab.

Charts are rendered with matplotlib and saved as PNG files under
evaluation/charts/ so the college report can embed them directly.
"""

from __future__ import annotations

import argparse
import glob
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless backend, safe for servers/CI
import matplotlib.pyplot as plt  # noqa: E402

from config import settings
from rag.chunking import ChunkingStrategy
from rag.pipeline import RAGPipeline
from utils.helpers import timer
from utils.logger import get_logger

logger = get_logger(__name__)

RESULTS_DIR = Path(settings.base_dir) / "evaluation" / "results"
CHARTS_DIR = Path(settings.base_dir) / "evaluation" / "charts"

# Default evaluation question set. These are intentionally generic so they
# work reasonably against the bundled sample documents, but for a real
# evaluation you should replace `expected_keyword` with terms known to be
# in your own documents.
DEFAULT_TEST_QUESTIONS: list[dict] = [
    {
        "question": "What is the main purpose of this system?",
        "expected_keyword": "retrieval",
        "should_be_answerable": True,
    },
    {
        "question": "What technology is used to store embeddings?",
        "expected_keyword": "chroma",
        "should_be_answerable": True,
    },
    {
        "question": "What is the capital of the moon?",
        "expected_keyword": "moon capital",
        "should_be_answerable": False,
    },
]


@dataclass
class StrategyResult:
    strategy: str
    num_chunks: int
    indexing_time_seconds: float
    avg_retrieval_latency_seconds: float
    retrieval_accuracy: float
    avg_response_quality: float
    per_question: list[dict] = field(default_factory=list)


def _load_files_as_bytes(file_paths: list[str]) -> list[tuple[bytes, str]]:
    files = []
    for path in file_paths:
        p = Path(path)
        if p.exists() and p.is_file():
            files.append((p.read_bytes(), p.name))
        else:
            logger.warning("Skipping missing evaluation file: %s", path)
    return files


def evaluate_strategy(
    strategy: ChunkingStrategy,
    files: list[tuple[bytes, str]],
    test_questions: list[dict] | None = None,
    persist_directory: str | None = None,
) -> StrategyResult:
    """Run the full index+query evaluation for a single chunking strategy."""
    from evaluation.metrics import (  # local import avoids a circular import at module load time
        average,
        response_quality_score,
    )

    questions = test_questions or DEFAULT_TEST_QUESTIONS

    pipeline = RAGPipeline(
        chunking_strategy=strategy,
        persist_directory=persist_directory or str(Path(settings.chroma_persist_dir).parent / "eval_chroma_db" / strategy.value),
    )
    pipeline.reset_index()

    indexing_result = pipeline.index_files(files)

    per_question = []
    latencies = []
    quality_scores = []
    accuracy_hits = []

    for case in questions:
        response = pipeline.answer(case["question"])
        latencies.append(response.retrieval_latency_seconds)

        retrieved_text = " ".join(c.excerpt for c in response.citations) + " " + response.answer
        hit = case["expected_keyword"].lower() in retrieved_text.lower() or (
            response.is_refusal and not case["should_be_answerable"]
        )
        accuracy_hits.append(hit)

        quality = response_quality_score(
            response.answer, response.is_refusal, case["should_be_answerable"]
        )
        quality_scores.append(quality)

        per_question.append(
            {
                "question": case["question"],
                "answer": response.answer,
                "is_refusal": response.is_refusal,
                "confidence": response.confidence,
                "retrieval_latency_seconds": response.retrieval_latency_seconds,
                "hit": hit,
                "quality_score": quality,
            }
        )

    return StrategyResult(
        strategy=strategy.value,
        num_chunks=indexing_result.total_chunks,
        indexing_time_seconds=indexing_result.indexing_time_seconds,
        avg_retrieval_latency_seconds=average(latencies),
        retrieval_accuracy=average([1.0 if h else 0.0 for h in accuracy_hits]),
        avg_response_quality=average(quality_scores),
        per_question=per_question,
    )


def run_comparison_from_files(
    files: list[tuple[bytes, str]], test_questions: list[dict] | None = None
) -> dict[str, StrategyResult]:
    """Run both chunking strategies over an in-memory file set and return results.

    Unlike `run_comparison`, this does not read from disk — it accepts
    (file_bytes, filename) tuples directly, which is what the Streamlit UI
    has on hand for files the user just uploaded (whether or not they've
    been indexed into the live vector store yet).
    """
    if not files:
        raise ValueError("No valid files found to evaluate.")

    results = {}
    for strategy in (ChunkingStrategy.RECURSIVE, ChunkingStrategy.CHARACTER):
        logger.info("Evaluating strategy: %s", strategy.value)
        with timer() as t:
            results[strategy.value] = evaluate_strategy(strategy, files, test_questions)
        logger.info("Strategy %s evaluated in %.2fs.", strategy.value, t["elapsed"])

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_DIR / "comparison_results.json", "w", encoding="utf-8") as f:
        json.dump({k: asdict(v) for k, v in results.items()}, f, indent=2)

    return results


def run_comparison(
    file_paths: list[str], test_questions: list[dict] | None = None
) -> dict[str, StrategyResult]:
    """Run both chunking strategies over a set of files given as disk paths.

    Thin wrapper around `run_comparison_from_files` for CLI / script usage
    (see `main()` below), where files are referenced by path rather than
    already loaded into memory.
    """
    files = _load_files_as_bytes(file_paths)
    if not files:
        raise ValueError("No valid files found to evaluate. Check the provided paths.")
    return run_comparison_from_files(files, test_questions)


def render_charts(results: dict[str, StrategyResult]) -> list[Path]:
    """Render comparison bar charts and save them as PNG files.

    Returns the list of file paths written.
    """
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    strategies = list(results.keys())
    saved_paths: list[Path] = []

    metrics_to_plot = [
        ("num_chunks", "Number of Chunks", "chunks"),
        ("indexing_time_seconds", "Indexing Time", "seconds"),
        ("avg_retrieval_latency_seconds", "Avg Retrieval Latency", "seconds"),
        ("retrieval_accuracy", "Retrieval Accuracy", "score (0-1)"),
        ("avg_response_quality", "Avg Response Quality", "score (0-1)"),
    ]

    for attr, title, ylabel in metrics_to_plot:
        values = [getattr(results[s], attr) for s in strategies]

        fig, ax = plt.subplots(figsize=(5, 4))
        bars = ax.bar(strategies, values, color=["#4C72B0", "#DD8452"])
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.bar_label(bars, fmt="%.3f")
        fig.tight_layout()

        out_path = CHARTS_DIR / f"{attr}.png"
        fig.savefig(out_path, dpi=150)
        plt.close(fig)
        saved_paths.append(out_path)
        logger.info("Saved chart: %s", out_path)

    return saved_paths


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate DocSensei chunking strategies.")
    parser.add_argument(
        "--files",
        nargs="+",
        default=[str(settings.sample_docs_dir / "*")],
        help="Glob pattern(s) or file paths to evaluate against.",
    )
    args = parser.parse_args()

    expanded_paths: list[str] = []
    for pattern in args.files:
        expanded_paths.extend(glob.glob(pattern))

    if not expanded_paths:
        print("No files matched. Provide --files with valid paths or globs.")
        return

    results = run_comparison(expanded_paths)
    chart_paths = render_charts(results)

    print("\n=== DocSensei Chunking Strategy Comparison ===\n")
    for name, result in results.items():
        print(f"Strategy: {name}")
        print(f"  Chunks produced:        {result.num_chunks}")
        print(f"  Indexing time (s):      {result.indexing_time_seconds:.3f}")
        print(f"  Avg retrieval latency:  {result.avg_retrieval_latency_seconds:.3f}")
        print(f"  Retrieval accuracy:     {result.retrieval_accuracy:.3f}")
        print(f"  Avg response quality:   {result.avg_response_quality:.3f}")
        print()

    print(f"Charts saved to: {CHARTS_DIR}")
    print(f"Raw results saved to: {RESULTS_DIR / 'comparison_results.json'}")


if __name__ == "__main__":
    main()
