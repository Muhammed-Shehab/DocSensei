"""
app.py
======
DocSensei - PDF & DOCX Question Answering with Retrieval-Augmented Generation.

Streamlit entry point. This module is intentionally "thin" — it wires
UI events to the RAGPipeline and evaluation harness defined in
rag/pipeline.py and evaluation/evaluate.py, and contains no business
logic of its own.

Run with:
    streamlit run app.py
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from config import settings
from rag.chunking import ChunkingStrategy, STRATEGY_LABELS
from rag.pipeline import RAGPipeline, RAGResponse
from utils.helpers import format_seconds, truncate_text
from utils.logger import get_logger

logger = get_logger(__name__)


def _stretch(fn, *args, **kwargs):
    """Call a Streamlit widget function 'full width', regardless of Streamlit version.

    Streamlit's "fill the container" keyword has churned across versions, and
    different widgets adopted/dropped each spelling at different times:
      1. Newest versions: `width="stretch"`.
      2. Older versions: `use_container_width=True`.
      3. Some widgets on some versions (notably older `st.image`) support
         neither — in that case, fall back to calling with no sizing kwarg
         at all rather than crashing; the widget just renders at its
         default size.
    Rather than pin one exact Streamlit version (which breaks for anyone on
    a slightly different install), this helper tries each option in order.
    """
    try:
        return fn(*args, width="stretch", **kwargs)
    except TypeError:
        pass
    try:
        return fn(*args, use_container_width=True, **kwargs)
    except TypeError:
        return fn(*args, **kwargs)

st.set_page_config(
    page_title="DocSensei - Document Q&A with RAG",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded",
)


def load_css() -> None:
    css_path = Path(settings.base_dir) / "assets" / "style.css"
    if css_path.exists():
        st.markdown(f"<style>{css_path.read_text()}</style>", unsafe_allow_html=True)


def init_session_state() -> None:
    defaults = {
        "chat_history": [],  # list of {"role": "user"/"assistant", "content": ..., "response": RAGResponse|None}
        "pipeline": None,
        "chunking_strategy": settings.default_chunk_strategy,
        "indexed": False,
        "config_error": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def get_pipeline(strategy: str) -> RAGPipeline | None:
    """Lazily create (or recreate on strategy change) the RAG pipeline."""
    needs_new = (
        st.session_state.pipeline is None
        or st.session_state.get("_pipeline_strategy") != strategy
    )
    if needs_new:
        try:
            st.session_state.pipeline = RAGPipeline(chunking_strategy=strategy)
            st.session_state._pipeline_strategy = strategy
            st.session_state.config_error = None
        except Exception as exc:  # noqa: BLE001
            logger.exception("Failed to initialize RAG pipeline")
            st.session_state.config_error = str(exc)
            return None
    return st.session_state.pipeline


def confidence_badge(confidence: float) -> str:
    if confidence >= 0.7:
        css_class, label = "confidence-high", "High confidence"
    elif confidence >= 0.4:
        css_class, label = "confidence-medium", "Medium confidence"
    else:
        css_class, label = "confidence-low", "Low confidence"
    return f'<span class="confidence-badge {css_class}">{label} ({confidence:.0%})</span>'


def render_header() -> None:
    st.markdown(
        """
        <div class="docsensei-header">
            <h1>📄 DocSensei</h1>
            <p>Ask questions about your PDF and DOCX documents — grounded, cited, hallucination-free answers powered by Gemini + RAG.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar() -> None:
    with st.sidebar:
        st.header("⚙️ Document Setup")

        strategy_choice = st.selectbox(
            "Chunking Strategy",
            options=[ChunkingStrategy.RECURSIVE.value, ChunkingStrategy.CHARACTER.value],
            format_func=lambda v: STRATEGY_LABELS[ChunkingStrategy(v)],
            index=0 if settings.default_chunk_strategy == "recursive" else 1,
            help=(
                "Recursive: splits on paragraphs/sentences/words for more coherent chunks.\n\n"
                "Character: splits on a fixed separator; simpler and faster, less semantic awareness."
            ),
        )
        st.session_state.chunking_strategy = strategy_choice

        uploaded_files = st.file_uploader(
            "Upload PDF or DOCX files",
            type=["pdf", "docx"],
            accept_multiple_files=True,
            help="You can upload multiple files at once.",
        )

        col_a, col_b = st.columns(2)
        index_clicked = _stretch(col_a.button, "🔎 Index Documents", type="primary")
        reset_clicked = _stretch(col_b.button, "🗑️ Reset Index")

        if reset_clicked:
            pipeline = get_pipeline(st.session_state.chunking_strategy)
            if pipeline:
                with st.spinner("Clearing vector store..."):
                    pipeline.reset_index()
                st.session_state.indexed = False
                st.session_state.chat_history = []
                st.success("Index cleared.")

        if index_clicked:
            if not uploaded_files:
                st.warning("Please upload at least one PDF or DOCX file first.")
            else:
                pipeline = get_pipeline(st.session_state.chunking_strategy)
                if pipeline:
                    files_payload = [(f.getvalue(), f.name) for f in uploaded_files]
                    with st.spinner(f"Indexing {len(files_payload)} file(s)... this may take a moment."):
                        try:
                            result = pipeline.index_files(files_payload)
                        except Exception as exc:  # noqa: BLE001
                            st.error(f"Indexing failed: {exc}")
                            logger.exception("Indexing failed")
                            result = None

                    if result:
                        st.session_state.indexed = True
                        st.success(
                            f"Indexed {len(result.successful_files)}/{result.total_files} file(s) "
                            f"→ {result.total_chunks} chunks in {format_seconds(result.indexing_time_seconds)}."
                        )
                        if result.failed_files:
                            for fname, err in result.failed_files:
                                st.error(f"❌ {fname}: {err}")

        st.divider()
        st.subheader("📚 Indexed Documents")
        pipeline = st.session_state.pipeline
        if pipeline:
            try:
                sources = pipeline.indexed_source_files()
                count = pipeline.indexed_document_count()
            except Exception:  # noqa: BLE001
                sources, count = [], 0
            if sources:
                st.caption(f"{count} chunk(s) across {len(sources)} file(s)")
                for s in sources:
                    st.markdown(f"<span class='status-pill'>📄 {s}</span>", unsafe_allow_html=True)
            else:
                st.caption("No documents indexed yet.")
        else:
            st.caption("No documents indexed yet.")

        st.divider()
        if _stretch(st.button, "🧹 Clear Conversation"):
            st.session_state.chat_history = []
            st.rerun()

        st.divider()
        st.caption("DocSensei v1.0 · RAG-powered document Q&A")


def render_citations(response: RAGResponse) -> None:
    if not response.citations:
        return
    with st.expander(f"📎 Sources ({len(response.citations)})", expanded=False):
        for c in response.citations:
            st.markdown(
                f"""
                <div class="citation-card">
                    <span class="citation-source">{c.marker} {c.source}</span> — {c.location}
                    <br/><span style="opacity:0.75;">"{truncate_text(c.excerpt, 220)}"</span>
                    <br/><span style="opacity:0.6; font-size:0.78rem;">similarity: {c.score:.2f}</span>
                </div>
                """,
                unsafe_allow_html=True,
            )


def render_chat() -> None:
    for turn in st.session_state.chat_history:
        with st.chat_message(turn["role"]):
            if turn["role"] == "user":
                st.markdown(turn["content"])
            else:
                response: RAGResponse = turn["response"]
                if response.is_refusal:
                    st.markdown(
                        f'<div class="refusal-box">🚫 {response.answer}</div>',
                        unsafe_allow_html=True,
                    )
                else:
                    st.markdown(response.answer)
                    st.markdown(confidence_badge(response.confidence), unsafe_allow_html=True)
                    render_citations(response)
                st.caption(
                    f"⏱️ Retrieval: {format_seconds(response.retrieval_latency_seconds)} · "
                    f"Generation: {format_seconds(response.generation_latency_seconds)}"
                )

    if prompt := st.chat_input("Ask a question about your uploaded documents..."):
        if not st.session_state.indexed:
            st.warning("Please upload and index at least one document before asking a question.")
            return

        st.session_state.chat_history.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        pipeline = get_pipeline(st.session_state.chunking_strategy)
        if not pipeline:
            st.error(st.session_state.config_error or "Pipeline is not configured.")
            return

        with st.chat_message("assistant"):
            with st.spinner("Retrieving relevant passages and generating a grounded answer..."):
                try:
                    response = pipeline.answer(prompt)
                except Exception as exc:  # noqa: BLE001
                    logger.exception("Answer generation failed")
                    st.error(f"Something went wrong while answering: {exc}")
                    return

            if response.is_refusal:
                st.markdown(f'<div class="refusal-box">🚫 {response.answer}</div>', unsafe_allow_html=True)
            else:
                st.markdown(response.answer)
                st.markdown(confidence_badge(response.confidence), unsafe_allow_html=True)
                render_citations(response)
            st.caption(
                f"⏱️ Retrieval: {format_seconds(response.retrieval_latency_seconds)} · "
                f"Generation: {format_seconds(response.generation_latency_seconds)}"
            )

        st.session_state.chat_history.append(
            {"role": "assistant", "content": response.answer, "response": response}
        )


def render_evaluation_tab() -> None:
    st.subheader("🧪 Chunking Strategy Evaluation")
    st.write(
        "Compare RecursiveCharacterTextSplitter vs. CharacterTextSplitter across retrieval "
        "accuracy, response quality, chunk count, indexing time, and retrieval latency."
    )

    eval_uploads = st.file_uploader(
        "Upload PDF or DOCX files to evaluate",
        type=["pdf", "docx"],
        accept_multiple_files=True,
        key="eval_uploader",
        help=(
            "Evaluation runs only against files uploaded here. This is independent of the "
            "documents indexed in the Chat tab — upload here to evaluate on your own content "
            "without affecting your chat index."
        ),
    )

    if eval_uploads:
        files_payload = [(f.getvalue(), f.name) for f in eval_uploads]
        st.caption(f"Evaluating against **{len(files_payload)} uploaded file(s)**: " + ", ".join(f.name for f in eval_uploads))
    else:
        files_payload = []
        st.info("Upload at least one PDF or DOCX file above to run an evaluation.")

    with st.expander("⚙️ Customize evaluation questions (optional)", expanded=bool(eval_uploads)):
        st.caption(
            "Add real questions relevant to your uploaded documents, along with a keyword you "
            "expect in the correct answer, and whether the question should be answerable at "
            "all (uncheck 'answerable' for an unrelated question to test refusal behavior). "
            "'Retrieval accuracy' is only meaningful if these questions actually match your "
            "content."
        )
        questions_df = pd.DataFrame(
            [{"question": "", "expected_keyword": "", "should_be_answerable": True}]
        )
        edited_df = _stretch(
            st.data_editor,
            questions_df,
            num_rows="dynamic",
            key="eval_questions_editor",
            column_config={
                "question": st.column_config.TextColumn("Question", width="large"),
                "expected_keyword": st.column_config.TextColumn("Expected keyword"),
                "should_be_answerable": st.column_config.CheckboxColumn("Should be answerable?"),
            },
        )

    custom_questions = [
        row for row in edited_df.to_dict("records")
        if str(row.get("question", "")).strip() and str(row.get("expected_keyword", "")).strip()
    ]

    if st.button("▶️ Run Comparison", type="primary"):
        if not files_payload:
            st.warning("No files available to evaluate. Upload at least one PDF/DOCX above.")
            return
        if not custom_questions:
            st.warning("Add at least one complete question (with an expected keyword) in the table above.")
            return
        from evaluation.evaluate import render_charts, run_comparison_from_files

        with st.spinner("Running both chunking strategies end-to-end... this may take a minute."):
            try:
                results = run_comparison_from_files(files_payload, test_questions=custom_questions)
                chart_paths = render_charts(results)
            except Exception as exc:  # noqa: BLE001
                logger.exception("Evaluation failed")
                st.error(f"Evaluation failed: {exc}")
                return

        cols = st.columns(2)
        for i, (name, result) in enumerate(results.items()):
            with cols[i % 2]:
                st.markdown(f"**{STRATEGY_LABELS[ChunkingStrategy(name)]}**")
                st.metric("Chunks produced", result.num_chunks)
                st.metric("Indexing time", format_seconds(result.indexing_time_seconds))
                st.metric("Avg retrieval latency", format_seconds(result.avg_retrieval_latency_seconds))
                st.metric("Retrieval accuracy", f"{result.retrieval_accuracy:.0%}")
                st.metric("Avg response quality", f"{result.avg_response_quality:.2f}")

        st.divider()
        st.markdown("**Comparison Charts**")
        chart_cols = st.columns(3)
        for i, path in enumerate(chart_paths):
            with chart_cols[i % 3]:
                _stretch(st.image, str(path))


def main() -> None:
    load_css()
    init_session_state()
    render_header()

    problems = settings.validate()
    if problems:
        for p in problems:
            st.error(f"⚠️ Configuration issue: {p}")
        st.info("Add a valid `GOOGLE_API_KEY` to your `.env` file (see `.env.example`) and restart the app.")
        st.stop()

    render_sidebar()

    tab_chat, tab_eval = st.tabs(["💬 Chat", "📊 Evaluation"])
    with tab_chat:
        render_chat()
    with tab_eval:
        render_evaluation_tab()


if __name__ == "__main__":
    main()
