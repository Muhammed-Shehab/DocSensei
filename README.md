# DocSensei

**PDF and DOCX Question Answering System using Retrieval-Augmented Generation (RAG)**

DocSensei lets you upload your own PDF and DOCX documents and ask questions about them in
plain English. Every answer is generated strictly from the content of your uploaded files,
with inline citations pointing back to the exact page (PDF) or section (DOCX) the claim came
from. If the answer isn't in your documents, DocSensei says so instead of guessing.

---

## Table of Contents

1. [Features](#features)
2. [Architecture](#architecture)
3. [Project Structure](#project-structure)
4. [Installation](#installation)
5. [Environment Setup](#environment-setup)
6. [Running the App](#running-the-app)
7. [Running Tests](#running-tests)
8. [Chunking Strategy Evaluation](#chunking-strategy-evaluation)
9. [Deployment (Streamlit Community Cloud)](#deployment-streamlit-community-cloud)
10. [License](#license)

---

## Features

- Upload multiple PDF and DOCX files at once
- Two selectable chunking strategies: Recursive vs. Character-based splitting
- Google Gemini embeddings (`gemini-embedding-001`) + Gemini chat model (`gemini-3.1-flash-lite`)
- Persistent vector storage with ChromaDB (automatic reload across sessions)
- Strict, grounded answers — refuses with `"I don't know based on the uploaded document."`
  when the answer isn't supported by your documents
- Inline citations: page numbers for PDFs, section names for DOCX
- Multi-turn conversation history in a chat-style UI
- Built-in evaluation module comparing the two chunking strategies across accuracy,
  quality, chunk count, indexing time, and retrieval latency — with charts
- Ready to deploy to Streamlit Community Cloud

---

## Architecture

```mermaid
flowchart TD
    A[User uploads PDF / DOCX] --> B[Document Loaders]
    B --> C[Chunking Module<br/>Recursive or Character splitter]
    C --> D[Gemini Embeddings]
    D --> E[(ChromaDB<br/>Persistent Vector Store)]

    F[User asks a question] --> G[Gemini Embeddings: embed query]
    G --> H[Retriever<br/>similarity search + threshold filter]
    E --> H
    H --> I{Relevant chunks found?}
    I -- No --> J["'I don't know based on the uploaded document.'"]
    I -- Yes --> K[Grounded Prompt Builder<br/>numbered context + citation rules]
    K --> L[Gemini Chat Model]
    L --> M[Answer with inline citations + confidence score]
```


---

## Project Structure

```
DocSensei/
├── app.py                     # Streamlit UI entry point
├── config.py                  # Centralized environment-based configuration
├── requirements.txt
├── README.md
├── LICENSE
├── .gitignore
├── .env.example
├── pytest.ini
├── .streamlit/
│   └── config.toml            # Streamlit theming
├── assets/
│   └── style.css               # Custom UI styling
├── loaders/
│   ├── pdf_loader.py            # Page-level PDF text extraction
│   ├── docx_loader.py           # Section-level DOCX text extraction
│   └── document_loader.py       # Unified dispatcher + error handling
├── models/
│   ├── gemini_client.py         # Gemini chat model wrapper
│   └── embeddings.py            # Gemini embedding model wrapper
├── rag/
│   ├── chunking.py              # Recursive & Character chunking strategies
│   └── pipeline.py              # Full RAG orchestration (index + query)
├── retriever/
│   └── retriever.py             # Similarity search + threshold filtering
├── vectorstore/
│   └── chroma_store.py          # Persistent ChromaDB wrapper
├── evaluation/
│   ├── metrics.py               # Metric computation helpers
│   └── evaluate.py              # Strategy comparison harness + charts
├── prompts/
│   └── system_prompt.py         # Grounded-answer system + user prompt templates
├── utils/
│   ├── logger.py                 # Centralized logging
│   └── helpers.py                 # Small shared utilities
└── tests/
    ├── test_loaders.py
    ├── test_chunking.py
    └── test_rag.py
```

---

## Installation

**Requirements:** Python 3.11+ and Git.

```bash
git clone <your-fork-or-this-repo-url> DocSensei
cd DocSensei

python3 -m venv venv
source venv/bin/activate        # On Windows: venv\Scripts\activate

pip install -r requirements.txt
```


---

## Environment Setup

1. Copy the example environment file:

   ```bash
   cp .env.example .env
   ```

2. Get a free Google Gemini API key at <https://aistudio.google.com/app/apikey>.

3. Open `.env` and set:

   ```
   GOOGLE_API_KEY=your_real_key_here
   ```

---

## Running the App

```bash
streamlit run app.py
```

Then open the URL Streamlit prints (usually `http://localhost:8501`) in your browser:

1. In the sidebar, choose a chunking strategy and upload one or more PDF/DOCX files.
2. Click **Index Documents**.
3. Switch to the **Chat** tab and ask questions. Every grounded answer will show a confidence
   badge and an expandable **Sources** panel with page/section citations.
4. Switch to the **Evaluation** tab to compare chunking strategies on the bundled sample
   documents (or your own, after indexing them).

---

## Running Tests

```bash
pytest
```

- `tests/test_loaders.py` — unit tests for PDF/DOCX extraction and metadata.
- `tests/test_chunking.py` — unit tests for both chunking strategies.
- `tests/test_rag.py` — integration tests for the full pipeline. The `TestRAGPipelineMocked`
  class runs fully offline using a fake embedding model. The `TestRAGPipelineLive` class
  exercises the real Gemini API and is **automatically skipped** unless a real
  `GOOGLE_API_KEY` is present in your environment.

---

## Chunking Strategy Evaluation

**From the Streamlit UI:** open the **Evaluation** tab and upload one or more PDF/DOCX files —
this is independent of whatever you've indexed in the Chat tab. An expandable **"Customize
evaluation questions"** table lets you add real questions and expected keywords relevant to
your uploaded content, since "retrieval accuracy" is only meaningful if the questions actually
match what's in the documents.

This indexes the given files with **both** chunking strategies, runs a fixed set of test
questions against each, and prints/saves a comparison of:

- Number of chunks produced
- Indexing time
- Average retrieval latency
- Retrieval accuracy (keyword-hit proxy)
- Average response quality (heuristic score)

Comparison is available interactively from the **Evaluation** tab in the Streamlit app.

---

## Deployment (Streamlit Community Cloud)

1. Push the project to a GitHub repository.
2. Create a new app in Streamlit Community Cloud and select the repository.
3. Set `app.py` as the main file.
4. Add the `GOOGLE_API_KEY` as a Streamlit secret.
5. Deploy the application. Streamlit Community Cloud will install `requirements.txt` automatically.

> **Note:** Never commit your `.env` file or expose your API key in the repository.

---

## License

Released under the [MIT License](LICENSE).
