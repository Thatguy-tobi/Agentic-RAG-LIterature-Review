# Agentic RAG Pipeline for Academic Literature

This project is a defense-ready RAG system for Computer Science literature,
built as a layered client-server architecture (Flask presentation tier, FastAPI
application tier, ChromaDB data tier): it scrapes papers, extracts structured
text with GROBID, embeds them with DRAGON+, retrieves with a re-ranked
two-stage pipeline driven by an agentic loop, and answers with cited, streamed
responses through a Gemini-style web UI.

## Features

- Agentic routing: each question is routed to retrieve, fetch-then-retrieve, or
  ask-a-clarifying-question.
- Two-stage retrieval: DRAGON+ bi-encoder recall + cross-encoder re-ranking.
- ReAct loop: retrieve -> reflect on sufficiency -> refine query -> retrieve,
  with the reasoning steps streamed live.
- Section-aware retrieval: questions about "methods" or "results" filter to
  those sections of papers.
- Multi-style citations (APA, MLA, IEEE, AMA, Harvard, Chicago, Vancouver) with
  clickable in-text markers that jump to the source.
- Token-by-token streamed answers.
- Per-user accounts and saved conversations with recall.
- Citation-graph visualization of how the library connects.
- Export any answer to Markdown, HTML, BibTeX, or Word.
- An evaluation harness that measures retrieval quality and the re-ranker's lift.

## Services and modules

- `backend/main.py`: FastAPI service for research jobs, SSE progress, retrieval,
  generation, and the citation graph endpoint.
- `frontend/app.py`: Flask web GUI (login, Gemini-style chat, conversations,
  citation-style picker, export, graph page, live progress).
- `core/rag_pipeline.py`: the agentic pipeline (plan/route, ReAct loop, two-stage
  retrieval, generation, streaming).
- `core/phase0_scraper.py`: async arXiv/Semantic Scholar PDF downloader with deduplication.
- `core/phase1_extractor.py`: GROBID TEI extraction into JSON (sections + references).
- `core/query_transformer.py`: Gemini-powered boolean query transformer.
- `core/phase1_5_dataset_builder.py`: JSON chunking and flashcard dataset generation.
- `core/vector_store.py`: DRAGON+ embeddings + ChromaDB (section-aware).
- `core/reranker.py`: cross-encoder re-ranking (stage 2 of retrieval).
- `core/sections.py`: canonical section classifier.
- `core/citations.py`: multi-style citation formatting.
- `core/graph.py`: citation-graph builder.
- `core/exporters.py`: Markdown / HTML / BibTeX / DOCX export.
- `core/evaluation.py`: retrieval + answer-quality evaluation harness.

## Quick Start

1. Edit `.env` and add `GEMINI_API_KEY`.
2. Start GROBID:

```powershell
docker run --rm -p 8070:8070 lfoppiano/grobid:0.8.0
```

3. Install dependencies. Python 3.11 or 3.12 is recommended because GPU and vector database packages often publish wheels there first:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

4. Start the backend:

```powershell
uvicorn backend.main:app --reload --host 127.0.0.1 --port 8000
```

5. Start the frontend:

```powershell
python frontend/app.py
```

The default local frontend URL is `http://127.0.0.1:8001`. The default development login is `admin` / `admin123`. Change it before deployment.

## Using the app

- Pick a citation style from the "Cite" dropdown in the composer; answers cite in
  that style and the in-text markers are clickable (they open the source).
- Each answer can be exported via the format dropdown next to "Copy"
  (Markdown, Word, HTML, or BibTeX).
- Conversations are saved per user; reopen past chats from the left sidebar.
- The "Graph" link in the top bar opens the citation graph of the library.

## Evaluation

Measure retrieval quality and the re-ranker's contribution against the generated
flashcards (run from the project root with the retrieval stack available):

```powershell
python core/phase1_5_dataset_builder.py        # build flashcards (needs Gemini)
python -m core.evaluation --k 5 --limit 50      # Hit@k, MRR, bi-encoder vs two-stage
python -m core.evaluation --k 5 --limit 20 --judge   # also answer faithfulness/correctness
```

The report is saved to `data/datasets/eval_report.json`.

## Configuration knobs (`.env`)

- `ENABLE_RERANKER`, `RERANKER_MODEL`, `RERANK_CANDIDATES`: two-stage retrieval.
- `ENABLE_AGENT_LOOP`, `AGENT_MAX_ITERATIONS`: the ReAct loop (set the flag off
  for a single retrieval pass).
- `BACKEND_API_KEY`: when set, the backend requires a matching `X-API-Key` and the
  frontend attaches it (leave blank for open local development).
- `FLASK_DEBUG`: opt-in Flask debug mode (off by default).

## Re-indexing for sections and the citation graph

Section-aware retrieval and the citation graph rely on fields added later
(`sections`, `references`). Papers extracted before then lack these, so re-run
extraction and re-index after upgrading:

```powershell
python core/phase1_extractor.py    # re-extract: adds sections + references
```

Then run an ingest/research job (or re-index) so ChromaDB picks up the section
metadata.

## Linking a GGUF model through Ollama

This app can call Ollama for the final Gemma answer model. Keep the GGUF path out of the code and register it with Ollama instead.

1. Create a `Modelfile` next to the GGUF file:

```text
FROM ./your-gemma-model.gguf
```

2. From that folder, create the Ollama model:

```powershell
ollama create gemma-4-e4b -f Modelfile
ollama run gemma-4-e4b
```

3. In `.env`, use:

```text
LOCAL_LLM_PROVIDER=ollama
OLLAMA_BASE_URL=http://127.0.0.1:11434
OLLAMA_MODEL=gemma-4-e4b
```

On RunPod, repeat the same Ollama model creation inside the pod and set `OLLAMA_BASE_URL` to wherever the Ollama service is reachable from the FastAPI backend.
