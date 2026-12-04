# CLAUDE.md

## What this is

An agentic RAG research assistant for Computer Science papers (a final-year project).
A Flask website (`src/website/`) talks to a FastAPI service (`src/api/`). The agent
(`src/agent/pipeline.py`) asks Gemini to plan, searches papers with DRAGON+ in ChromaDB,
re-ranks with a cross-encoder, reflects, and has a local Gemma model (Ollama or
llama.cpp) write a cited answer. There is also an admin Control Center
(`src/api/control_center.py`, `src/website/templates/control_center.html`).

## Where things are

- `src/settings.py` — every setting and every folder/file path. Never write a path anywhere else.
- `src/website/` — Flask pages, users and saved chats (`accounts_and_chats.py`), templates, JS/CSS.
- `src/api/` — FastAPI: `server.py` (jobs, SSE progress, `/query`, `/graph`), `control_center.py` (`/admin/*`).
- `src/agent/` — `pipeline.py` (plan → search → re-rank → reflect → generate), `prompts.py`, `query_rewriter.py`, `evaluation.py`.
- `src/connections/` — anything that talks to an outside service or model: `gemini.py`, `paper_search.py` (arXiv, Semantic Scholar), `grobid.py`, `search_index.py` (ChromaDB + DRAGON+), `reranker.py`.
- `src/logic/` — our own pure rules, no network: citations, sections, citation graph, export formats, text cleaning, file helpers.
- `src/monitoring/activity_log.py` — SQLite event log, runtime config, prompt versions; imported as `telemetry`.
- `build_knowledge/stepN_*.py`, `fine_tuning/stepN_*` — scripts run by hand, in order.
- `experiments/<question>.py` — each answers one question and writes to `results/`.
- `local_data/` — git-ignored: PDFs, extracted text, ChromaDB, training data, SQLite databases, logs.
- `docs/` — for people only: `file-structure.md`, `decisions/`, `diagrams/`, `project_history.md`, `portfolio_summary.md`.

Full file table and the rule of thumb for new files: `docs/file-structure.md`.

## Run and test

```powershell
python -m unittest discover -s tests -v                              # 33 tests, no models/GPU/network
python -m uvicorn src.api.server:app --host 127.0.0.1 --port 8000    # API
python src/website/app.py                                            # website on :8001
.\start_app.ps1                                                      # both, in new windows
```

Answering needs GROBID (Docker, port 8070), Ollama (port 11434) and `GEMINI_API_KEY` in `.env`.
Heavy libraries (torch, transformers, chromadb) are imported lazily, so tests and imports
work without them. If the local `.venv` points to a Python from another machine, recreate it with
`py -3.11 -m venv .venv` and `pip install -r requirements.txt`.

## Working rules

- Plain English in names, docs and commit messages.
- New file? Outside service → `src/connections/`; our own rule → `src/logic/`; agent behaviour → `src/agent/`; page/route → `src/website/`; API endpoint → `src/api/`; ordered prep script → `build_knowledge/` or `fine_tuning/` with a `stepN_` prefix; a question with numbers → `experiments/`.
- Every new path goes in `src/settings.py`.
- Move files with `git mv`. If a change would alter behaviour, ask first.
- Never print or commit `.env` or anything in `local_data/` (user database holds password hashes).
- Commit or push only when asked. No Co-Authored-By or Claude attribution lines.
- Record significant structural decisions in `docs/decisions/` (next number, add it to the index).
