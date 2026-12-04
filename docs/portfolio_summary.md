# Agentic RAG Pipeline for Academic Literature

> **Note (2026-12-05):** this was written before the folders were renamed, so it uses the
> old file names (`core/`, `backend/`, `frontend/`, `scripts/`, `data/`). The old → new table is in
> [decisions/0001-folders-named-for-a-newcomer.md](decisions/0001-folders-named-for-a-newcomer.md).

## Entry fields
- title: Agentic RAG assistant for Computer Science literature review
- summary: A web app that finds, extracts and indexes CS papers, then answers questions with cited, streamed answers from an agentic retrieval loop.
- date: 2026-07-07 — commit `92939dd` "Control Center (telemetry, admin API, dashboard), futuristic landing, logout to landing" [git log]. The later commit `9cc31a2` (same day) only removes 15 lines of landing-page labels, so it is not counted as meaningful [git log --stat].
- first commit date: 2026-07-07 — commit `239534a` "Initial commit: Agentic RAG for CS literature review" [git log]. Note: PROJECT_HISTORY.md describes work dated 2026-06-02, before the first commit, so the git history does not show the full timeline [PROJECT_HISTORY.md].
- status: in-progress (uncertain). The README calls the system "defense-ready" and every item in the 10-phase feature roadmap is marked DONE [README.md, PROJECT_HISTORY.md]. However, a "Current TODOs" list remains (e.g. deployment configs for Render and RunPod, a production database option, tests for accounts and scraper ranking) [PROJECT_HISTORY.md], and no G-Tuning comparison or evaluation results are committed [git ls-files, .gitignore]. Needs confirmation.
- tech:
  - Python [requirements.txt]
  - FastAPI, Uvicorn [requirements.txt, backend/main.py, Dockerfile]
  - Flask, Flask-Login, Werkzeug [requirements.txt, frontend/app.py]
  - Pydantic, pydantic-settings, python-dotenv [requirements.txt, core/config.py]
  - aiohttp, Requests [requirements.txt, core/phase0_scraper.py, core/rag_pipeline.py]
  - PyTorch, Hugging Face Transformers, Accelerate [requirements.txt, core/vector_store.py, core/reranker.py, core/rag_pipeline.py]
  - ChromaDB [requirements.txt, core/vector_store.py]
  - DRAGON+ embedding models (facebook/dragon-plus-context-encoder / query-encoder) [.env.example, core/config.py]
  - Cross-encoder ms-marco-MiniLM-L-6-v2 [core/config.py, core/reranker.py]
  - Google Gemini via google-generativeai [requirements.txt, core/gemini_client.py]
  - Gemma 4 (E4B) served through Ollama, llama.cpp server, or Transformers [core/rag_pipeline.py, core/config.py, scripts/Modelfile]
  - GROBID 0.8.0 (run in Docker) [README.md, core/phase1_extractor.py]
  - arxiv (Python package), Semantic Scholar API [requirements.txt, core/phase0_scraper.py]
  - SQLite [frontend/models.py, core/telemetry.py]
  - python-docx [requirements.txt, core/exporters.py]
  - PEFT, Unsloth (model-merge scripts only) [scripts/merge_lora.py, scripts/merge_unsloth.py]
  - JavaScript, HTML, CSS (no front-end framework) [frontend/static/js/, frontend/templates/, frontend/static/css/]
  - Docker [Dockerfile], Gunicorn [requirements-frontend.txt], PowerShell [run_all.ps1]
  - PlantUML, draw.io (design diagrams) [docs/diagrams/]
- repo: https://github.com/Thatguy-tobi/Final-Year-Project.git [git remote -v]
- private: false — GitHub reports the repository as PUBLIC [gh repo view]
- live: none — no demo or deployed URL appears in the repo; only localhost URLs are given [README.md, run_all.ps1]
- category: AI research assistant
- highlight: 7 citation styles (APA, MLA, IEEE, AMA, Harvard, Chicago, Vancouver) [README.md, core/citations.py]

## The problem
Reviewing Computer Science literature means finding relevant papers, reading their structure, and citing them correctly. The project aims to answer questions about CS papers with grounded, cited answers instead of answers from a model's memory [README.md, scripts/build_gtuning_dataset.py]. The repo also notes a specific problem with an earlier fine-tuned model: the v1 training data had no context or citations, which "produced a model that confidently ignores retrieved evidence" [scripts/build_gtuning_dataset.py].

## What I built
- A FastAPI backend that runs research jobs: optionally searches and downloads papers, extracts them with GROBID, indexes them, and answers, with progress streamed over Server-Sent Events [backend/main.py, README.md].
- Agentic routing: Gemini decides per question whether to answer from the library (`rag`), fetch new papers first (`download_then_rag`), or ask a clarifying question (`clarify`) [PROJECT_HISTORY.md, core/rag_pipeline.py].
- Two-stage retrieval: DRAGON+ bi-encoder recall into ChromaDB, then cross-encoder re-ranking, with at most 2 chunks per paper by default [core/rag_pipeline.py, core/reranker.py].
- A ReAct-style loop (retrieve → reflect → refine query → retrieve), capped by `AGENT_MAX_ITERATIONS` (default 2), with the steps shown live in the UI [core/rag_pipeline.py, core/config.py, PROJECT_HISTORY.md].
- Section-aware retrieval: headings are mapped to canonical sections (abstract, introduction, related_work, method, experiment, results, discussion, conclusion) and retrieval can be filtered to one [core/sections.py, PROJECT_HISTORY.md].
- Citations in 7 styles with clickable in-text markers that jump to the source [core/citations.py, frontend/static/js/chat.js, PROJECT_HISTORY.md].
- Token-by-token streamed answers from Ollama or llama.cpp [core/rag_pipeline.py, PROJECT_HISTORY.md].
- A Flask web app with registration, login, hashed passwords, admin user management, and saved per-user conversations in SQLite [frontend/app.py, frontend/models.py, PROJECT_HISTORY.md].
- A citation-graph page drawn by a self-written force-directed SVG renderer (no external library) [core/graph.py, frontend/static/js/graph.js, PROJECT_HISTORY.md].
- Export of an answer and its sources to Markdown, HTML, BibTeX, or Word [core/exporters.py].
- An evaluation harness that reports Hit@k and MRR for the bi-encoder alone vs. with the re-ranker, and optionally uses Gemini to judge faithfulness and correctness [core/evaluation.py].
- A "Control Center" admin dashboard with 8 sections (Overview, Documents, Retrieval, Generation, Evaluation, Analytics, Observability, Administration), backed by a telemetry event log in SQLite, runtime config toggles, prompt versioning, and user thumbs-up/down feedback [frontend/templates/control_center.html, backend/admin.py, core/telemetry.py].
- Fine-tuning support scripts ("G-Tuning"): a builder that turns raw Q&A into grounded (prompt with context, cited answer) pairs with refusal examples and a paper-level validation split; scripts to merge LoRA adapters; an Ollama Modelfile; and a script to compare the fine-tuned model against a baseline [scripts/build_gtuning_dataset.py, scripts/merge_lora.py, scripts/merge_unsloth.py, scripts/Modelfile, scripts/compare_gtuning.py].
- 32 unit tests (24 for core logic, 8 for telemetry) that run without models, network, or GPU [tests/test_core.py, tests/test_telemetry.py].

## How it's built
Three tiers: a Flask presentation tier, a FastAPI application tier, and a ChromaDB data tier [README.md]. The browser only talks to Flask, which proxies to FastAPI server-to-server [backend/main.py]. When `BACKEND_API_KEY` is set, FastAPI requires a matching `X-API-Key` header, compared in constant time [backend/main.py, README.md]. The split is intended so the Flask UI can run on Render and the FastAPI backend on a GPU machine such as RunPod [PROJECT_HISTORY.md, requirements-frontend.txt, Dockerfile].

Answer flow: plan (one Gemini call returns route, rewritten query, and target section) → retrieve with DRAGON+ → re-rank with the cross-encoder → reflect with Gemini → repeat or stop → attach citation markers → generate with the local Gemma model → return answer, sources, and agent trace [core/rag_pipeline.py]. Ingestion flow: arXiv / Semantic Scholar search and download → GROBID extraction to JSON (sections, references, cleaned text) → chunking (220 words, 40-word overlap) → DRAGON+ embeddings into ChromaDB [core/phase0_scraper.py, core/phase1_extractor.py, core/text_cleaning.py, core/vector_store.py]. Gemini calls fall back to safe defaults so the pipeline keeps working without it [core/rag_pipeline.py]. Every stage emits telemetry events tied by a trace id; telemetry is fail-open [core/telemetry.py].

```text
FYP/
├── backend/        FastAPI API (main.py) and Control Center admin API (admin.py)
├── core/           pipeline: scraper, GROBID extractor, vector store, reranker,
│                   RAG pipeline, prompts, citations, graph, exporters,
│                   evaluation, telemetry, config
├── frontend/       Flask app, SQLite models, Jinja templates, static JS/CSS
├── scripts/        G-Tuning dataset builder, model merge/compare, Ollama Modelfile
├── tests/          unittest suites for core logic and telemetry
├── docs/diagrams/  architecture, use case, class, sequence, activity,
│                   component, deployment diagrams (PlantUML / draw.io)
├── Dockerfile      backend GPU image
└── run_all.ps1     local Windows launcher
```
[git ls-files]

## Challenges
- The backend blocked its own event loop while embedding and generating; fixed by moving that work to `asyncio.to_thread` [PROJECT_HISTORY.md].
- DRAGON+ encoders were reloaded on every job; fixed by reusing one store [PROJECT_HISTORY.md].
- Deduplication never matched because the scraper and Chroma used different paper ids; fixed by storing the scraper id as `source_paper_id` [PROJECT_HISTORY.md].
- Agentic routing was computed but never acted on; later made to change behaviour [PROJECT_HISTORY.md].
- The scraper downloaded broad, unrelated papers; fixed with query normalisation, Gemini query optimisation, relevance sorting and title-match ranking [PROJECT_HISTORY.md].
- Old PDFs contaminated new runs; fixed by processing only the current job's PDFs [PROJECT_HISTORY.md].
- The frontend timed out waiting for jobs, and the stop button triggered form validation instead of stopping [PROJECT_HISTORY.md].
- Small local models returned empty answers on long or noisy prompts; handled by logging `done_reason`, raising Ollama's context window, retrying with reduced context, and cleaning PDF text artifacts [git log 239534a, core/rag_pipeline.py, core/text_cleaning.py, core/prompts.py].
- Semantic Scholar rate limits (HTTP 429); calls are serialised and spaced about 1.1 s apart, with arXiv as fallback [core/phase0_scraper.py, .env.example].
- Merging the LoRA adapter crashed on Colab due to memory; a RunPod GPU script was written instead, plus an Unsloth-specific merge for layers vanilla PEFT could not merge [scripts/merge_lora.py, scripts/merge_unsloth.py].
- Publication-grade citations need page and volume data that GROBID does not expose per chunk, so reference lines are best-effort [core/citations.py].
- The day/night theme toggle threw because `theme.js` ran before `<body>` existed [PROJECT_HISTORY.md].

## What I learned
Needs Tobi's input. (The repo explains design reasons, e.g. why a cross-encoder follows a bi-encoder, and that long rule-heavy prompts degraded small local models [core/reranker.py, core/prompts.py], but it does not state personal lessons.)

## Architecture for a diagram
- parts:
  - Browser: the user's web client
  - Flask frontend: login, chat UI, conversations, export, graph page, admin proxy; owns the SQLite user/chat DB
  - FastAPI backend: research and ingest jobs, SSE progress, admin API, API-key check
  - Agentic RAG pipeline: plan, retrieve, re-rank, reflect, generate with citations
  - ChromaDB: stores DRAGON+ embeddings of paper chunks
  - External services: Gemini, arXiv / Semantic Scholar, GROBID
  - Local LLM: Gemma 4 via Ollama, llama.cpp, or Transformers
- connections:
  - Browser -> Flask frontend: sends questions, uploads, logins
  - Flask frontend -> FastAPI backend: proxies requests with X-API-Key
  - FastAPI backend -> Agentic RAG pipeline: runs jobs
  - Agentic RAG pipeline -> Gemini: routing, query rewrite, reflection
  - Agentic RAG pipeline -> arXiv / Semantic Scholar: finds and downloads papers
  - Agentic RAG pipeline -> GROBID: converts PDFs to structured text
  - Agentic RAG pipeline -> ChromaDB: indexes and searches chunks
  - Agentic RAG pipeline -> Local LLM: generates the cited answer
  - FastAPI backend -> Browser (via Flask): streams progress and answer tokens over SSE

[README.md, docs/diagrams/00_architecture.md, backend/main.py, frontend/app.py]

## Cover suggestion
A short screen recording of the chat page (`/chat`) answering one question: the live reasoning steps (search → reflect → refine), the answer streaming in, then clicking an inline citation pill so the matching source card opens. Choose a citation style from the "Cite" dropdown first. This shows the agent loop, streaming, and citations in one capture [README.md, frontend/templates/chat.html, frontend/static/js/chat.js]. A still alternative is the Control Center Overview page (`/admin`) [frontend/templates/control_center.html]. Use the real app with a populated library; do not use the landing page metric card (see Open questions).

## Open questions
- Is the project finished or still in progress? The "Current TODOs" list in PROJECT_HISTORY.md is partly stale (e.g. "persistent chat history" is listed but was built in Phase 4).
- The landing page shows "Retrieval hit@5 0.92" [frontend/templates/landing.html]. No evaluation report is committed (`data/` is gitignored), so this number cannot be verified from the repo. Is it a real measured result or a placeholder? Do not use it until confirmed.
- Were the evaluation (`core/evaluation.py`) and G-Tuned vs. baseline comparison (`scripts/compare_gtuning.py`) ever run? What were the results, how many papers and flashcards?
- Was the fine-tuned model actually trained and served? Scripts mention `checkpoint-5547` and an A6000 RunPod pod, but no results are in the repo [scripts/merge_lora.py, scripts/compare_gtuning.py].
- Was it ever deployed to Render / RunPod? No live URL is in the repo.
- Which Gemma variant and Gemini model were used in practice? Defaults differ between files (`gemma-4-E4b` / `gemma-4-26b` in core/config.py vs. `gemma4:e4b` in .env.example; `gemini-1.5-flash` default).
- Work before 2026-07-07 is described in PROJECT_HISTORY.md (dated 2026-06-02) but is not in git history. When did the project actually start?
- The initial commit carries a `Co-Authored-By: Claude Fable 5` trailer [git log 239534a]. How should AI-assisted development be described on the portfolio?
- Is this a solo project? Git shows one author (Oluwatobi Akinola) [git log].
- `beautifulsoup4`, `lxml`, `httpx`, `numpy`, and `semanticscholar` are in requirements.txt but not imported by any tracked Python file; Semantic Scholar is called over raw HTTP. Should they be listed as tech?
- `.claude/launch.json` points to a different machine path (`C:\Users\Work\Documents\FYP`) and port 9001, while the app defaults to 8001. Not relevant to the portfolio, but worth knowing.
- The default dev login `admin / admin123` is documented in README.md; make sure it is not used on any public demo.
- What did you learn? (See "What I learned".)

## Sources read
- Git: `git log` (full messages and `--stat`), `git ls-files`, `git remote -v`, `git branch -a`, `gh repo view` (visibility)
- README.md, PROJECT_HISTORY.md
- requirements.txt, requirements-frontend.txt, .env.example, Dockerfile, .dockerignore, .gitignore, run_all.ps1, .claude/launch.json
- backend/main.py (setup, middleware, job functions, routes), backend/admin.py (docstring, routes)
- core/rag_pipeline.py, core/config.py (in full)
- Module docstrings, function/route listings, and targeted lines of: core/citations.py, core/evaluation.py, core/exporters.py, core/gemini_client.py, core/graph.py, core/phase0_scraper.py, core/phase1_5_dataset_builder.py, core/phase1_extractor.py, core/prompts.py, core/query_transformer.py, core/reranker.py, core/sections.py, core/telemetry.py, core/text_cleaning.py, core/utils.py, core/vector_store.py, frontend/app.py, frontend/models.py
- scripts/Modelfile (in full); docstrings and arguments of scripts/build_gtuning_dataset.py, scripts/compare_gtuning.py, scripts/merge_lora.py, scripts/merge_unsloth.py
- tests/test_core.py, tests/test_telemetry.py (test names and docstrings)
- docs/diagrams/00_architecture.md
- frontend/templates/control_center.html, frontend/templates/landing.html (in full)
- frontend/static/js/chat.js, frontend/static/js/admin.js (searched for feedback and section renderers only)
- Not read in detail: the PlantUML/draw.io diagram sources, the other templates, CSS files, graph.js, landing.js, theme.js
