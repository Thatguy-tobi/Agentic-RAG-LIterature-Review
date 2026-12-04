# Project History

> **Note (2026-12-05):** this was written before the folders were renamed, so it uses the
> old file names (`core/`, `backend/`, `frontend/`, `scripts/`, `data/`). The old → new table is in
> [decisions/0001-folders-named-for-a-newcomer.md](decisions/0001-folders-named-for-a-newcomer.md).

## Project Architecture Decisions

This project is an Agentic RAG system for Computer Science academic papers.

Main services:

- `frontend/app.py`: Flask frontend for login, account management, chat UI, PDF upload, and progress display.
- `backend/main.py`: FastAPI backend for research jobs, ingestion progress, PDF processing, retrieval, and generation.
- `core/phase0_scraper.py`: async arXiv/Semantic Scholar paper search and download with deduplication.
- `core/phase1_extractor.py`: sends PDFs to GROBID and saves structured JSON.
- `core/query_transformer.py`: uses Gemini to extract better academic search queries.
- `core/vector_store.py`: ChromaDB and DRAGON+ embedding integration.
- `core/rag_pipeline.py`: retrieval and answer generation pipeline.

The system is split this way so the Flask UI can run on Render while the FastAPI backend can run on a GPU machine such as RunPod.

## UI Changes

The UI was redesigned to look more like a modern Gemini-style chat interface.

Implemented UI features:

- Dark theme using palette:
  - `#000000`
  - `#1f150c`
  - `#412d15`
  - `#e1dcc9`
- Aptos font.
- Abstract background design.
- User queries appear on the right.
- Assistant responses appear on the left.
- User message bubble made transparent.
- Composer/input area made more transparent.
- PDF attach control.
- Toggle for downloading extra papers from the internet.
- Max papers input.
- Send button turns into stop button during processing.
- Enter sends message.
- Shift+Enter creates a new line.
- Three moving dots show that the system is working.
- Clicking the dots reveals hidden processing steps.
- Copy button added to assistant responses.
- Clarifying-question replies (clarify route) show a "Needs clarification" badge and italic text, driven by the backend `needs_clarification` flag.
- Full sci-fi "command center" restyle of `styles.css` (same palette): glassmorphism
  panels (backdrop blur + thin borders + soft palette-toned glows), a tactical
  grid + drifting halo backdrop, monospace uppercase labels/kickers, a pulsing
  "system online" LED on the brand, and micro-interactions (hover lift, glowing
  active borders, glowing focus rings). Geometry sharpened (smaller radii) while
  keeping cards elegant.
- Fixed the day/night theme toggle: `theme.js` ran in `<head>` and set
  `document.body.dataset` before `<body>` existed, which threw and aborted the
  script before the click handler was bound. Guarded the body access so the
  toggle now works.

## Reliability, Security, and Cleanup Pass (2026-06-02)

A focused review pass fixed a set of correctness, performance, and security issues.

### Backend no longer blocks its own event loop

Problem:
`pipeline.answer()` ran DRAGON+ embedding and local generation directly on the
async event loop, freezing SSE progress and other requests during answering.

Fix:
`store.search` and `generator.generate` now run via `asyncio.to_thread`.

### DRAGON+ encoders reloaded on every job

Problem:
Each ingestion/research job constructed a new `ChromaLiteratureStore`, reloading
the heavy encoders and opening multiple Chroma clients on the same path.

Fix:
Both job paths reuse the singleton `pipeline.store`.

### Job dictionaries grew without bound

Fix:
Added `_prune_finished_jobs()` (keeps the last 50 finished jobs), called at both
job-creation endpoints.

### Ingest progress stream could hang

Fix:
The ingest SSE stream now stops on `cancelled` too; all endpoints share a
`_FINISHED_STATUSES` constant.

### Flask debug and secret key

Fix:
`debug` is now opt-in via `FLASK_DEBUG` (default off). The app refuses to start
in production with the default `FLASK_SECRET_KEY`.

### Shared-secret auth between Flask and FastAPI

Fix:
Added env-gated auth. When `BACKEND_API_KEY` is set, the FastAPI backend rejects
any request without a matching `X-API-Key` header (except `/health` and docs),
and the Flask frontend attaches the header to every backend call. A blank key
keeps local development open.

### Deduplication ID mismatch

Problem:
The scraper checked ChromaDB with its own `arxiv:`/`s2:` id, but Chroma stored a
different GROBID content-hash id, so the Chroma dedup check never matched.

Fix:
The GROBID extractor now records the scraper's id as `source_paper_id`, the
vector store saves it in Chroma metadata, and the scraper queries by it. The
existing `data/chroma` index was wiped so a fresh ingest rebuilds with consistent
ids.

### Single merged Gemini planning call

Problem:
Every answer made two sequential Gemini calls (routing, then query transform).

Fix:
`AgenticRagPipeline.plan()` returns both the routing decision and the retrieval
query in one call; `answer()` re-splits it into the original response shape.

### Smaller cleanups

- Removed the misleading hardcoded CORS port (`5000`); CORS now uses the
  configured frontend origin only.
- `top_k` is now a real `/research/start` parameter instead of a hardcoded `5`.

## Agentic Routing Made Functional (2026-06-02)

Previously the routing decision was computed and returned but never acted on.
The agent now changes behavior based on its decision.

`AgenticRagPipeline.plan()` returns one of three routes, and they are obeyed:

- `rag`: normal retrieval + answer (default and offline-safe fallback).
- `clarify`: the question is too vague, so the system returns a Gemini-generated
  clarifying question instead of answering on weak retrieval. Handled inside
  `pipeline.answer()`, so both `/query` and the chat path get it; the response
  carries `needs_clarification: true` and empty sources.
- `download_then_rag`: the agent judged the local library insufficient, so the
  research job fetches fresh papers before answering even if the user left the
  download toggle off. An explicit user toggle can still force downloads, and a
  `max_results` of 0 is bumped to a small default when the agent forces a fetch.

The plan is computed once per research job and passed into `pipeline.answer()`
so the single-Gemini-call optimization is preserved (no double planning).

The clarify short-circuit and its empty-question fallback were verified with a
local logic test (no GPU/GROBID needed). The `download_then_rag` path needs the
live stack to verify end to end.

## Feature Roadmap (in progress, 2026-06-02)

A staged plan to make the system more capable and defense-impressive. Ordered by
dependency; citations come first because inline citations and export build on it.

1. Citation engine + style dropdown — DONE (Phase 1 below).
2. Clickable inline citations — DONE (Phase 2 below).
3. Token-by-token streaming answers — DONE (Phase 3 below).
4. Conversation memory and per-user chat recall — DONE (Phase 4 below).
5. Two-stage retrieval with a cross-encoder re-ranker after DRAGON+ — DONE (Phase 5 below).
6. Agentic ReAct loop (retrieve -> reflect -> refine -> repeat) — DONE (Phase 6 below).
7. RAG evaluation harness (retrieval metrics + reranker A/B + answer judging) — DONE (Phase 7 below).
8. Section-aware retrieval (tag chunks by GROBID section, allow filtering) — DONE (Phase 8 below).
9. Citation-graph visualization of references between papers — DONE (Phase 9 below).
10. Literature-review / BibTeX export (built on the citation engine) — DONE (Phase 10 below).

### Phase 1: Multi-style citation engine (DONE)

New module `core/citations.py` formats citations for seven styles in two
families:

- Author-date: APA, MLA, Harvard, Chicago (markers like `(Smith et al., 2023)`).
- Numeric: IEEE, AMA, Vancouver (markers like `[1]` / `(1)`).

Each style produces both an in-text marker (used inside the answer) and a full
reference line (shown in the Sources panel).

Wiring:
- `pipeline.answer()` takes a `citation_style`, attaches the chosen-style marker
  and reference to every retrieved chunk, and feeds the markers into the
  generation prompt so the LLM cites in that style.
- `/query` and `/research/start` accept `citation_style`; the Flask frontend
  forwards it.
- The chat composer has a "Cite" dropdown; the Sources accordion shows the
  full reference in the selected style.

Honest scope note: publication-grade citations also need page numbers and
volume/issue data that GROBID does not expose per chunk, so MLA in-text is
author-only and reference lines are best-effort. Verified offline across all
seven styles (no GPU/GROBID needed).

### Phase 9: Citation-graph visualization (DONE)

The extractor now also captures each paper's bibliography, and a new page
visualizes how the library connects.

- `phase1_extractor._parse_references` pulls reference entries (title, authors,
  year) from GROBID's `<listBibl>` into a `references` list in the JSON.
- New `core/graph.py` builds a node/edge graph: every library paper is a node;
  a reference that matches another library paper becomes a direct "cites" edge;
  references shared by two or more papers become reference nodes (revealing
  common ground). `include_all=True` shows every reference (single-paper view).
- Backend `GET /graph` serves the graph JSON; Flask proxies it at `/api/graph`
  and serves a `/graph` page (linked from the chat top bar).
- `frontend/static/js/graph.js` is a self-contained force-directed SVG renderer
  (no external library / CDN): repulsion + edge springs + centering, with
  draggable nodes, a legend, and a "show all references" toggle.

### Phase 10: Literature-review and BibTeX export (DONE)

Any answer with sources can be exported. The user picks the format at download
time; all are generated server-side from data the browser already holds (no
extra model calls).

- New `core/exporters.py` builds four formats:
  - md   : Markdown (no dependency; opens in Word, converts anywhere)
  - html : a standalone styled page that prints cleanly to PDF from the browser
  - bib  : BibTeX entries (keyed by surname+year) for citation managers / LaTeX
  - docx : a Word document (uses the optional `python-docx`, added to
    requirements; the endpoint returns a clear 501 if it is missing)
- The document is the answer text (with its inline citations) plus a References
  section built from each source's pre-formatted `reference`, so the chosen
  citation style is preserved without re-formatting.
- Flask `POST /api/export` generates the file (it is pure, no models) and returns
  it as a download. Each assistant message in the UI gets a format dropdown +
  Export button (shown only when the answer has sources). The original question
  is threaded through for the document title.

Verified offline: reference parsing from TEI, the graph builder (papers, a
shared-reference node, a direct citation edge), and all export formats including
docx (python-docx installed in the venv). JS syntax-checked with `node --check`;
both services import with `/graph`, `/api/graph`, and `/api/export` registered.
The live graph/exports need the retrieval stack and a re-extracted library
(older JSON predates `references`).

### Phase 8: Section-aware retrieval (DONE)

GROBID exposes a paper's structure (Introduction, Methods, Results, ...), which
the extractor previously discarded by flattening all body paragraphs. That
structure is now preserved and used to focus retrieval.

- New `core/sections.py`: a small classifier that maps raw GROBID headings
  ("3. Experimental Results", "IV. Approach") onto canonical sections
  (abstract, introduction, related_work, method, experiment, results,
  discussion, conclusion) plus `normalize_section` for validating a requested
  section.
- `phase1_extractor` now also emits a `sections` list (heading + canonical label
  + paragraphs), including the abstract and any loose body paragraphs. The flat
  `paragraphs` list is kept for backward compatibility.
- `ChromaLiteratureStore` chunks per section (`section_chunks`) and stores
  `section` / `section_heading` in each chunk's metadata; `search()` accepts an
  optional `section` filter (Chroma `where`). Older JSON without sections falls
  back to a single "body" section.
- The agent auto-detects a target section: `plan()` returns a `section` field
  (e.g. "what were the results" -> results), and `answer()` filters retrieval to
  it, falling back to the whole library if the filter finds nothing (e.g. an
  index built before this change). Each source now reports its `section`.

Re-index note: existing processed JSON and the existing Chroma index predate
this, so they have no section metadata and behave as before. Re-running
extraction (GROBID) and re-indexing populates sections for new filtering.

Verified offline: the heading classifier, section-aware TEI parsing (abstract +
body sections with correct canonical labels, flat paragraphs preserved), and
section chunking with the legacy fallback. Live section-filtered retrieval needs
the embedding stack and a freshly section-indexed library.

### Phase 7: RAG evaluation harness (DONE)

New `core/evaluation.py` measures the system instead of asserting it works,
reusing the Phase 1.5 flashcards as a grounded QA set (each flashcard records
the paper it came from).

Retrieval metrics:
- Hit@k and MRR, computed by checking whether a query for a flashcard's question
  retrieves a chunk from that flashcard's source paper (`paper_id`).
- Reported for the bi-encoder alone AND the full two-stage (bi-encoder +
  cross-encoder) pipeline, with a `reranker_lift` delta. This is the A/B that
  shows whether the re-ranker actually helps.

Answer quality (optional `--judge`, needs Gemini):
- Generates an answer per flashcard and has Gemini grade faithfulness (supported
  by retrieved context) and correctness (agrees with the reference answer).

Usage (from project root, with the retrieval stack available):
- `python -m core.evaluation --k 5 --limit 50`
- `python -m core.evaluation --k 5 --limit 20 --judge`
The report is saved to `data/datasets/eval_report.json` and summarised in the
console. It is a CLI/offline analysis tool (produces numbers for slides), not a
web page.

Side fix uncovered while testing: reranking now applies whenever there are
candidates (previously only when the pool was larger than k). Reordering a pool
of size <= k still improves MRR and citation ordering, so this also benefits the
live `answer()` path.

Verified the metric math offline with a fake store (Hit@k, MRR, the disabled-vs-
enabled report shape, and a real reranker A/B delta). The full run needs the
flashcards dataset plus the embedding/rerank stack (and Gemini for `--judge`).

### Phase 6: Agentic ReAct loop (DONE)

Answering is now an iterative reason-act loop instead of a single retrieval, so
the agent can notice weak evidence and improve its own search.

Each iteration:
1. DRAGON+ fetches a candidate pool for the current query (recall).
2. The cross-encoder re-ranks the accumulated pool against the natural question
   (precision); chunks accumulate across iterations, deduplicated by id.
3. A reflection step (`AgenticRagPipeline.reflect()`, one Gemini JSON call)
   judges whether the evidence is sufficient and, if not, proposes a refined
   query and what is missing.

The loop stops when the evidence is judged sufficient, no better query is
produced, or `AGENT_MAX_ITERATIONS` (default 2) is reached. It degrades to a
single pass when `ENABLE_AGENT_LOOP` is off or Gemini is unavailable (the
reflection fallback reports "sufficient").

Visibility / wiring:
- `answer()` takes an `on_step` callback; the research job maps it to a live
  "reason" progress update, so the UI shows the loop (search -> reflect ->
  refine -> search) as it happens.
- The response includes an `agent_trace` (per-iteration query, sufficiency,
  reason, refined query) for the defense to inspect.
- `/health` reports the loop flag and iteration cap.

Verified the whole loop offline with injected fakes (Gemini/store/reranker/
generator): it refined Q1 -> Q2, accumulated the new closer chunk, produced the
correct final ranking and trace, and streamed the reasoning steps. The live
loop with real reflection needs the Gemini key and retrieval stack.

### Phase 5: Two-stage retrieval with a cross-encoder re-ranker (DONE)

Retrieval is now two-stage, a standard precision-improving IR pattern:

1. Stage 1 (recall): the DRAGON+ bi-encoder fetches a larger candidate pool
   (`RERANK_CANDIDATES`, default 20) using the optimized boolean query.
2. Stage 2 (precision): a cross-encoder re-reads each (question, chunk) pair
   jointly and re-orders the candidates; the pipeline keeps the requested top_k.

Why this helps (defense point): a bi-encoder embeds query and passage
separately (fast, good recall, rough precision); a cross-encoder lets them
attend to each other (precise, but too slow for the whole collection). Running
the cheap stage first and the precise stage only over candidates gets both.

Implementation:
- New `core/reranker.py` (`CrossEncoderReranker`) loads
  `cross-encoder/ms-marco-MiniLM-L-6-v2` lazily via `transformers`
  (`AutoModelForSequenceClassification`), scores pairs in batches, and sorts.
  No new dependency (reuses transformers/torch).
- `AgenticRagPipeline.answer()` runs stage 1 then stage 2 (both off the event
  loop via `asyncio.to_thread`). Stage 1 uses the boolean query; stage 2 uses
  the natural user question, which suits cross-encoders better.
- Graceful degradation: if reranking is disabled or the model cannot load, it
  falls back to the bi-encoder order, so answering never breaks.
- Config: `ENABLE_RERANKER`, `RERANKER_MODEL`, `RERANK_CANDIDATES`. `/health`
  reports the active reranker. Each source now also carries `rerank_score`
  alongside the bi-encoder `distance`.

Verified the reranking logic offline (reorder + top_k, disabled passthrough,
graceful failure fallback, empty input) by stubbing the model; the real
cross-encoder downloads and runs only with the live stack.

### Phase 3: Token-by-token streaming answers (DONE)

The answer now appears as it is generated (a "typing" effect) instead of all at
once when the job finishes.

Backend / pipeline:
- `LocalGemmaGenerator._generate_with_ollama` gained a streaming branch: when an
  `on_token` callback is supplied it calls Ollama with `stream=True`, reads the
  per-line JSON chunks, and reports the running total after each chunk.
  `generate()` and `pipeline.answer()` thread `on_token` through. (The
  transformers and no-LLM fallback paths simply don't stream; the answer then
  arrives at completion as before.)
- The research job passes a callback that writes the running text to
  `JobState.answer_partial`, which is included in the progress SSE payload.
- The `/research/progress` SSE now polls every 0.2s and emits only when the
  state changed, so tokens flow smoothly without flooding the connection.

Frontend (`chat.js`, `styles.css`):
- While streaming, a live preview bubble (with a blinking caret) shows
  `answer_partial` growing as plain text. On completion it is replaced by the
  final message with linked citations and the sources panel, which is then
  saved to the conversation. The preview is also cleaned up on
  failure/cancel/error.

Tooling note: Node.js was installed, so the JavaScript is now syntax-checked
with `node --check`. End-to-end streaming still needs the live Ollama stack to
observe (the transcript shows it only when a real model streams tokens).

### Phase 2: Clickable inline citations (DONE)

The in-text citation markers inside an answer are now clickable and jump to the
matching source. The clickable token is whatever the chosen style produced, not
a fixed `[n]`:

- Author-date styles link the real marker, e.g. `(Smith et al., 2023)`,
  `(Doe)` (MLA).
- Numeric styles link `[1]` (IEEE/AMA) or `(1)` (Vancouver).

How it works (`frontend/static/js/chat.js`, `styles.css`):
- The backend already returns each source's exact in-text marker and stable
  index. `linkifyCitations()` HTML-escapes the answer, then wraps any occurrence
  of a marker in `<a class="cite-link" data-source="INDEX">`.
- Each source `<details>` is tagged with `data-source-index`. A delegated click
  handler opens the matching source, scrolls to it, and briefly flashes it
  (`.source-flash`).
- Everything is escaped, so LLM output cannot inject HTML.

This also works for reloaded conversations because the assistant message sources
are persisted (Phase 4).

Heuristic matching (so paraphrased citations still link):
- Beyond exact markers, a single left-to-right scanner also recognises:
  - narrative author-date ("Smith et al. (2023)", "Doe and Roe (2021)"),
  - punctuation drift ("(Smith and Jones 2023)" without the comma),
  - grouped numerics ("[1, 2]", "[1-2]" — each valid number is linked).
- Author-date spans are resolved to a source by lead surname plus year (surname
  only for year-less styles such as MLA). A parenthetical that is not a citation
  (e.g. "(released in 2019)") or an out-of-range number (e.g. "[9]") is left as
  plain text. The generation prompt was also hardened to reuse the exact marker.
- The scanner picks the earliest match (ties broken by priority) so text already
  inside a link is never re-wrapped. The matching algorithm was validated with a
  faithful Python port across APA (narrative/parenthetical/exact), IEEE
  (single/grouped/range/year/invalid), and MLA cases. Browser JS itself was not
  run here (no Node available).

### Phase 4: Conversation memory and recall (DONE)

The chat was previously stateless. Conversations are now persisted per user, can
be reopened from a sidebar, and recent turns are fed back to the LLM so
follow-up questions work.

Storage (`frontend/models.py`, same SQLite DB that owns auth):
- New `conversations` and `messages` tables with `ON DELETE CASCADE` (enabled via
  `PRAGMA foreign_keys = ON` per connection). Assistant messages store their
  sources JSON so a reloaded chat keeps its citations.
- Helpers: `create_conversation`, `list_conversations`, `get_conversation`,
  `add_message`, `recent_history`, `rename_conversation`, `delete_conversation`.
  Every helper checks that the conversation belongs to the requesting user.

Flask routes (`frontend/app.py`):
- `GET/POST /api/conversations`, `GET/DELETE /api/conversations/<id>`,
  `POST /api/conversations/<id>/messages`.
- `/api/research` now fetches the prior turns for the conversation, saves the new
  user message, and forwards the history to the backend.

Backend + pipeline:
- `/query` and `/research/start` accept `history`; it is threaded into
  `pipeline.plan()` and `pipeline.answer()`.
- `format_history()` renders recent turns into a compact prompt block. The
  generation prompt uses it to resolve follow-up references ("it", "that
  paper"); the routing prompt uses it so a clear follow-up is not misrouted to
  "clarify".

Frontend (`chat.html`, `chat.js`, `styles.css`):
- A conversations sidebar with a "New chat" button, per-chat delete, and active
  highlighting. Clicking a chat reloads its messages (including sources).
- On send, the browser ensures a conversation exists and includes its id; on
  completion it saves the assistant message.

Data flow note: the Flask layer saves the user message (so history excludes the
current turn), and the browser saves the assistant message on SSE completion
(the streaming proxy does not parse the result server-side). Verified the DB
layer offline (ownership, history ordering, sources round-trip, cascade delete)
and confirmed both services import with the new routes registered. End-to-end
multi-turn context needs the live LLM stack to observe.

## Bugs Fixed

### Backend job timeout

Problem:
The frontend timed out waiting for `/research/start`.

Fix:
Changed FastAPI job startup from `BackgroundTasks` to `asyncio.create_task(...)`, so the backend returns a `job_id` immediately.

### Stop button not working

Problem:
After sending a message, the textarea was empty but still marked `required`. Clicking stop triggered browser validation instead of stopping.

Fix:
- Removed `required` from textarea.
- Added `novalidate` to the form.
- Stop button becomes `type="button"` while processing.
- Frontend aborts the startup request if stopped quickly.
- Backend stores async job tasks and cancels them with `task.cancel()`.

### Import error running frontend

Problem:
Running `python frontend/app.py` caused:

```text
ModuleNotFoundError: No module named 'frontend'
```

Fix:
Added project root to `sys.path` when `frontend/app.py` is run directly.

### Wrong papers downloading

Problem:
The scraper downloaded broad/recent LLM papers instead of exact relevant papers.

Fix:
- Added query normalization.
- Added Gemini query optimization before search.
- arXiv search now uses title/abstract/all fields.
- arXiv sorted by relevance.
- Local candidate ranking prioritizes exact phrase/title matches.

### Old PDFs contaminating new runs

Problem:
The backend extracted all PDFs in `data/raw_pdfs`, including unrelated old downloads.

Fix:
The backend now extracts/embeds only PDFs from the current research job.

## Commands To Run

### Activate environment

```powershell
cd <project-root>
.\.venv\Scripts\Activate.ps1
```

### Run GROBID

```powershell
docker run --rm -p 8070:8070 lfoppiano/grobid:0.8.0
```

### Run backend

```powershell
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

### Run frontend

```powershell
python frontend/app.py
```

Frontend URL:

```text
http://127.0.0.1:8001
```

Backend health check:

```text
http://127.0.0.1:8000/health
```

## Account System Notes

A real SQLite-backed account system was added.

Database path:

```text
data/app_users.sqlite3
```

Features:

- Register users.
- Login users.
- Logout.
- Change password.
- Admin user management page.
- Admin can delete users.
- Cannot delete current active account.
- Cannot delete the last admin.
- Passwords are hashed using Werkzeug password hashing.

Routes:

```text
/login
/register
/logout
/change-password
/users
```

Initial admin is seeded from `.env` only when the database is empty.

Default development admin:

```text
admin / admin123
```

After the database exists, `.env` credentials no longer control login directly.

## Important Files

```text
backend/main.py
frontend/app.py
frontend/models.py
frontend/templates/login.html
frontend/templates/register.html
frontend/templates/users.html
frontend/templates/change_password.html
frontend/templates/chat.html
frontend/static/css/styles.css
frontend/static/js/chat.js
core/phase0_scraper.py
core/phase1_extractor.py
core/query_transformer.py
core/vector_store.py
core/rag_pipeline.py
```

## Important Data To Transfer

```text
data/app_users.sqlite3
data/raw_pdfs/
data/processed_texts/
data/chroma/
data/datasets/
.env
requirements.txt
README.md
```

Do not rely on copying `.venv`. Recreate it on the new system with Python 3.11:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Current TODOs

- Confirm full GROBID extraction works while Docker is running.
- Confirm DRAGON+ model downloads and embeddings work in Python 3.11 environment.
- Add better error messages when GROBID is offline.
- Add admin role editing if needed.
- Add password reset flow if needed.
- Add persistent chat history per user if needed.
- Add production database option such as PostgreSQL for Render deployment.
- Add stronger API authentication between Flask and FastAPI for deployment.
- Add tests for account creation/login/delete.
- Add tests for scraper relevance ranking.
- Add deployment configs for Render and RunPod.
