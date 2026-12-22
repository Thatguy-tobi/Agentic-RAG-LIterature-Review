# Agentic RAG assistant for Computer Science papers

A research assistant for Computer Science literature: you ask a question, it finds
and reads the relevant papers, and it answers with clickable citations in the style
you choose. It finds papers on arXiv and Semantic Scholar, extracts their text with
GROBID, searches them with DRAGON+ and a re-ranker inside an agent loop driven by
Gemini, and writes the answer with a local Gemma model.

## Where things are

| Folder | In plain words |
|---|---|
| `src/` | The app's code (website, API, agent, connections, rules, monitoring) |
| `src/website/` | The web pages people use (Flask) |
| `src/api/` | The back-end service the website calls (FastAPI) |
| `src/agent/` | The AI agent: plans, searches, checks its evidence, writes the answer |
| `src/connections/` | Code that talks to an outside service or model |
| `src/logic/` | Our own rules: citations, sections, graph, export, text cleaning |
| `src/monitoring/` | The activity log behind the admin Control Center |
| `src/settings.py` | Every setting and every folder/file path, in one place |
| `build_knowledge/` | Scripts to fill the paper library by hand, run in order (`step1_`, `step2_`, `step3_`) |
| `fine_tuning/` | Scripts to teach the local answer model to cite, run in order |
| `experiments/` | One script per question we test, named after the question |
| `results/` | Reports written by the experiments |
| `local_data/` | Files made on your machine (papers, index, databases, logs) — git-ignored |
| `tests/` | Automatic checks |
| `docs/` | Docs for people: decisions, diagrams, file structure, project history |

A table of every file is in [docs/file-structure.md](docs/file-structure.md).

## Set up and run

You need Python 3.11 (or 3.12), Docker (for GROBID), and Ollama (for the local answer
model). A Gemini API key is needed for routing, query rewriting, and reflection.

1. Copy `.env.example` to `.env` and fill in `GEMINI_API_KEY`.
2. Create the environment:

   ```powershell
   py -3.11 -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```

3. Start GROBID and Ollama:

   ```powershell
   docker run --rm -p 8070:8070 lfoppiano/grobid:0.8.0
   ollama serve
   ```

4. Start the app, either with `.\start_app.ps1` (opens both services in new windows),
   or by hand in two terminals:

   ```powershell
   python -m uvicorn src.api.server:app --host 127.0.0.1 --port 8000
   python src/website/app.py
   ```

5. Open `http://127.0.0.1:8001` (or the `FRONTEND_PORT` in your `.env`). Log in with
   `APP_USERNAME` / `APP_PASSWORD` from `.env`: that is `admin` / `change-me` if you copied
   `.env.example` unchanged, or `admin` / `admin123` if `APP_PASSWORD` is not set. These only
   create the first admin account when the user database is empty; change the password
   before any deployment. API health check: `http://127.0.0.1:8000/health`.
   `start_app.ps1` reads the ports from `.env`, so it always starts the API on the port the
   website expects (`BACKEND_BASE_URL`).

Run the tests (no models, GPU, or network needed):

```powershell
python -m unittest discover -s tests -v
```

### Fill the library by hand (optional)

The app downloads and indexes papers itself during a research job. To do it by hand:

```powershell
python build_knowledge/step1_find_and_download_papers.py "dense retrieval" --max-results 10
python build_knowledge/step2_extract_text.py          # needs GROBID running
python build_knowledge/step3_make_question_cards.py   # needs Gemini; used by the experiments
```

### Settings you are likely to change (`.env`)

- `ENABLE_RERANKER`, `RERANKER_MODEL`, `RERANK_CANDIDATES`: the second search stage.
- `ENABLE_AGENT_LOOP`, `AGENT_MAX_ITERATIONS`: the search → reflect → refine loop.
- `BACKEND_API_KEY`: when set, the API requires a matching `X-API-Key` and the website sends it.
- `LOCAL_LLM_PROVIDER`, `OLLAMA_MODEL`: which local model writes the answers.
- `RAW_PDF_DIR`, `PROCESSED_TEXT_DIR`, `CHROMA_DIR`, `DATASET_DIR`, `APP_STATE_DIR`: where
  local data lives (defaults are under `local_data/`, see `src/settings.py`).

## Architecture

```text
 Browser
    │  pages, questions, uploads
    ▼
 src/website  (Flask, port 8001) ── users + chats ──► local_data/app_state/app_users.sqlite3
    │  HTTP + X-API-Key; progress streamed back (SSE)
    ▼
 src/api  (FastAPI, port 8000) ── research job ──► src/agent/pipeline.py
                                                        │
        ┌───────────────────────┬───────────────────────┼──────────────────────┐
        ▼                       ▼                       ▼                      ▼
  connections/gemini     connections/paper_search  connections/search_index  local model
  (plan, reflect)        + connections/grobid      + connections/reranker    (Ollama / llama.cpp)
                         (find + read papers)      (ChromaDB, DRAGON+)       (write the answer)
```

**Entry points:** `src/api/server.py` (the `app` object run by uvicorn) and
`src/website/app.py` (`create_app()`).

**How a question flows through the code:**

1. The chat page sends the question to `src/website/app.py` (`/api/research`), which saves
   it in the conversation and forwards it to `src/api/server.py` (`/research/start`).
2. The API starts a background job. `AgenticRagPipeline.plan()` in `src/agent/pipeline.py`
   asks Gemini, in one call, whether to answer from the library, fetch new papers first,
   or ask you a clarifying question, and rewrites the question into a search query.
3. If papers are needed, `src/connections/paper_search.py` downloads them,
   `src/connections/grobid.py` extracts their text, and `src/connections/search_index.py`
   adds them to ChromaDB.
4. `AgenticRagPipeline.answer()` runs the loop: search with DRAGON+, re-rank with the
   cross-encoder, then ask Gemini whether the evidence is enough; if not, refine the
   query and search again (two rounds by default).
5. Citation markers from `src/logic/citations.py` are attached to each source, and the
   local model writes the answer. Words stream back to the browser as they are written.

## Results

No experiment results are committed yet. Run the experiments to produce them:

```powershell
python experiments/does_reranking_find_better_sources.py --k 5 --limit 50
python experiments/is_fine_tuned_model_better_than_base.py --gtuned gemma4-e4b-gtuned --baseline gemma4:e4b
```

Reports are written to `results/`.

## Linking a GGUF model through Ollama

Register the model with Ollama instead of putting its path in the code. Put a
Modelfile next to the GGUF file (see `fine_tuning/step3_ollama.Modelfile` for the
fine-tuned model):

```text
FROM ./your-gemma-model.gguf
```

```powershell
ollama create gemma-4-e4b -f Modelfile
```

Then set `LOCAL_LLM_PROVIDER=ollama`, `OLLAMA_BASE_URL=http://127.0.0.1:11434` and
`OLLAMA_MODEL=gemma-4-e4b` in `.env`. On RunPod, do the same inside the pod and point
`OLLAMA_BASE_URL` at it.

## More

- Why the folders are named this way: [docs/decisions/0001-folders-named-for-a-newcomer.md](docs/decisions/0001-folders-named-for-a-newcomer.md)
- How the project was built, phase by phase: [docs/project_history.md](docs/project_history.md)
- Design diagrams: [docs/diagrams/](docs/diagrams/)
