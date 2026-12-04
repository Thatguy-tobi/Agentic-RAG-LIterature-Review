# File structure

This is the project's layout. It is written for someone new to the project: the folder
and file names should tell you what lives where without reading the code. Why it looks
like this, and the proof that the move changed no behaviour:
[decisions/0001-folders-named-for-a-newcomer.md](decisions/0001-folders-named-for-a-newcomer.md).

## Top level

| Folder | In plain words | What goes in it | Was |
|---|---|---|---|
| `src/` | The app's code | Everything the website and the API run | `frontend/`, `backend/`, `core/` |
| `build_knowledge/` | Fill the paper library by hand, in order | Numbered scripts: find papers → pull out their text → make question cards | the `__main__` blocks of `core/phase0_scraper.py`, `core/phase1_extractor.py`, and `core/phase1_5_dataset_builder.py` |
| `fine_tuning/` | Teach the local answer model to cite its sources | Numbered scripts: build training data → merge the trained adapter → register with Ollama | `scripts/build_gtuning_dataset.py`, `scripts/merge_lora.py`, `scripts/merge_unsloth.py`, `scripts/Modelfile` |
| `experiments/` | Questions we test, one script per question | Scripts named after the question they answer | `core/evaluation.py` (its command-line part), `scripts/compare_gtuning.py` |
| `results/` | Answers to the experiments | Small JSON reports the experiments write | written into `data/datasets/` |
| `local_data/` | Files made on your machine while things run — **git-ignored** | Downloaded PDFs, extracted text, search index, training data, user and activity databases, logs | `data/`, `logs/` |
| `tests/` | Automatic checks | Unit tests | `tests/` (unchanged) |
| `docs/` | Docs for people only | Decisions, diagrams, plans, project history | `docs/`, `PROJECT_HISTORY.md`, `memory.md` |

Files that stay at the top: `README.md`, `CLAUDE.md` (new), `requirements.txt`,
`requirements-frontend.txt`, `.env.example`, `.gitignore`, `.dockerignore`, `Dockerfile`,
and `start_app.ps1` (renamed from `run_all.ps1`).

## Inside `src/` (the main code folder)

| File | What it does | Was |
|---|---|---|
| `src/settings.py` | The one place for every setting **and every folder/file path** | `core/config.py` |
| **`src/website/`** | **The web pages people use (Flask)** | `frontend/` |
| `src/website/app.py` | Pages and routes: login, chat, graph, Control Center proxy, export | `frontend/app.py` |
| `src/website/accounts_and_chats.py` | Saves users and conversations in SQLite | `frontend/models.py` |
| `src/website/templates/`, `static/` | HTML, CSS and JavaScript for the pages | `frontend/templates/`, `frontend/static/` |
| **`src/api/`** | **The back-end service the website calls (FastAPI)** | `backend/` |
| `src/api/server.py` | Starts research and ingest jobs, streams progress, answers questions | `backend/main.py` |
| `src/api/control_center.py` | Admin endpoints behind the Control Center dashboard | `backend/admin.py` |
| **`src/agent/`** | **The AI agent: decides, searches, checks, answers** | `core/` |
| `src/agent/pipeline.py` | Plan → search → re-rank → reflect → write the cited answer; also holds the local answer model wrapper | `core/rag_pipeline.py` |
| `src/agent/prompts.py` | The text instructions sent to the models | `core/prompts.py` |
| `src/agent/query_rewriter.py` | Turns a question into better search terms | `core/query_transformer.py` |
| `src/agent/evaluation.py` | Measures how well search and answers work (used by the Control Center and an experiment) | `core/evaluation.py` |
| **`src/connections/`** | **Code that talks to an outside service or model** | `core/` |
| `src/connections/gemini.py` | Calls Google Gemini and reads its JSON replies | `core/gemini_client.py` |
| `src/connections/paper_search.py` | Searches and downloads papers from arXiv and Semantic Scholar | `core/phase0_scraper.py` |
| `src/connections/grobid.py` | Sends PDFs to GROBID and saves the structured text | `core/phase1_extractor.py` |
| `src/connections/search_index.py` | DRAGON+ embeddings stored in ChromaDB; searches them | `core/vector_store.py` |
| `src/connections/reranker.py` | Cross-encoder model that re-orders search results | `core/reranker.py` |
| **`src/logic/`** | **Our own rules — no outside calls** | `core/` |
| `src/logic/citations.py` | Formats citations in 7 styles | `core/citations.py` |
| `src/logic/sections.py` | Maps paper headings to standard sections | `core/sections.py` |
| `src/logic/citation_graph.py` | Builds the who-cites-whom graph | `core/graph.py` |
| `src/logic/export_formats.py` | Turns an answer into Markdown, HTML, BibTeX or Word | `core/exporters.py` |
| `src/logic/text_cleaning.py` | Cleans PDF text (ligatures, broken hyphens, spaces) | `core/text_cleaning.py` |
| `src/logic/file_helpers.py` | Small helpers: hashing, JSON read/write, slugs | `core/utils.py` |
| **`src/monitoring/`** | **Keeps a record of what the app does** | `core/` |
| `src/monitoring/activity_log.py` | Event log, runtime settings, prompt versions, feedback (SQLite) | `core/telemetry.py` |

### Scripts outside `src/`

| File | What it does | Was |
|---|---|---|
| `build_knowledge/step1_find_and_download_papers.py` | Search and download papers | CLI part of `core/phase0_scraper.py` |
| `build_knowledge/step2_extract_text.py` | Run GROBID over downloaded PDFs | CLI part of `core/phase1_extractor.py` |
| `build_knowledge/step3_make_question_cards.py` | Make question/answer cards from the text | `core/phase1_5_dataset_builder.py` |
| `fine_tuning/step1_build_training_data.py` | Build grounded training examples | `scripts/build_gtuning_dataset.py` |
| `fine_tuning/step2_merge_adapter.py` | Merge a LoRA adapter into the base model | `scripts/merge_lora.py` |
| `fine_tuning/step2_merge_adapter_unsloth.py` | Same, for Unsloth-trained adapters (use one or the other) | `scripts/merge_unsloth.py` |
| `fine_tuning/step3_ollama.Modelfile` | Registers the merged model with Ollama | `scripts/Modelfile` |
| `experiments/does_reranking_find_better_sources.py` | Hit@k and MRR with and without the re-ranker | CLI part of `core/evaluation.py` |
| `experiments/is_fine_tuned_model_better_than_base.py` | Fine-tuned vs. base answer quality | `scripts/compare_gtuning.py` |

### Inside `local_data/` (git-ignored)

| Folder | Holds | Was |
|---|---|---|
| `local_data/papers/` | Downloaded and uploaded PDFs (inputs) | `data/raw_pdfs/` |
| `local_data/extracted_text/` | GROBID JSON per paper (generated) | `data/processed_texts/` |
| `local_data/search_index/` | ChromaDB files (generated) | `data/chroma/` |
| `local_data/training_data/` | Question cards and fine-tuning data (generated) | `data/datasets/` |
| `local_data/app_state/` | `app_users.sqlite3`, `ops.sqlite3`, logs (made while running) | `data/*.sqlite3`, `logs/` |

## Rule of thumb for a new file

- Talks to an outside service or model (an API, GROBID, a database, a model)? → `src/connections/`
- Our own rules, pure Python, no network? → `src/logic/`
- Part of how the agent decides, searches or answers? → `src/agent/`
- A web page or a route people use? → `src/website/`
- An API endpoint? → `src/api/`
- Run by hand, in order, to prepare data? → `build_knowledge/stepN_...` or `fine_tuning/stepN_...`
- Answers a question with numbers? → `experiments/<the_question>.py`, writing to `results/`
- A new folder or file path? → add it to `src/settings.py` only.
- Written for people to read? → `docs/`

## Notes

- Start commands: `python -m uvicorn src.api.server:app` and `python src/website/app.py`
  (or `.\start_app.ps1` for both).
- `local_data/` is git-ignored. Its folders can be moved with the path lines in `.env`
  (see `.env.example`); the defaults are in `src/settings.py`.
- `results/` is tracked in git, so every reported number has a file behind it.
