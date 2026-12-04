# 0001. Folders named for a newcomer

- Status: accepted
- Date: 2026-12-05

## Context

A new developer opening the repository could not tell from the names where things
lived:

- `core/` mixed four kinds of code: calls to outside services (Gemini, GROBID, arXiv,
  ChromaDB), the project's own rules (citations, sections, export), the agent itself,
  and command-line scripts. Names such as `phase0_scraper.py` and
  `phase1_5_dataset_builder.py` hinted at an order, but they were library modules, not
  step scripts.
- `scripts/` mixed the fine-tuning pipeline with an experiment (`compare_gtuning.py`).
- `data/` held inputs (PDFs), generated files (extracted text, search index, training
  data), results (`eval_report.json`) and run-time databases together.
- Paths were written in several places: `frontend/models.py`, `core/telemetry.py`,
  `backend/admin.py`, `core/evaluation.py`, `scripts/build_gtuning_dataset.py`.
- `frontend/` and `backend/` were named by tier, not by what they do for a user.

## Decision

Name folders by their job in plain English, keep the app's code in `src/` with
outside services apart from our own rules, number scripts that run in order, name
experiments after their question, give each kind of data its own folder, and define
every path in `src/settings.py`. All moves used `git mv`, so each file keeps its history.

| Old | New |
|---|---|
| `core/config.py` | `src/settings.py` |
| `frontend/app.py` | `src/website/app.py` |
| `frontend/models.py` | `src/website/accounts_and_chats.py` |
| `frontend/templates/`, `frontend/static/` | `src/website/templates/`, `src/website/static/` |
| `backend/main.py` | `src/api/server.py` |
| `backend/admin.py` | `src/api/control_center.py` |
| `core/rag_pipeline.py` | `src/agent/pipeline.py` |
| `core/prompts.py` | `src/agent/prompts.py` |
| `core/query_transformer.py` | `src/agent/query_rewriter.py` |
| `core/evaluation.py` (library part) | `src/agent/evaluation.py` |
| `core/gemini_client.py` | `src/connections/gemini.py` |
| `core/phase0_scraper.py` (library part) | `src/connections/paper_search.py` |
| `core/phase1_extractor.py` (library part) | `src/connections/grobid.py` |
| `core/vector_store.py` | `src/connections/search_index.py` |
| `core/reranker.py` | `src/connections/reranker.py` |
| `core/citations.py` | `src/logic/citations.py` |
| `core/sections.py` | `src/logic/sections.py` |
| `core/graph.py` | `src/logic/citation_graph.py` |
| `core/exporters.py` | `src/logic/export_formats.py` |
| `core/text_cleaning.py` | `src/logic/text_cleaning.py` |
| `core/utils.py` | `src/logic/file_helpers.py` |
| `core/telemetry.py` | `src/monitoring/activity_log.py` |
| command-line part of `core/phase0_scraper.py` | `build_knowledge/step1_find_and_download_papers.py` |
| command-line part of `core/phase1_extractor.py` | `build_knowledge/step2_extract_text.py` |
| `core/phase1_5_dataset_builder.py` | `build_knowledge/step3_make_question_cards.py` |
| `scripts/build_gtuning_dataset.py` | `fine_tuning/step1_build_training_data.py` |
| `scripts/merge_lora.py` | `fine_tuning/step2_merge_adapter.py` |
| `scripts/merge_unsloth.py` | `fine_tuning/step2_merge_adapter_unsloth.py` |
| `scripts/Modelfile` | `fine_tuning/step3_ollama.Modelfile` |
| command-line part of `core/evaluation.py` | `experiments/does_reranking_find_better_sources.py` |
| `scripts/compare_gtuning.py` | `experiments/is_fine_tuned_model_better_than_base.py` |
| `PROJECT_HISTORY.md` | `docs/project_history.md` |
| `run_all.ps1` | `start_app.ps1` |
| `data/raw_pdfs/` | `local_data/papers/` |
| `data/processed_texts/` | `local_data/extracted_text/` |
| `data/chroma/` | `local_data/search_index/` |
| `data/datasets/` | `local_data/training_data/` |
| `data/*.sqlite3`, `logs/` | `local_data/app_state/` |
| `data/datasets/eval_report.json`, `gtuning_comparison.json` | `results/` (tracked in git) |

Other changes that come with the move:

- Imports changed (`core.citations` → `src.logic.citations`, etc.); `src/monitoring/activity_log.py`
  is imported as `telemetry` so the code that calls it did not change.
- Start commands: `uvicorn src.api.server:app` and `python src/website/app.py`
  (updated in `start_app.ps1`, `Dockerfile`, `.claude/launch.json`).
- New named paths in `src/settings.py`: `users_db_path` (still overridable with
  `USER_DB_PATH`), `activity_db_path`, `papers_manifest_path`, `uploads_path`,
  `flashcards_path`, `fine_tuning_data_path`, `backup_zip_path`, `eval_report_path`,
  `fine_tuning_comparison_path`, `logs_path`.
- The local `.env` path lines and the existing local files were moved to `local_data/`.
  Nothing confidential was tracked, so nothing had to be untracked; `local_data/` is
  git-ignored, and the old `data/` and `logs/` names stay ignored too.

## Alternatives considered

- **Keep `core/`, `backend/`, `frontend/` and only add a README.** Cheapest, but the
  names would still not say what the code does, and paths would stay scattered.
- **Name folders after tools** (`flask_app/`, `fastapi_app/`, `chroma/`). Clear to an
  expert, not to a newcomer, and wrong as soon as a tool is replaced.
- **Leave `data/` as it was.** No risk to the local data, but inputs, generated files,
  results and run-time databases would stay mixed in one folder.
- **Keep the command-line code inside the library modules and only add numbered
  wrappers.** Two ways to run the same thing; moving the code once is simpler.

## Consequences

- A newcomer can find code by its job; `docs/file-structure.md` has the full table and
  a rule of thumb for where a new file goes.
- Anyone with an old checkout must move their `data/` folder to `local_data/` (see the
  table above) and update the path lines in their `.env` (see `.env.example`).
- The library modules no longer run as scripts (`python core/phase1_extractor.py` is
  now `python build_knowledge/step2_extract_text.py`). `src/agent/query_rewriter.py`
  still runs as `python -m src.agent.query_rewriter`, as before.
- The evaluation report now goes to `results/` instead of `data/datasets/`.

### Proof that behaviour did not change

All checks ran in a Python 3.11 environment with the light dependencies (no torch,
transformers or chromadb; those are imported only when a model is used).

| Check | Before | After |
|---|---|---|
| Unit tests (`python -m unittest discover -s tests -v`) | 32 run, all pass | the same 32 pass with the same names, plus 1 new test that checks the activity-log tests use a temp database (see below); run 3 times in a row, all pass |
| Every module imports | 27 of 27 | 30 of 30 (4 more package `__init__` files; the question-card builder is now a script, checked in the next row) |
| Every script starts (`--help`) | 9 of 9 | 9 of 9 |
| Training-data builder on a fixed sample (5 papers, 42 Q&A rows) | 30 grounded, 3 refusal, 26 train / 7 val | `train.jsonl` and `val.jsonl` byte-identical; same report |
| Behaviour snapshot: citations in 7 styles, Markdown/HTML/BibTeX/Word export, prompts, section labels, text cleaning, chunking, history block | — | identical |
| Website route table, rendered `/`, `/login`, `/register`, static files | 26 routes, 7 static files | identical |
| API route table (OpenAPI) | 35 paths | identical |
| Citation graph on sample papers | — | identical when run with the same `PYTHONHASHSEED` (see note) |
| Local data files | 11 files | same 11 files, same contents (MD5), in their new folders |
| App finds its data after the move | — | user database (1 account), activity log, ChromaDB collection `cs_literature`, training data all found at the new paths |

Note on the citation graph: it builds shared-reference edges from a Python `set`, so
the order of those edges already changed from run to run in the old code (checked:
the old code with seed 0 and seed 1 gave different orders). With the same seed, the
old and new code give identical graphs. The order was left as it was, because changing
it would change behaviour.

Problem found and fixed during the check: `tests/test_telemetry.py` kept its database
separate by pointing `CHROMA_DIR` at a temp folder, because the activity database used to
sit next to ChromaDB (`chroma_path.parent / "ops.sqlite3"`). After the move it lives in
`app_state_dir`, so the test wrote into the real `local_data/app_state/ops.sqlite3`. The
first test run passed, but repeated runs failed (`test_latency_stats` counted rows from
earlier runs). The stray test rows were removed (the real log is back to its single
original event, and the test prompt the test had made "active" is gone). The test now
also points `APP_STATE_DIR` at the temp folder. A new test, `test_uses_temp_database`,
fails if it ever writes to a real database again, and three runs in a row left the real
database file byte-identical.

The same cause has one effect on deployments: setting `CHROMA_DIR` alone used to move
the activity database with it. Now set `APP_STATE_DIR` as well (see `.env.example`); the
Docker run command mounts all of `local_data/`, so it needs no change.

Settings: every setting value is unchanged. The only new setting is `user_db_path`
(empty by default), which replaces a direct read of the `USER_DB_PATH` environment variable.
