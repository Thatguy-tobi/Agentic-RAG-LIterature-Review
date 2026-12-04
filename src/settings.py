"""The one place for every setting and every folder/file path.

The project is split into a Flask website, a FastAPI service, and scripts.
Keeping configuration in one module prevents the common defense-demo failure
where one service silently reads different folders or model names from another.
Other code must ask this module for a path instead of writing one itself.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


def default_project_root() -> Path:
    """Return the repository root regardless of the process working directory."""

    return Path(__file__).resolve().parents[1]


PROJECT_ROOT = default_project_root()
ENV_FILE = PROJECT_ROOT / ".env"

load_dotenv(ENV_FILE)


class Settings(BaseSettings):
    """Environment-backed settings.

    Secrets such as API keys are never hardcoded. Defaults are development-safe
    placeholders so the project can be imported and inspected without external
    credentials, while runtime methods return clear errors when a service needs
    a missing key.
    """

    model_config = SettingsConfigDict(env_file=ENV_FILE, env_file_encoding="utf-8", extra="ignore")

    app_env: str = "development"
    project_root: Path = Field(default_factory=lambda: PROJECT_ROOT)

    flask_secret_key: str = "change-me-before-deployment"
    app_username: str = "admin"
    app_password: str = "admin123"

    backend_base_url: str = "http://127.0.0.1:8000"
    frontend_base_url: str = "http://127.0.0.1:8001"
    # Shared secret between the Flask GUI and the FastAPI backend. When set, the
    # backend rejects any request without a matching X-API-Key header. Left blank
    # for local development so the stack runs with zero extra configuration.
    backend_api_key: str = ""

    gemini_api_key: str = ""
    gemini_model: str = "gemini-1.5-flash"
    # Optional Semantic Scholar API key. Without it the anonymous pool is heavily
    # rate-limited (HTTP 429) and the scraper falls back to arXiv only.
    s2_api_key: str = ""
    grobid_url: str = "http://127.0.0.1:8070"

    local_llm_provider: Literal["transformers", "ollama", "llamacpp"] = "transformers"
    local_llm_model: str = "gemma-4-E4b"
    deploy_llm_model: str = "gemma-4-26b"
    load_llm_on_startup: bool = False
    ollama_base_url: str = "http://127.0.0.1:11434"
    ollama_model: str = "gemma-4-e4b"
    ollama_timeout_seconds: int = 240

    # llama.cpp server (llama-server) used when the local LLM needs a runtime
    # LoRA adapter, which Ollama's Gemma 3n engine does not support. Point this at
    # `llama-server -m base.gguf --lora adapter.gguf`.
    llamacpp_base_url: str = "http://127.0.0.1:8080"

    dragon_context_model: str = "facebook/dragon-plus-context-encoder"
    dragon_query_model: str = "facebook/dragon-plus-query-encoder"
    embedding_device: Literal["auto", "cpu", "cuda"] = "auto"

    # Two-stage retrieval: the bi-encoder fetches `rerank_candidates` chunks, then
    # this cross-encoder re-orders them and the pipeline keeps the requested top_k.
    enable_reranker: bool = True
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    rerank_candidates: int = 20

    # Agentic ReAct loop: retrieve -> reflect on sufficiency -> refine query ->
    # retrieve again, up to `agent_max_iterations` times. Set the flag off to use
    # a single retrieval pass.
    enable_agent_loop: bool = True
    agent_max_iterations: int = 2

    # ---- Every folder and file path the project uses is defined here. ----
    # Relative paths are resolved against the project root. Each folder can be
    # overridden from .env (e.g. RAW_PDF_DIR=/workspace/data/papers).
    #
    # local_data/ is git-ignored: everything in it is made on your machine.
    #   papers/          downloaded and uploaded PDFs (inputs)
    #   extracted_text/  GROBID JSON, one file per paper (generated)
    #   search_index/    ChromaDB files (generated)
    #   training_data/   question cards and fine-tuning data (generated)
    #   app_state/       user and activity databases, logs (made while running)
    # results/ is tracked in git: reports written by experiments/.
    raw_pdf_dir: Path = Path("local_data/papers")
    processed_text_dir: Path = Path("local_data/extracted_text")
    chroma_dir: Path = Path("local_data/search_index")
    dataset_dir: Path = Path("local_data/training_data")
    app_state_dir: Path = Path("local_data/app_state")
    results_dir: Path = Path("results")
    # Optional override for the user database file (USER_DB_PATH in .env).
    user_db_path: Path | None = None
    chroma_collection: str = "cs_literature"

    def resolve_path(self, value: Path) -> Path:
        """Resolve a configured path relative to the project root."""

        root = self.project_root.resolve()
        if value.is_absolute():
            return value.resolve()
        return (root / value).resolve()

    def resolve_stored_path(self, value: str | Path, base_dir: Path | None = None) -> Path:
        """Resolve a path loaded from persisted metadata.

        Older manifests may contain absolute paths from another machine. If the
        original absolute path no longer exists, fall back to the same filename
        inside the current configured data folder.
        """

        path = Path(value)
        if path.is_absolute():
            if path.exists():
                return path
            if base_dir is not None:
                fallback = base_dir / path.name
                if fallback.exists():
                    return fallback
            return path
        return self.resolve_path(path)

    def path_for_storage(self, value: str | Path) -> str:
        """Store project-local paths as portable POSIX-style relative paths."""

        path = Path(value).resolve()
        try:
            return path.relative_to(self.project_root.resolve()).as_posix()
        except ValueError:
            return str(path)

    @property
    def raw_pdf_path(self) -> Path:
        return self.resolve_path(self.raw_pdf_dir)

    @property
    def processed_text_path(self) -> Path:
        return self.resolve_path(self.processed_text_dir)

    @property
    def chroma_path(self) -> Path:
        return self.resolve_path(self.chroma_dir)

    @property
    def dataset_path(self) -> Path:
        return self.resolve_path(self.dataset_dir)

    @property
    def app_state_path(self) -> Path:
        return self.resolve_path(self.app_state_dir)

    @property
    def results_path(self) -> Path:
        return self.resolve_path(self.results_dir)

    # ---- Named files inside those folders. ----

    @property
    def papers_manifest_path(self) -> Path:
        """Record of every downloaded paper (used to skip duplicates)."""
        return self.raw_pdf_path / "manifest.json"

    @property
    def uploads_path(self) -> Path:
        """PDFs uploaded through the chat page."""
        return self.raw_pdf_path / "uploads"

    @property
    def users_db_path(self) -> Path:
        """SQLite database of user accounts and saved conversations."""
        if self.user_db_path:
            return self.resolve_path(self.user_db_path)
        return self.app_state_path / "app_users.sqlite3"

    @property
    def activity_db_path(self) -> Path:
        """SQLite activity log behind the Control Center."""
        return self.app_state_path / "ops.sqlite3"

    @property
    def logs_path(self) -> Path:
        return self.app_state_path / "logs"

    @property
    def flashcards_path(self) -> Path:
        """Question cards made by build_knowledge/step3_make_question_cards.py."""
        return self.dataset_path / "flashcards.json"

    @property
    def fine_tuning_data_path(self) -> Path:
        """Output folder of fine_tuning/step1_build_training_data.py."""
        return self.dataset_path / "gtuning_v2"

    @property
    def backup_zip_path(self) -> Path:
        """Backup archive made from the Control Center."""
        return self.dataset_path / "backup.zip"

    @property
    def eval_report_path(self) -> Path:
        """Report of experiments/does_reranking_find_better_sources.py."""
        return self.results_path / "eval_report.json"

    @property
    def fine_tuning_comparison_path(self) -> Path:
        """Report of experiments/is_fine_tuned_model_better_than_base.py."""
        return self.results_path / "gtuning_comparison.json"

    def ensure_directories(self) -> None:
        """Create all data folders used by the pipeline."""

        for folder in (
            self.raw_pdf_path,
            self.processed_text_path,
            self.chroma_path,
            self.dataset_path,
            self.app_state_path,
        ):
            folder.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached settings object so every service shares one view."""

    settings = Settings()
    settings.ensure_directories()
    return settings
