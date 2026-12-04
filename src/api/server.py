"""FastAPI backend for the Agentic RAG pipeline."""

from __future__ import annotations

import asyncio
import hmac
import json
import logging
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import aiohttp
from fastapi import Body, FastAPI, File, Form, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from src.monitoring import activity_log as telemetry
from src.settings import get_settings
from src.connections.paper_search import PaperScraper
from src.connections.grobid import GrobidExtractor
from src.agent.query_rewriter import QueryTransformer
from src.agent.pipeline import AgenticRagPipeline
from src.logic.file_helpers import slugify


logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s [%(name)s] %(message)s")
logger = logging.getLogger(__name__)
settings = get_settings()

# Uploaded PDFs are streamed to disk in chunks and capped, so a huge upload
# cannot exhaust memory or fill the volume.
MAX_UPLOAD_BYTES = 32 * 1024 * 1024
# GROBID handles a couple of concurrent requests comfortably; more just queues
# inside the JVM and risks timeouts.
GROBID_CONCURRENCY = 2

app = FastAPI(
    title="Agentic Academic Literature RAG API",
    version="1.0.0",
    description="FastAPI microservice for scraping, extraction, embedding, retrieval, and generation.",
)

# The browser only ever talks to the Flask frontend, which proxies to this API
# server-to-server, so CORS is not actually exercised in the current design. It
# is kept (scoped to the configured frontend origin) purely so a future direct
# browser call would work, without the previous hardcoded wrong port (5000).
app.add_middleware(
    CORSMiddleware,
    allow_origins=[settings.frontend_base_url],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Paths that stay reachable without the shared secret. The interactive API docs
# are only open outside production; a public deployment should not advertise
# its endpoint schema.
if settings.app_env.lower() == "production":
    _OPEN_PATHS = {"/health"}
else:
    _OPEN_PATHS = {"/health", "/docs", "/redoc", "/openapi.json"}


@app.middleware("http")
async def require_api_key(request, call_next):
    """Reject requests lacking the shared secret, when one is configured.

    This is intentionally env-gated: with no BACKEND_API_KEY the backend stays
    open for local development, but setting the variable (e.g. on RunPod where
    the port may be publicly reachable) locks every functional endpoint behind a
    matching X-API-Key header sent by the Flask frontend. The comparison is
    constant-time so the key cannot be recovered via timing differences.
    """

    expected = settings.backend_api_key
    if expected and request.url.path not in _OPEN_PATHS:
        provided = request.headers.get("x-api-key") or ""
        # A rotated key (Control Center) is accepted alongside the env key so
        # rotation never locks the frontend out mid-swap.
        rotated = str(telemetry.config_get("backend_api_key_extra") or "")
        if not hmac.compare_digest(provided, expected) and not (
            rotated and hmac.compare_digest(provided, rotated)
        ):
            return JSONResponse(status_code=401, content={"detail": "Invalid or missing API key."})
    return await call_next(request)


@app.middleware("http")
async def request_trace(request, call_next):
    """Attach a trace id, log the request, and emit a telemetry event."""

    request_id = telemetry.start_trace()
    started = time.perf_counter()
    response = await call_next(request)
    duration_ms = (time.perf_counter() - started) * 1000
    response.headers["X-Request-ID"] = request_id
    # Streams and the Control Center's own polling would drown the log/event
    # stream in noise, so only functional endpoints are traced.
    path = request.url.path
    if "/progress/" not in path and not path.startswith("/admin") and path != "/health":
        logger.info("%s %s -> %s (%.0f ms) [%s]", request.method, path, response.status_code, duration_ms, request_id)
        telemetry.emit(
            "request.completed",
            status="ok" if response.status_code < 500 else "error",
            duration_ms=duration_ms, method=request.method, path=path, code=response.status_code,
        )
    return response


class QueryRequest(BaseModel):
    question: str = Field(min_length=3)
    top_k: int = Field(default=5, ge=1, le=12)
    citation_style: str = Field(default="apa")
    history: list[dict[str, str]] = Field(default_factory=list)


class IngestRequest(BaseModel):
    query: str = Field(min_length=3)
    max_results: int = Field(default=5, ge=1, le=25)


@dataclass
class JobState:
    status: str = "queued"
    stage: str = "queued"
    message: str = "Queued"
    current: int = 0
    total: int = 1
    errors: list[str] = field(default_factory=list)
    result: dict[str, Any] = field(default_factory=dict)
    # Accumulated answer text while the LLM streams tokens. The progress SSE
    # carries this so the UI can render the answer as it is generated.
    answer_partial: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "stage": self.stage,
            "message": self.message,
            "current": self.current,
            "total": self.total,
            "percent": int((self.current / max(self.total, 1)) * 100),
            "errors": self.errors,
            "result": self.result,
            "answer_partial": self.answer_partial,
        }


jobs: dict[str, JobState] = {}
job_tasks: dict[str, asyncio.Task] = {}
pipeline = AgenticRagPipeline()


def _warm_models() -> None:
    """Pre-load the retrieval and generation models.

    Every model in the stack loads lazily on first use, which makes the first
    user query minutes-slow (and historically tripped reverse-proxy idle
    timeouts). Each stage warms independently and failures are non-fatal.
    """

    try:
        pipeline.store.search("warm up", top_k=1)
        logger.info("Warmup: vector store + query encoder ready")
    except Exception as exc:
        logger.warning("Warmup: vector search unavailable: %s", exc)
    try:
        if pipeline.reranker and pipeline.reranker.enabled:
            pipeline.reranker.score("warm up", ["warm up"])
            logger.info("Warmup: cross-encoder ready")
    except Exception as exc:
        logger.warning("Warmup: reranker unavailable: %s", exc)
    try:
        pipeline.generator.generate("Reply with the word OK.", [{"text": "OK", "in_text": "[1]"}])
        logger.info("Warmup: generator ready")
    except Exception as exc:
        logger.warning("Warmup: generator unavailable: %s", exc)


@app.on_event("startup")
async def _startup_warmup() -> None:
    # Opt-in via LOAD_LLM_ON_STARTUP (finally wired up: it was previously a
    # documented setting that nothing read).
    if settings.load_llm_on_startup:
        asyncio.create_task(asyncio.to_thread(_warm_models))


# Control Center admin API (health, KPIs, events, documents, evaluation,
# analytics, config, prompts, backups). Same X-API-Key trust boundary; the
# Flask frontend additionally restricts its /admin proxy to admin users.
from src.api.control_center import build_admin_router  # noqa: E402

app.include_router(build_admin_router(pipeline, jobs, job_tasks))


@app.post("/feedback")
async def feedback(payload: dict = Body(...)) -> dict[str, Any]:
    """User thumbs up/down on an answer (aggregated in the Control Center)."""

    rating = 1 if int(payload.get("rating", 0)) > 0 else -1
    telemetry.add_feedback(rating, str(payload.get("question") or ""), payload.get("conversation_id"))
    return {"ok": True}

# Finished jobs are kept briefly so the SSE stream can deliver the final state,
# then pruned. Without this the in-memory job dictionaries grow for the whole
# process lifetime. Dicts preserve insertion order, so the oldest finished jobs
# are dropped first.
MAX_FINISHED_JOBS = 50
_FINISHED_STATUSES = {"complete", "failed", "cancelled"}


def _prune_finished_jobs() -> None:
    """Drop the oldest finished jobs once more than MAX_FINISHED_JOBS exist."""

    finished = [job_id for job_id, job in jobs.items() if job.status in _FINISHED_STATUSES]
    for job_id in finished[: max(len(finished) - MAX_FINISHED_JOBS, 0)]:
        jobs.pop(job_id, None)
        job_tasks.pop(job_id, None)


def _set_progress(job_id: str, stage: str, message: str, current: int, total: int) -> None:
    job = jobs[job_id]
    if job.status == "cancelled":
        raise asyncio.CancelledError()
    job.stage = stage
    job.message = message
    job.current = current
    job.total = max(total, 1)
    job.status = "running"


async def _extract_paths(job_id: str, paths: list[Path]) -> list[Path]:
    """Run GROBID over a set of PDFs concurrently, reporting per-paper progress.

    Extraction is network-bound (the GROBID JVM does the work), so a small
    amount of concurrency cuts multi-paper ingests substantially without
    overloading the service.
    """

    extractor = GrobidExtractor()
    semaphore = asyncio.Semaphore(GROBID_CONCURRENCY)
    completed = 0

    async with aiohttp.ClientSession(headers={"User-Agent": "AgenticRAG-FYP/1.0"}) as session:

        async def extract_one(pdf_path: Path) -> Path | None:
            nonlocal completed
            async with semaphore:
                output = await extractor.extract_one(session, pdf_path)
            completed += 1
            _set_progress(job_id, "extract", f"Ran GROBID on {pdf_path.name}", completed, len(paths) or 1)
            return output

        results = await asyncio.gather(*(extract_one(path) for path in paths))
    return [path for path in results if path]


async def _index_paths(job_id: str, paths: list[Path]) -> int:
    """Embed extracted JSON files into ChromaDB with DRAGON+."""

    if not paths:
        return 0
    # Reuse the singleton pipeline's store so the heavy DRAGON+ encoders are
    # loaded once for the process instead of being reloaded for every job.
    store = pipeline.store
    indexed_count = 0
    for index, path in enumerate(paths, start=1):
        _set_progress(job_id, "embed", f"Embedding {path.name} with DRAGON+", index, len(paths))
        indexed_count += await asyncio.to_thread(store.index_processed_file, path)
    return indexed_count


async def _run_research_job(
    job_id: str,
    question: str,
    upload_path: Path | None,
    download_extra: bool,
    max_results: int,
    top_k: int = 5,
    citation_style: str = "apa",
    history: list[dict[str, str]] | None = None,
) -> None:
    """Full chat-time research pipeline.

    This is the path used by the GUI. It can process an uploaded PDF, optionally
    expand the local library with fresh online papers, then answer from ChromaDB.
    Progress is streamed through SSE so the user sees the system's reasoning
    workflow before the final response appears.
    """

    job = jobs[job_id]
    extracted: list[Path] = []
    downloads: list[dict[str, Any]] = []
    search_plan: dict[str, Any] = {}
    # The job id doubles as the trace id, tying every pipeline event
    # (routing, downloads, extraction, retrieval, generation) to this job.
    telemetry.start_trace(job_id)
    telemetry.record_job(job_id, "research", "running", message=question[:200])
    telemetry.emit("job.started", kind="research", job_id=job_id, question=question[:200])
    try:
        # Agentic routing decision. This single Gemini call is reused for the
        # final answer (passed into pipeline.answer) so we never plan twice.
        _set_progress(job_id, "route", "Deciding how to handle the question", 0, 1)
        plan = await pipeline.plan(question, history=history)
        job.result["plan"] = plan
        route_choice = plan.get("route", "rag")
        _set_progress(job_id, "route", f"Route: {route_choice} — {plan.get('reason', '')}", 1, 1)

        # Route "clarify": the question is too vague to answer well, so ask a
        # follow-up instead of running expensive retrieval on a weak query.
        if route_choice == "clarify":
            answer = await pipeline.answer(
                question, top_k=top_k, plan=plan, citation_style=citation_style, history=history
            )
            if job.status == "cancelled":
                raise asyncio.CancelledError()
            job.status = "complete"
            job.stage = "complete"
            job.message = "Clarification requested"
            job.result.update(
                {
                    "plan": plan,
                    "downloads": [],
                    "extracted_files": [],
                    "indexed_chunks": 0,
                    "answer": answer,
                }
            )
            return

        if upload_path:
            job.result["uploaded_pdf"] = settings.path_for_storage(upload_path)
            _set_progress(job_id, "upload", f"Received {upload_path.name}", 1, 1)
            extracted.extend(await _extract_paths(job_id, [upload_path]))

        # Route "download_then_rag": the agent judged the local library likely
        # lacks the needed papers, so fetch fresh ones even if the user left the
        # download toggle off. An explicit user toggle can still force downloads.
        agent_wants_download = route_choice == "download_then_rag" or bool(plan.get("needs_download"))
        do_download = download_extra or agent_wants_download
        # If the agent triggered the download but the user set max_results to 0,
        # fall back to a small default so "download_then_rag" actually fetches.
        effective_max = max_results if max_results > 0 else (3 if agent_wants_download else 0)

        if do_download:
            origin = "agent requested fresh papers" if agent_wants_download and not download_extra else "downloading papers"
            _set_progress(job_id, "optimize", f"Extracting the core research concept with Gemini ({origin})", 0, 1)
            search_plan = await QueryTransformer().transform_for_ingestion(question)
            search_query = (
                search_plan.get("arxiv_search_phrase")
                or search_plan.get("semantic_scholar_search_phrase")
                or search_plan.get("core_concept")
                or question
            )
            job.result["search_plan"] = search_plan
            _set_progress(job_id, "optimize", f"Searching for: {search_query}", 1, 1)

            scraper = PaperScraper()
            downloads = await scraper.download(
                search_query,
                max_results=effective_max,
                progress=lambda message, current, total: _set_progress(job_id, "download", message, current, total),
            )
            downloaded_paths = []
            for item in downloads:
                if item.get("status") in {"downloaded", "existing"} and item.get("path"):
                    downloaded_paths.append(settings.resolve_stored_path(item["path"], base_dir=settings.raw_pdf_path))
            extracted.extend(await _extract_paths(job_id, downloaded_paths))
        else:
            _set_progress(job_id, "download", "Skipped online paper download", 1, 1)

        indexed_count = await _index_paths(job_id, extracted)
        _set_progress(job_id, "answer", "Retrieving evidence and generating the response", 0, 1)

        # Stream tokens into the job state as they arrive. generate() runs in a
        # worker thread; this callback only assigns a string, which is safe, and
        # the progress SSE polls answer_partial to push it to the browser.
        def on_token(partial: str) -> None:
            job.answer_partial = partial

        # Surface each agent reasoning step (search / reflect / refine) as a live
        # progress update so the UI shows the ReAct loop as it happens.
        def on_step(message: str) -> None:
            _set_progress(job_id, "reason", message, 0, 1)

        answer = await pipeline.answer(
            question,
            top_k=top_k,
            plan=plan,
            citation_style=citation_style,
            history=history,
            on_token=on_token,
            on_step=on_step,
        )
        if job.status == "cancelled":
            raise asyncio.CancelledError()
        _set_progress(job_id, "complete", "Answer ready", 1, 1)
        job.status = "complete"
        job.result.update(
            {
                "plan": plan,
                "search_plan": search_plan,
                "downloads": downloads,
                "extracted_files": [settings.path_for_storage(path) for path in extracted],
                "indexed_chunks": indexed_count,
                "answer": answer,
            }
        )
    except asyncio.CancelledError:
        job.status = "cancelled"
        job.stage = "cancelled"
        job.message = "Stopped by user"
    except Exception as exc:
        logger.exception("Research job failed")
        job.status = "failed"
        job.message = str(exc)
        job.errors.append(str(exc))
        telemetry.emit("error.raised", status="error", kind_detail="research_job", error=str(exc)[:300])
    finally:
        telemetry.record_job(job_id, "research", job.status, message=(job.message or "")[:300])
        telemetry.emit("job.finished", status="error" if job.status == "failed" else "ok",
                       kind="research", job_id=job_id, outcome=job.status)
        job_tasks.pop(job_id, None)


async def _run_ingestion(job_id: str, request: IngestRequest) -> None:
    job = jobs[job_id]
    telemetry.start_trace(job_id)
    telemetry.record_job(job_id, "ingest", "running", message=request.query[:200])
    telemetry.emit("job.started", kind="ingest", job_id=job_id)
    try:
        _set_progress(job_id, "optimize", "Extracting core concept with Gemini", 0, 1)
        search_plan = await QueryTransformer().transform_for_ingestion(request.query)
        search_query = (
            search_plan.get("arxiv_search_phrase")
            or search_plan.get("semantic_scholar_search_phrase")
            or search_plan.get("core_concept")
            or request.query
        )
        job.result["search_plan"] = search_plan
        _set_progress(job_id, "optimize", f"Optimized search: {search_query}", 1, 1)

        scraper = PaperScraper()
        downloads = await scraper.download(
            search_query,
            max_results=request.max_results,
            progress=lambda message, current, total: _set_progress(job_id, "download", message, current, total),
        )

        extractor = GrobidExtractor()
        downloaded_paths = [
            item.get("path")
            for item in downloads
            if item.get("status") in {"downloaded", "existing"} and item.get("path")
        ]
        extracted = []
        async with aiohttp.ClientSession(headers={"User-Agent": "AgenticRAG-FYP/1.0"}) as session:
            for index, pdf_path in enumerate(downloaded_paths, start=1):
                _set_progress(job_id, "extract", f"Extracting {pdf_path}", index, len(downloaded_paths) or 1)
                resolved_pdf_path = settings.resolve_stored_path(pdf_path, base_dir=settings.raw_pdf_path)
                output = await extractor.extract_one(session, resolved_pdf_path)
                if output:
                    extracted.append(output)

        _set_progress(job_id, "embed", "Embedding extracted chunks with DRAGON+", 0, 1)
        store = pipeline.store
        indexed_count = 0
        for path in extracted:
            indexed_count += await asyncio.to_thread(store.index_processed_file, path)
        _set_progress(job_id, "complete", "Ingestion complete", 1, 1)
        job.status = "complete"
        job.result = {
            "search_plan": search_plan,
            "downloads": downloads,
            "extracted_files": [settings.path_for_storage(path) for path in extracted],
            "indexed_chunks": indexed_count,
        }
    except asyncio.CancelledError:
        job.status = "cancelled"
        job.stage = "cancelled"
        job.message = "Stopped by user"
    except Exception as exc:
        logger.exception("Ingestion job failed")
        job.status = "failed"
        job.message = str(exc)
        job.errors.append(str(exc))
        telemetry.emit("error.raised", status="error", kind_detail="ingest_job", error=str(exc)[:300])
    finally:
        telemetry.record_job(job_id, "ingest", job.status, message=(job.message or "")[:300])
        telemetry.emit("job.finished", status="error" if job.status == "failed" else "ok",
                       kind="ingest", job_id=job_id, outcome=job.status)
        job_tasks.pop(job_id, None)


@app.get("/health")
async def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "grobid_url": settings.grobid_url,
        "collection": settings.chroma_collection,
        "llm_provider": settings.local_llm_provider,
        "ollama_model": settings.ollama_model if settings.local_llm_provider == "ollama" else None,
        "llamacpp_base_url": settings.llamacpp_base_url if settings.local_llm_provider == "llamacpp" else None,
        "reranker": settings.reranker_model if settings.enable_reranker else None,
        "rerank_candidates": settings.rerank_candidates if settings.enable_reranker else 0,
        "agent_loop": settings.enable_agent_loop,
        "agent_max_iterations": settings.agent_max_iterations if settings.enable_agent_loop else 1,
    }


@app.get("/graph")
async def graph(include_all: bool = False) -> dict[str, Any]:
    """Citation graph of the indexed library (papers + shared references)."""

    from src.logic.citation_graph import build_citation_graph

    return await asyncio.to_thread(build_citation_graph, None, include_all)


@app.post("/query")
async def query(request: QueryRequest) -> dict[str, Any]:
    return await pipeline.answer(
        request.question,
        top_k=request.top_k,
        citation_style=request.citation_style,
        history=request.history,
    )


@app.post("/ingest/start")
async def start_ingestion(request: IngestRequest) -> dict[str, str]:
    _prune_finished_jobs()
    job_id = uuid.uuid4().hex
    jobs[job_id] = JobState()
    job_tasks[job_id] = asyncio.create_task(_run_ingestion(job_id, request))
    return {"job_id": job_id}


@app.post("/research/start")
async def start_research(
    question: str = Form(..., min_length=3),
    download_extra: bool = Form(True),
    max_results: int = Form(3, ge=0, le=10),
    top_k: int = Form(5, ge=1, le=12),
    citation_style: str = Form("apa"),
    history: str = Form("[]"),
    paper: UploadFile | None = File(default=None),
) -> dict[str, str]:
    """Start a chat-time research job with optional PDF upload.

    The uploaded file is saved before the background task starts because request
    file handles are closed after the HTTP response returns.
    """

    upload_path: Path | None = None
    if paper and paper.filename:
        if not paper.filename.lower().endswith(".pdf"):
            return {"error": "Only PDF uploads are supported."}
        # Validate content, not just the extension, and stream to disk with a
        # size cap so an oversized upload cannot exhaust memory or the volume.
        head = await paper.read(4)
        if head != b"%PDF":
            return {"error": "The uploaded file is not a valid PDF."}
        uploads_dir = settings.uploads_path
        uploads_dir.mkdir(parents=True, exist_ok=True)
        upload_path = uploads_dir / f"{uuid.uuid4().hex}-{slugify(paper.filename)}"
        too_large = False
        written = len(head)
        with upload_path.open("wb") as handle:
            handle.write(head)
            while True:
                chunk = await paper.read(1024 * 1024)
                if not chunk:
                    break
                written += len(chunk)
                if written > MAX_UPLOAD_BYTES:
                    too_large = True
                    break
                handle.write(chunk)
        if too_large:
            upload_path.unlink(missing_ok=True)
            return {"error": f"PDF exceeds the {MAX_UPLOAD_BYTES // (1024 * 1024)} MB upload limit."}

    _prune_finished_jobs()
    # History arrives as a JSON string in the multipart form; parse defensively.
    try:
        parsed_history = json.loads(history) if history else []
        if not isinstance(parsed_history, list):
            parsed_history = []
    except (ValueError, TypeError):
        parsed_history = []

    job_id = uuid.uuid4().hex
    jobs[job_id] = JobState()
    job_tasks[job_id] = asyncio.create_task(
        _run_research_job(
            job_id, question, upload_path, download_extra, max_results, top_k, citation_style, parsed_history
        )
    )
    return {"job_id": job_id}


async def _job_event_stream(job_id: str, poll_seconds: float):
    """Shared SSE generator for job progress.

    Emits only when the job state changes (so streamed answer tokens flow
    smoothly without flooding), and sends a comment heartbeat during silent
    stretches (downloads, GROBID, first model load, generation) so reverse
    proxies with ~100s idle timeouts never cut the stream.
    """

    last_payload = None
    quiet_ticks = 0
    keepalive_every = max(int(10 / poll_seconds), 1)  # ~every 10 seconds
    while True:
        job = jobs.get(job_id)
        if job is None:
            yield f"data: {json.dumps({'status': 'missing', 'message': 'Unknown job'})}\n\n"
            break
        payload = job.as_dict()
        if payload != last_payload:
            yield f"data: {json.dumps(payload)}\n\n"
            last_payload = payload
            quiet_ticks = 0
        else:
            quiet_ticks += 1
            if quiet_ticks >= keepalive_every:
                yield ": keepalive\n\n"
                quiet_ticks = 0
        if job.status in _FINISHED_STATUSES:
            break
        await asyncio.sleep(poll_seconds)


@app.get("/ingest/progress/{job_id}")
async def ingest_progress(job_id: str) -> StreamingResponse:
    return StreamingResponse(_job_event_stream(job_id, 1.0), media_type="text/event-stream")


@app.get("/research/progress/{job_id}")
async def research_progress(job_id: str) -> StreamingResponse:
    return StreamingResponse(_job_event_stream(job_id, 0.2), media_type="text/event-stream")


@app.post("/research/cancel/{job_id}")
async def cancel_research(job_id: str) -> dict[str, str]:
    job = jobs.get(job_id)
    if job is None:
        return {"status": "missing", "message": "Unknown job"}
    if job.status not in _FINISHED_STATUSES:
        job.status = "cancelled"
        job.stage = "cancelled"
        job.message = "Stopped by user"
        task = job_tasks.get(job_id)
        if task and not task.done():
            task.cancel()
    return {"status": job.status, "message": job.message}


@app.get("/ingest/jobs/{job_id}")
async def get_job(job_id: str) -> dict[str, Any]:
    job = jobs.get(job_id)
    if job is None:
        return {"status": "missing", "message": "Unknown job"}
    return job.as_dict()
