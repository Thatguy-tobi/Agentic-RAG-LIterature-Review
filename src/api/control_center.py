"""Control Center admin API.

Serves every panel of the RAG Control Center: health probes, KPIs, the event
stream, retrieval/generation inspection, document management, evaluation runs,
analytics, alerts, runtime configuration, prompt versioning, and backups.

Trust model: this router sits behind the same X-API-Key middleware as the rest
of the backend; the Flask frontend additionally gates its /admin proxy behind
the admin role, so only admins ever reach these endpoints.
"""

from __future__ import annotations

import asyncio
import json
import re
import secrets
import shutil
import time
import uuid
import zipfile
from pathlib import Path
from typing import Any

import requests as _requests
from fastapi import APIRouter, Body
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse

from src.monitoring import activity_log as telemetry
from src.settings import get_settings

settings = get_settings()

_CACHE: dict[str, Any] = {}


def _cached(key: str, ttl: float, producer):
    entry = _CACHE.get(key)
    if entry and time.time() - entry[0] < ttl:
        return entry[1]
    value = producer()
    _CACHE[key] = (time.time(), value)
    return value


def _dir_size(path: Path) -> int:
    total = 0
    if path.exists():
        for item in path.rglob("*"):
            try:
                if item.is_file():
                    total += item.stat().st_size
            except OSError:
                continue
    return total


def _artifact_score(paragraphs: list[str]) -> float:
    """Share of paragraphs free of extraction artifacts (1.0 = clean)."""

    if not paragraphs:
        return 0.0
    bad = 0
    for paragraph in paragraphs:
        if re.search(r"[•ﬀ-ﬄ\x00-\x08]|\w- [a-z]", paragraph):
            bad += 1
    return round(1 - bad / len(paragraphs), 3)


def build_admin_router(pipeline, jobs, job_tasks) -> APIRouter:
    router = APIRouter(prefix="/admin", tags=["admin"])

    # ------------------------------------------------------------- helpers

    def _chroma_paper_counts() -> dict[str, int]:
        def produce() -> dict[str, int]:
            counts: dict[str, int] = {}
            try:
                collection = pipeline.store._load_collection()
                data = collection.get(include=["metadatas"], limit=200000)
                for meta in data.get("metadatas") or []:
                    pid = str((meta or {}).get("paper_id") or "")
                    counts[pid] = counts.get(pid, 0) + 1
            except Exception:
                pass
            return counts

        return _cached("chroma_counts", 60, produce)

    def _chroma_total() -> int:
        try:
            return int(pipeline.store._load_collection().count())
        except Exception:
            return -1

    def _start_job(kind: str, coroutine) -> str:
        job_id = uuid.uuid4().hex
        telemetry.record_job(job_id, kind, "running")
        telemetry.emit("job.started", kind=kind, job_id=job_id)

        async def runner():
            try:
                result = await coroutine()
                telemetry.record_job(job_id, kind, "complete", result=result if isinstance(result, dict) else {"ok": True})
                telemetry.emit("job.finished", kind=kind, job_id=job_id)
            except Exception as exc:  # noqa: BLE001
                telemetry.record_job(job_id, kind, "failed", message=str(exc)[:300])
                telemetry.emit("job.finished", status="error", kind=kind, job_id=job_id, error=str(exc)[:300])

        asyncio.create_task(runner())
        return job_id

    # -------------------------------------------------------------- health

    @router.get("/health")
    async def health() -> dict[str, Any]:
        def probe_ollama() -> dict:
            try:
                response = _requests.get(f"{settings.ollama_base_url.rstrip('/')}/api/tags", timeout=2)
                models = [m.get("name") for m in response.json().get("models", [])]
                return {"status": "ok", "detail": f"{len(models)} models", "models": models[:8]}
            except Exception as exc:
                return {"status": "down", "detail": str(exc)[:120]}

        def probe_grobid() -> dict:
            try:
                response = _requests.get(f"{settings.grobid_url.rstrip('/')}/api/isalive", timeout=2)
                return {"status": "ok" if response.ok else "down", "detail": settings.grobid_url}
            except Exception as exc:
                return {"status": "down", "detail": str(exc)[:120]}

        chroma_count = await asyncio.to_thread(_chroma_total)
        ollama, grobid = await asyncio.gather(asyncio.to_thread(probe_ollama), asyncio.to_thread(probe_grobid))
        disk = shutil.disk_usage(settings.project_root)
        return {
            "backend": {"status": "ok", "detail": f"provider={settings.local_llm_provider}"},
            "chroma": {"status": "ok" if chroma_count >= 0 else "down", "detail": f"{chroma_count} vectors"},
            "ollama": ollama,
            "grobid": grobid,
            "gemini": {"status": "ok" if settings.gemini_api_key else "warn",
                       "detail": settings.gemini_model if settings.gemini_api_key else "no API key (fallback mode)"},
            "disk": {"status": "warn" if disk.used / disk.total > 0.8 else "ok",
                     "detail": f"{disk.used // 2**30}GB / {disk.total // 2**30}GB used"},
        }

    @router.get("/kpis")
    async def kpis(since: float = 0) -> dict[str, Any]:
        since = since or (time.time() - 86400)
        papers = len(list(settings.processed_text_path.glob("*.json")))
        chunks = await asyncio.to_thread(_chroma_total)
        storage = _cached("storage", 120, lambda: {
            "chroma": _dir_size(settings.chroma_path),
            "pdfs": _dir_size(settings.raw_pdf_path),
            "processed": _dir_size(settings.processed_text_path),
            "datasets": _dir_size(settings.dataset_path),
        })
        counts = telemetry.counts_by_kind(since)
        rate = telemetry.error_rate(since)
        gemini_calls = counts.get("gemini.called", 0)
        cost_per_call = float(telemetry.config_get("cost_per_gemini_call", 0.0005) or 0)
        return {
            "papers": papers,
            "chunks": chunks,
            "storage": storage,
            "retrieval": telemetry.latency_stats("retrieval.executed", since),
            "generation": telemetry.latency_stats("generation.completed", since),
            "answer": telemetry.latency_stats("answer.completed", since),
            "queries": counts.get("answer.completed", 0),
            "gemini_calls": gemini_calls,
            "gemini_cost_estimate": round(gemini_calls * cost_per_call, 4),
            "errors": rate.get("error", 0),
            "events": sum(rate.values()),
            "active_jobs": len(job_tasks),
            "feedback": telemetry.feedback_summary(),
        }

    # -------------------------------------------------------------- events

    @router.get("/events")
    async def get_events(since: float = 0, kind: str | None = None, status: str | None = None,
                         trace: str | None = None, limit: int = 200) -> dict[str, Any]:
        return {"events": telemetry.events(since=since, kind=kind, status=status, trace_id=trace, limit=limit)}

    @router.get("/events/stream")
    async def stream_events() -> StreamingResponse:
        async def generator():
            last_id = 0
            initial = telemetry.events(limit=1)
            if initial:
                last_id = initial[0]["id"]
            quiet = 0
            while True:
                new = telemetry.events(after_id=last_id, limit=50)
                if new:
                    last_id = max(event["id"] for event in new)
                    for event in reversed(new):
                        yield f"data: {json.dumps(event, default=str)}\n\n"
                    quiet = 0
                else:
                    quiet += 1
                    if quiet >= 10:
                        yield ": keepalive\n\n"
                        quiet = 0
                await asyncio.sleep(1)

        return StreamingResponse(generator(), media_type="text/event-stream")

    @router.get("/traces/{trace_id}")
    async def trace_detail(trace_id: str) -> dict[str, Any]:
        return {"events": telemetry.events(trace_id=trace_id, limit=500)}

    @router.get("/queries")
    async def queries(since: float = 0, limit: int = 100) -> dict[str, Any]:
        return {"queries": telemetry.events(since=since, kind="answer.completed", limit=limit)}

    @router.get("/generations")
    async def generations(since: float = 0, limit: int = 100) -> dict[str, Any]:
        return {"generations": telemetry.events(since=since, kind="generation.completed", limit=limit)}

    # ----------------------------------------------------------- documents

    @router.get("/documents")
    async def documents() -> dict[str, Any]:
        def produce() -> list[dict]:
            counts = _chroma_paper_counts()
            rows = []
            for path in sorted(settings.processed_text_path.glob("*.json")):
                try:
                    doc = json.loads(path.read_text(encoding="utf-8"))
                except (ValueError, OSError):
                    continue
                paragraphs = doc.get("paragraphs") or []
                rows.append({
                    "file": path.name,
                    "paper_id": doc.get("paper_id", ""),
                    "title": doc.get("title", path.stem)[:140],
                    "authors": "; ".join(doc.get("authors") or [])[:120],
                    "year": doc.get("year") or "",
                    "sections": len(doc.get("sections") or []),
                    "references": len(doc.get("references") or []),
                    "chunks_indexed": counts.get(str(doc.get("paper_id") or ""), 0),
                    "quality": _artifact_score(paragraphs),
                    "modified": path.stat().st_mtime,
                })
            return rows

        return {"documents": await asyncio.to_thread(produce)}

    @router.post("/documents/{file_name}/reindex")
    async def reindex_document(file_name: str) -> dict[str, Any]:
        path = settings.processed_text_path / Path(file_name).name
        if not path.exists():
            return JSONResponse(status_code=404, content={"error": "Unknown document"})

        def work() -> dict:
            doc = json.loads(path.read_text(encoding="utf-8"))
            pid = str(doc.get("paper_id") or "")
            collection = pipeline.store._load_collection()
            if pid:
                collection.delete(where={"paper_id": pid})
            _CACHE.pop("chroma_counts", None)
            indexed = pipeline.store.index_processed_file(path)
            return {"indexed_chunks": indexed}

        result = await asyncio.to_thread(work)
        telemetry.emit("admin.reindex", file=file_name, **result)
        return result

    @router.delete("/documents/{file_name}")
    async def delete_document(file_name: str) -> dict[str, Any]:
        path = settings.processed_text_path / Path(file_name).name
        if not path.exists():
            return JSONResponse(status_code=404, content={"error": "Unknown document"})

        def work() -> dict:
            doc = json.loads(path.read_text(encoding="utf-8"))
            pid = str(doc.get("paper_id") or "")
            if pid:
                try:
                    pipeline.store._load_collection().delete(where={"paper_id": pid})
                except Exception:
                    pass
            path.unlink(missing_ok=True)
            _CACHE.pop("chroma_counts", None)
            return {"deleted": file_name, "paper_id": pid}

        result = await asyncio.to_thread(work)
        telemetry.emit("admin.delete_document", **result)
        return result

    # ---------------------------------------------------------- playground

    @router.post("/playground")
    async def playground(body: dict = Body(...)) -> dict[str, Any]:
        question = str(body.get("question") or "").strip()
        if len(question) < 3:
            return JSONResponse(status_code=400, content={"error": "Question too short"})
        k = max(1, min(int(body.get("k") or 5), 20))
        section = str(body.get("section") or "") or None
        use_reranker = bool(body.get("use_reranker", True))

        def work() -> list[dict]:
            candidate_k = max(k, settings.rerank_candidates) if use_reranker else k
            matches = pipeline.store.search(question, candidate_k, section)
            if use_reranker and pipeline.reranker and pipeline.reranker.enabled and matches:
                matches = pipeline.reranker.rerank(question, matches, k)
            else:
                matches = matches[:k]
            return [{
                "id": match.get("id"),
                "title": (match.get("metadata") or {}).get("title", ""),
                "section": (match.get("metadata") or {}).get("section", ""),
                "distance": match.get("distance"),
                "rerank_score": match.get("rerank_score"),
                "text": (match.get("text") or "")[:400],
            } for match in matches]

        results = await asyncio.to_thread(work)
        return {"results": results, "k": k, "section": section or "", "reranker": use_reranker}

    # ---------------------------------------------------------- evaluation

    @router.post("/eval/run")
    async def eval_run(body: dict = Body(default={})) -> dict[str, Any]:
        k = int(body.get("k") or 5)
        limit = int(body.get("limit") or 30)
        judge = bool(body.get("judge", False))

        async def work():
            from src.agent.evaluation import Evaluator

            evaluator = Evaluator(store=pipeline.store, reranker=pipeline.reranker, pipeline=pipeline)
            report = await evaluator.run(k=k, limit=limit, judge=judge)
            telemetry.add_eval_run("evaluation", report)
            return report

        return {"job_id": _start_job("evaluation", work)}

    @router.post("/compare/run")
    async def compare_run(body: dict = Body(default={})) -> dict[str, Any]:
        gtuned = str(body.get("gtuned") or "").strip()
        baseline = str(body.get("baseline") or settings.ollama_model).strip()
        if not gtuned:
            return JSONResponse(status_code=400, content={"error": "gtuned model name required"})
        k = int(body.get("k") or 5)
        limit = int(body.get("limit") or 20)

        async def work():
            from src.agent.evaluation import Evaluator
            from src.agent.pipeline import AgenticRagPipeline, LocalGemmaGenerator

            async def one(model_name: str):
                generator = LocalGemmaGenerator(model_override=model_name)
                eval_pipeline = AgenticRagPipeline(
                    store=pipeline.store, reranker=pipeline.reranker, generator=generator)
                evaluator = Evaluator(store=pipeline.store, reranker=pipeline.reranker, pipeline=eval_pipeline)
                return await evaluator.evaluate_answers(k=k, limit=limit)

            report = {
                "baseline_model": baseline, "gtuned_model": gtuned,
                "baseline": await one(baseline), "gtuned": await one(gtuned),
            }
            telemetry.add_eval_run("comparison", report)
            return report

        return {"job_id": _start_job("comparison", work)}

    @router.get("/eval/history")
    async def eval_hist() -> dict[str, Any]:
        return {"runs": telemetry.eval_history()}

    # ----------------------------------------------------------- analytics

    @router.get("/analytics")
    async def analytics(since: float = 0) -> dict[str, Any]:
        since = since or (time.time() - 7 * 86400)
        retrieved = telemetry.events(since=since, kind="retrieval.executed", limit=1000)
        paper_hits: dict[str, int] = {}
        section_use: dict[str, int] = {}
        for event in retrieved:
            payload = event.get("payload") or {}
            if payload.get("section"):
                section_use[payload["section"]] = section_use.get(payload["section"], 0) + 1
            for result in payload.get("results") or []:
                title = result.get("paper") or "?"
                paper_hits[title] = paper_hits.get(title, 0) + 1
        return {
            "volume": telemetry.daily_counts("answer.completed", days=14),
            "stage_latency": {
                "gemini": telemetry.latency_stats("gemini.called", since),
                "retrieval": telemetry.latency_stats("retrieval.executed", since),
                "generation": telemetry.latency_stats("generation.completed", since),
                "answer": telemetry.latency_stats("answer.completed", since),
            },
            "top_papers": sorted(
                [{"paper": k, "hits": v} for k, v in paper_hits.items()],
                key=lambda item: -item["hits"])[:12],
            "section_usage": section_use,
        }

    # -------------------------------------------------------- observability

    @router.get("/errors")
    async def errors(since: float = 0) -> dict[str, Any]:
        return {"groups": telemetry.error_groups(since=since or (time.time() - 7 * 86400))}

    @router.get("/jobs")
    async def jobs_list() -> dict[str, Any]:
        active = [{"job_id": jid, "status": job.status, "stage": job.stage, "message": job.message}
                  for jid, job in jobs.items() if job.status not in {"complete", "failed", "cancelled"}]
        return {"active": active, "history": telemetry.jobs_history()}

    @router.get("/alerts")
    async def alerts() -> dict[str, Any]:
        hour_ago = time.time() - 3600
        items = []
        rate = telemetry.error_rate(hour_ago)
        total = rate.get("ok", 0) + rate.get("error", 0)
        if total >= 5 and rate.get("error", 0) / total > 0.2:
            items.append({"severity": "high",
                          "message": f"Error-rate spike: {rate['error']}/{total} events failed in the last hour"})
        recent_gen = telemetry.events(kind="generation.completed", limit=3)
        if len(recent_gen) == 3 and all(g["status"] == "error" for g in recent_gen):
            items.append({"severity": "high", "message": "Last 3 generations failed (empty or error)"})
        disk = shutil.disk_usage(settings.project_root)
        if disk.used / disk.total > 0.8:
            items.append({"severity": "medium",
                          "message": f"Disk over 80% ({disk.used // 2**30}GB / {disk.total // 2**30}GB)"})
        probes = await health()
        for name, probe in probes.items():
            if probe.get("status") == "down":
                items.append({"severity": "high", "message": f"Service down: {name} — {probe.get('detail')}"})
        return {"alerts": items}

    # ------------------------------------------------------- administration

    _CONFIG_KEYS = {"ollama_model", "enable_reranker", "enable_agent_loop", "cost_per_gemini_call"}

    @router.get("/config")
    async def get_config() -> dict[str, Any]:
        return {
            "overrides": telemetry.config_all(),
            "effective": {
                "provider": settings.local_llm_provider,
                "ollama_model": telemetry.config_get("ollama_model") or settings.ollama_model,
                "enable_reranker": telemetry.config_flag("enable_reranker", settings.enable_reranker),
                "enable_agent_loop": telemetry.config_flag("enable_agent_loop", settings.enable_agent_loop),
                "agent_max_iterations": settings.agent_max_iterations,
                "rerank_candidates": settings.rerank_candidates,
            },
        }

    @router.put("/config")
    async def put_config(body: dict = Body(...)) -> dict[str, Any]:
        applied = {}
        for key, value in body.items():
            if key in _CONFIG_KEYS:
                telemetry.config_set(key, None if value in (None, "") else str(value))
                applied[key] = value
        telemetry.emit("admin.config_changed", **applied)
        return {"applied": applied}

    @router.post("/config/rotate-key")
    async def rotate_key() -> dict[str, Any]:
        new_key = secrets.token_urlsafe(32)
        telemetry.config_set("backend_api_key_extra", new_key)
        telemetry.emit("admin.key_rotated")
        return {
            "new_key": new_key,
            "note": "The backend now accepts BOTH the env key and this key. Update BACKEND_API_KEY "
                    "on the frontend host to the new value, then remove the env key at your leisure.",
        }

    @router.get("/prompts")
    async def prompts_list() -> dict[str, Any]:
        from src.agent.prompts import GENERATION_INSTRUCTIONS

        return {"default": GENERATION_INSTRUCTIONS, "versions": telemetry.prompt_versions("generation")}

    @router.post("/prompts")
    async def prompts_create(body: dict = Body(...)) -> dict[str, Any]:
        text = str(body.get("body") or "").strip()
        if len(text) < 20:
            return JSONResponse(status_code=400, content={"error": "Prompt too short"})
        version_id = telemetry.prompt_create("generation", text, activate=bool(body.get("activate")))
        telemetry.emit("admin.prompt_created", version=version_id)
        return {"id": version_id}

    @router.post("/prompts/{version_id}/activate")
    async def prompts_activate(version_id: int) -> dict[str, Any]:
        ok = telemetry.prompt_activate(version_id)
        telemetry.emit("admin.prompt_activated", version=version_id)
        return {"ok": ok}

    @router.post("/prompts/deactivate")
    async def prompts_deactivate() -> dict[str, Any]:
        for version in telemetry.prompt_versions("generation"):
            if version.get("active"):
                telemetry.prompt_activate(-1)  # no-op guard
        # Explicit: clear all active flags so the code default applies again.
        try:
            import sqlite3  # noqa: F401
            from src.monitoring.activity_log import _connect  # type: ignore

            with _connect() as conn:
                conn.execute("UPDATE prompt_versions SET active = 0 WHERE name = 'generation'")
        except Exception:
            pass
        return {"ok": True}

    @router.get("/embedding")
    async def embedding_registry() -> dict[str, Any]:
        def produce() -> dict:
            try:
                collection = pipeline.store._load_collection()
                return {
                    "collection": settings.chroma_collection,
                    "indexed_with": (collection.metadata or {}).get("embedding_model", "(unrecorded)"),
                    "configured": settings.dragon_context_model,
                    "query_encoder": settings.dragon_query_model,
                    "vectors": collection.count(),
                    "match": (collection.metadata or {}).get("embedding_model") == settings.dragon_context_model,
                }
            except Exception as exc:
                return {"error": str(exc)[:200]}

        return await asyncio.to_thread(produce)

    @router.get("/backup")
    async def backup(include_chroma: bool = False):
        def produce() -> Path:
            target = settings.backup_zip_path
            with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as zf:
                folders = [settings.processed_text_path, settings.dataset_path, settings.raw_pdf_path]
                if include_chroma:
                    folders.append(settings.chroma_path)
                for folder in folders:
                    for item in folder.rglob("*"):
                        if item.is_file() and item.name != settings.backup_zip_path.name:
                            zf.write(item, item.relative_to(settings.project_root))
                ops = settings.activity_db_path
                if ops.exists():
                    zf.write(ops, ops.relative_to(settings.project_root))
                users = settings.users_db_path
                if users.exists():
                    zf.write(users, users.relative_to(settings.project_root))
            return target

        path = await asyncio.to_thread(produce)
        telemetry.emit("admin.backup_created", size=path.stat().st_size)
        return FileResponse(path, media_type="application/zip", filename="rag-backup.zip")

    return router
