"""Operational telemetry for the RAG Control Center.

One append-only event log + small operational tables in the SQLite file
``settings.activity_db_path`` (``local_data/app_state/ops.sqlite3``).
Every pipeline stage calls :func:`emit`; a ``trace_id`` (propagated through a
contextvar, so it survives ``asyncio.to_thread``) ties all events of one
request or job together. Everything here is FAIL-OPEN: telemetry must never
break the pipeline, so every write is wrapped and errors are logged-and-dropped.

Tables
------
events           (id, ts, trace_id, kind, status, duration_ms, payload JSON)
jobs             persisted job history (in-memory JobState mirrored on finish)
ops_config       runtime setting overrides read without restart
prompt_versions  versioned prompt templates (generation instructions)
eval_runs        stored evaluation / comparison reports
feedback         user thumbs up/down on answers
"""

from __future__ import annotations

import contextvars
import json
import logging
import sqlite3
import statistics
import threading
import time
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from src.settings import get_settings

logger = logging.getLogger(__name__)

_current_trace: contextvars.ContextVar[str | None] = contextvars.ContextVar("trace_id", default=None)
_init_lock = threading.Lock()
_initialised: set[str] = set()
_config_cache: dict[str, Any] = {"at": 0.0, "values": {}}

_SCHEMA = """
CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts REAL NOT NULL,
    trace_id TEXT,
    kind TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'ok',
    duration_ms REAL,
    payload TEXT
);
CREATE INDEX IF NOT EXISTS idx_events_ts ON events (ts);
CREATE INDEX IF NOT EXISTS idx_events_kind ON events (kind);
CREATE INDEX IF NOT EXISTS idx_events_trace ON events (trace_id);
CREATE TABLE IF NOT EXISTS jobs (
    job_id TEXT PRIMARY KEY,
    kind TEXT,
    status TEXT,
    message TEXT,
    created_ts REAL,
    finished_ts REAL,
    result TEXT
);
CREATE TABLE IF NOT EXISTS ops_config (
    key TEXT PRIMARY KEY,
    value TEXT,
    updated_ts REAL
);
CREATE TABLE IF NOT EXISTS prompt_versions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL,
    body TEXT NOT NULL,
    created_ts REAL,
    active INTEGER DEFAULT 0
);
CREATE TABLE IF NOT EXISTS eval_runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts REAL,
    kind TEXT,
    report TEXT
);
CREATE TABLE IF NOT EXISTS feedback (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts REAL,
    rating INTEGER,
    question TEXT,
    conversation_id INTEGER
);
"""


def _db_path() -> Path:
    settings = get_settings()
    path = settings.activity_db_path
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def _connect() -> sqlite3.Connection:
    path = _db_path()
    conn = sqlite3.connect(path, timeout=5)
    conn.row_factory = sqlite3.Row
    key = str(path)
    if key not in _initialised:
        with _init_lock:
            if key not in _initialised:
                conn.execute("PRAGMA journal_mode=WAL")
                conn.executescript(_SCHEMA)
                conn.commit()
                _initialised.add(key)
    return conn


# ---------------------------------------------------------------- tracing

def start_trace(trace_id: str | None = None) -> str:
    """Set (and return) the trace id for the current context."""

    trace_id = trace_id or uuid.uuid4().hex[:16]
    _current_trace.set(trace_id)
    return trace_id


def current_trace() -> str | None:
    return _current_trace.get()


@contextmanager
def span(kind: str, **payload: Any):
    """Time a block and emit one event for it (status=error on exception)."""

    started = time.perf_counter()
    try:
        yield
        emit(kind, duration_ms=(time.perf_counter() - started) * 1000, **payload)
    except Exception as exc:
        emit(kind, status="error", duration_ms=(time.perf_counter() - started) * 1000,
             error=str(exc)[:300], **payload)
        raise


# ---------------------------------------------------------------- writing

def emit(kind: str, status: str = "ok", duration_ms: float | None = None,
         trace_id: str | None = None, **payload: Any) -> None:
    """Append one event. Never raises."""

    try:
        with _connect() as conn:
            conn.execute(
                "INSERT INTO events (ts, trace_id, kind, status, duration_ms, payload) VALUES (?,?,?,?,?,?)",
                (time.time(), trace_id or current_trace(), kind, status, duration_ms,
                 json.dumps(payload, ensure_ascii=False, default=str) if payload else None),
            )
    except Exception as exc:  # noqa: BLE001 - telemetry is fail-open by contract
        logger.debug("telemetry emit failed: %s", exc)


def record_job(job_id: str, kind: str, status: str, message: str = "",
               created_ts: float | None = None, result: dict | None = None) -> None:
    """Persist (upsert) a job's lifecycle so history survives restarts."""

    try:
        with _connect() as conn:
            conn.execute(
                """INSERT INTO jobs (job_id, kind, status, message, created_ts, finished_ts, result)
                   VALUES (?,?,?,?,?,?,?)
                   ON CONFLICT(job_id) DO UPDATE SET status=excluded.status, message=excluded.message,
                   finished_ts=excluded.finished_ts, result=excluded.result""",
                (job_id, kind, status, message, created_ts or time.time(),
                 time.time() if status in {"complete", "failed", "cancelled"} else None,
                 json.dumps(result, ensure_ascii=False, default=str)[:20000] if result else None),
            )
    except Exception as exc:  # noqa: BLE001
        logger.debug("telemetry record_job failed: %s", exc)


def add_feedback(rating: int, question: str, conversation_id: int | None) -> None:
    try:
        with _connect() as conn:
            conn.execute("INSERT INTO feedback (ts, rating, question, conversation_id) VALUES (?,?,?,?)",
                         (time.time(), 1 if rating > 0 else -1, question[:500], conversation_id))
        emit("feedback.recorded", rating=rating)
    except Exception as exc:  # noqa: BLE001
        logger.debug("telemetry feedback failed: %s", exc)


def add_eval_run(kind: str, report: dict) -> None:
    try:
        with _connect() as conn:
            conn.execute("INSERT INTO eval_runs (ts, kind, report) VALUES (?,?,?)",
                         (time.time(), kind, json.dumps(report, ensure_ascii=False, default=str)))
    except Exception as exc:  # noqa: BLE001
        logger.debug("telemetry eval run failed: %s", exc)


# ---------------------------------------------------------------- reading

def _rows(query: str, params: tuple = ()) -> list[dict]:
    try:
        with _connect() as conn:
            return [dict(row) for row in conn.execute(query, params).fetchall()]
    except Exception as exc:  # noqa: BLE001
        logger.debug("telemetry query failed: %s", exc)
        return []


def events(since: float = 0, kind: str | None = None, status: str | None = None,
           trace_id: str | None = None, after_id: int = 0, limit: int = 200) -> list[dict]:
    query = "SELECT * FROM events WHERE ts >= ? AND id > ?"
    params: list[Any] = [since, after_id]
    if kind:
        query += " AND kind LIKE ?"
        params.append(kind)
    if status:
        query += " AND status = ?"
        params.append(status)
    if trace_id:
        query += " AND trace_id = ?"
        params.append(trace_id)
    query += " ORDER BY id DESC LIMIT ?"
    params.append(max(1, min(limit, 1000)))
    rows = _rows(query, tuple(params))
    for row in rows:
        row["payload"] = json.loads(row["payload"]) if row.get("payload") else {}
    return rows


def counts_by_kind(since: float = 0) -> dict[str, int]:
    return {r["kind"]: r["n"] for r in _rows(
        "SELECT kind, COUNT(*) AS n FROM events WHERE ts >= ? GROUP BY kind", (since,))}


def error_rate(since: float) -> dict[str, int]:
    rows = _rows("SELECT status, COUNT(*) AS n FROM events WHERE ts >= ? GROUP BY status", (since,))
    out = {"ok": 0, "error": 0}
    for row in rows:
        out[row["status"]] = out.get(row["status"], 0) + row["n"]
    return out


def latency_stats(kind: str, since: float = 0) -> dict[str, float | int]:
    values = [r["duration_ms"] for r in _rows(
        "SELECT duration_ms FROM events WHERE kind = ? AND ts >= ? AND duration_ms IS NOT NULL "
        "ORDER BY ts DESC LIMIT 2000", (kind, since))]
    if not values:
        return {"count": 0, "p50": 0, "p95": 0, "avg": 0}
    values.sort()
    return {
        "count": len(values),
        "p50": round(values[len(values) // 2], 1),
        "p95": round(values[min(len(values) - 1, int(len(values) * 0.95))], 1),
        "avg": round(statistics.mean(values), 1),
    }


def daily_counts(kind: str, days: int = 14) -> list[dict]:
    since = time.time() - days * 86400
    return _rows(
        "SELECT date(ts, 'unixepoch') AS day, COUNT(*) AS n FROM events "
        "WHERE kind = ? AND ts >= ? GROUP BY day ORDER BY day", (kind, since))


def error_groups(since: float = 0, limit: int = 25) -> list[dict]:
    rows = _rows(
        "SELECT kind, payload, COUNT(*) AS n, MAX(ts) AS last_ts FROM events "
        "WHERE status = 'error' AND ts >= ? GROUP BY kind, substr(payload, 1, 120) "
        "ORDER BY n DESC LIMIT ?", (since, limit))
    for row in rows:
        payload = json.loads(row["payload"]) if row.get("payload") else {}
        row["error"] = str(payload.get("error") or payload.get("message") or "")[:160]
        row.pop("payload", None)
    return rows


def jobs_history(limit: int = 50) -> list[dict]:
    rows = _rows("SELECT * FROM jobs ORDER BY created_ts DESC LIMIT ?", (limit,))
    for row in rows:
        row["result"] = json.loads(row["result"]) if row.get("result") else None
    return rows


def feedback_summary() -> dict[str, Any]:
    rows = _rows("SELECT rating, COUNT(*) AS n FROM feedback GROUP BY rating")
    up = sum(r["n"] for r in rows if r["rating"] > 0)
    down = sum(r["n"] for r in rows if r["rating"] < 0)
    recent = _rows("SELECT ts, rating, question FROM feedback ORDER BY id DESC LIMIT 20")
    return {"up": up, "down": down, "recent": recent}


def eval_history(limit: int = 30) -> list[dict]:
    rows = _rows("SELECT * FROM eval_runs ORDER BY id DESC LIMIT ?", (limit,))
    for row in rows:
        row["report"] = json.loads(row["report"]) if row.get("report") else {}
    return rows


# ------------------------------------------------------------- ops config

def config_all() -> dict[str, str]:
    return {r["key"]: r["value"] for r in _rows("SELECT key, value FROM ops_config")}


def config_get(key: str, default: Any = None) -> Any:
    """Read a runtime override with a short cache so hot paths stay cheap."""

    now = time.time()
    if now - _config_cache["at"] > 5:
        _config_cache["values"] = config_all()
        _config_cache["at"] = now
    return _config_cache["values"].get(key, default)


def config_set(key: str, value: str | None) -> None:
    try:
        with _connect() as conn:
            if value is None or value == "":
                conn.execute("DELETE FROM ops_config WHERE key = ?", (key,))
            else:
                conn.execute(
                    "INSERT INTO ops_config (key, value, updated_ts) VALUES (?,?,?) "
                    "ON CONFLICT(key) DO UPDATE SET value=excluded.value, updated_ts=excluded.updated_ts",
                    (key, str(value), time.time()))
        _config_cache["at"] = 0.0
    except Exception as exc:  # noqa: BLE001
        logger.debug("telemetry config_set failed: %s", exc)


def config_flag(key: str, default: bool) -> bool:
    value = config_get(key)
    if value is None:
        return default
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


# --------------------------------------------------------- prompt versions

def prompt_versions(name: str = "generation") -> list[dict]:
    return _rows("SELECT id, name, created_ts, active, body FROM prompt_versions WHERE name = ? ORDER BY id DESC", (name,))


def prompt_active(name: str = "generation") -> dict | None:
    rows = _rows("SELECT id, body FROM prompt_versions WHERE name = ? AND active = 1 ORDER BY id DESC LIMIT 1", (name,))
    return rows[0] if rows else None


def prompt_create(name: str, body: str, activate: bool = False) -> int:
    try:
        with _connect() as conn:
            cursor = conn.execute(
                "INSERT INTO prompt_versions (name, body, created_ts, active) VALUES (?,?,?,0)",
                (name, body, time.time()))
            version_id = int(cursor.lastrowid)
            if activate:
                conn.execute("UPDATE prompt_versions SET active = 0 WHERE name = ?", (name,))
                conn.execute("UPDATE prompt_versions SET active = 1 WHERE id = ?", (version_id,))
        return version_id
    except Exception as exc:  # noqa: BLE001
        logger.debug("telemetry prompt_create failed: %s", exc)
        return -1


def prompt_activate(version_id: int) -> bool:
    try:
        with _connect() as conn:
            row = conn.execute("SELECT name FROM prompt_versions WHERE id = ?", (version_id,)).fetchone()
            if not row:
                return False
            conn.execute("UPDATE prompt_versions SET active = 0 WHERE name = ?", (row["name"],))
            conn.execute("UPDATE prompt_versions SET active = 1 WHERE id = ?", (version_id,))
        return True
    except Exception as exc:  # noqa: BLE001
        logger.debug("telemetry prompt_activate failed: %s", exc)
        return False
