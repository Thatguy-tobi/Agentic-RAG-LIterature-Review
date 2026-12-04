"""Tests for the Control Center telemetry core (isolated temp database)."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path


class TelemetryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        # Point every data folder the activity log could touch at a temp folder,
        # so the tests never write into the real local_data/ databases.
        os.environ["CHROMA_DIR"] = str(Path(cls._tmp.name) / "chroma")
        os.environ["APP_STATE_DIR"] = str(Path(cls._tmp.name) / "app_state")
        from src.settings import get_settings

        get_settings.cache_clear()
        from src.monitoring import activity_log as telemetry

        cls.telemetry = telemetry

    @classmethod
    def tearDownClass(cls):
        os.environ.pop("CHROMA_DIR", None)
        os.environ.pop("APP_STATE_DIR", None)
        from src.settings import get_settings

        get_settings.cache_clear()
        try:
            cls._tmp.cleanup()
        except (PermissionError, OSError):
            pass  # Windows may hold the WAL file briefly

    def test_uses_temp_database(self):
        db = self.telemetry._db_path().resolve()
        self.assertTrue(str(db).startswith(str(Path(self._tmp.name).resolve())), db)

    def test_emit_and_query(self):
        t = self.telemetry
        t.emit("test.kind", foo="bar", n=3)
        rows = t.events(kind="test.kind", limit=5)
        self.assertTrue(rows)
        self.assertEqual(rows[0]["payload"]["foo"], "bar")
        self.assertEqual(rows[0]["status"], "ok")

    def test_trace_groups_events(self):
        t = self.telemetry
        trace_id = t.start_trace()
        t.emit("test.a")
        t.emit("test.b")
        grouped = t.events(trace_id=trace_id, limit=10)
        self.assertEqual({row["kind"] for row in grouped}, {"test.a", "test.b"})

    def test_latency_stats(self):
        t = self.telemetry
        for ms in (100, 200, 300, 400):
            t.emit("test.latency", duration_ms=ms)
        stats = t.latency_stats("test.latency")
        self.assertEqual(stats["count"], 4)
        self.assertGreaterEqual(stats["p95"], stats["p50"])

    def test_config_roundtrip_and_flag(self):
        t = self.telemetry
        t.config_set("enable_reranker", "false")
        self.assertFalse(t.config_flag("enable_reranker", True))
        t.config_set("enable_reranker", None)  # clear -> fall back to default
        self.assertTrue(t.config_flag("enable_reranker", True))

    def test_prompt_versioning(self):
        t = self.telemetry
        version = t.prompt_create("generation", "Test prompt body with placeholders.", activate=True)
        self.assertGreater(version, 0)
        active = t.prompt_active("generation")
        self.assertEqual(active["id"], version)
        second = t.prompt_create("generation", "Another version, not active.")
        self.assertEqual(t.prompt_active("generation")["id"], version)
        t.prompt_activate(second)
        self.assertEqual(t.prompt_active("generation")["id"], second)

    def test_job_history_and_feedback(self):
        t = self.telemetry
        t.record_job("job-1", "research", "running", message="test")
        t.record_job("job-1", "research", "complete", message="done")
        history = t.jobs_history()
        self.assertEqual(history[0]["job_id"], "job-1")
        self.assertEqual(history[0]["status"], "complete")
        t.add_feedback(1, "was this good?", None)
        t.add_feedback(-1, "was this bad?", None)
        summary = t.feedback_summary()
        self.assertGreaterEqual(summary["up"], 1)
        self.assertGreaterEqual(summary["down"], 1)

    def test_error_groups(self):
        t = self.telemetry
        t.emit("test.fail", status="error", error="boom")
        groups = t.error_groups()
        self.assertTrue(any(g["kind"] == "test.fail" for g in groups))

    def test_fail_open(self):
        # emit must never raise, even with unserialisable payloads.
        self.telemetry.emit("test.weird", obj=object())


if __name__ == "__main__":
    unittest.main()
