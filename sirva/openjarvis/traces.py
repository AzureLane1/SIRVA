"""OpenJarvis Trace & Intelligence-Per-Watt Telemetry Store for SIRVA.

Adapted from Stanford OpenJarvis ``traces/store.py`` & ``telemetry/`` (Apache-2.0).
Logs every SIRVA turn into ``~/.sirva/openjarvis_traces.db`` with latency, estimated
tokens/sec, engine provenance (``gemini_cloud`` / ``openjarvis_server`` / ``ollama`` /
``local_router``), tool step count, and estimated energy (Joules) for self-improvement.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import time
import uuid
from pathlib import Path
from typing import Any

from sirva.config import APP_DATA_DIR

DEFAULT_TRACES_DB = APP_DATA_DIR / "openjarvis_traces.db"

# Rough average power draw estimates (Watts) for Intelligence-Per-Watt tracking
_ENGINE_WATTS: dict[str, float] = {
    "local_router": 4.0,
    "ollama": 28.0,
    "openjarvis_server": 26.0,
    "gemini_cloud": 8.0,
    "openjarvis_agent": 12.0,
}


class OpenJarvisTraceStore:
    """SQLite-backed trace & efficiency telemetry store compatible with OpenJarvis schemas."""

    def __init__(self, db_path: Path | None = None) -> None:
        self.db_path = Path(db_path) if db_path is not None else DEFAULT_TRACES_DB
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=8.0)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._lock, self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS traces (
                    id                     INTEGER PRIMARY KEY AUTOINCREMENT,
                    trace_id               TEXT    NOT NULL UNIQUE,
                    query                  TEXT    NOT NULL DEFAULT '',
                    agent                  TEXT    NOT NULL DEFAULT 'sirva',
                    model                  TEXT    NOT NULL DEFAULT '',
                    engine                 TEXT    NOT NULL DEFAULT '',
                    result                 TEXT    NOT NULL DEFAULT '',
                    outcome                TEXT    NOT NULL DEFAULT 'ok',
                    started_at             REAL    NOT NULL DEFAULT 0.0,
                    ended_at               REAL    NOT NULL DEFAULT 0.0,
                    total_tokens           INTEGER NOT NULL DEFAULT 0,
                    total_latency_seconds  REAL    NOT NULL DEFAULT 0.0,
                    energy_joules          REAL    NOT NULL DEFAULT 0.0,
                    tool_count             INTEGER NOT NULL DEFAULT 0,
                    metadata               TEXT    NOT NULL DEFAULT '{}'
                );
                CREATE INDEX IF NOT EXISTS idx_traces_ended ON traces(ended_at DESC);
                """
            )

    def record_trace(
        self,
        *,
        query: str,
        result: str,
        engine: str,
        model: str = "",
        agent: str = "sirva",
        latency_seconds: float = 0.0,
        tool_count: int = 0,
        outcome: str = "ok",
        metadata: dict[str, Any] | None = None,
    ) -> str:
        """Persist one interaction trace and return its trace_id."""
        trace_id = uuid.uuid4().hex[:16]
        ended = time.time()
        lat = max(0.001, float(latency_seconds))
        started = ended - lat
        est_tokens = max(1, int((len((query or "").split()) + len((result or "").split())) * 1.35))
        watts = _ENGINE_WATTS.get(engine, 10.0)
        energy_j = round(watts * lat, 3)

        try:
            with self._lock, self._connect() as conn:
                conn.execute(
                    """
                    INSERT INTO traces (
                        trace_id, query, agent, model, engine, result, outcome,
                        started_at, ended_at, total_tokens, total_latency_seconds,
                        energy_joules, tool_count, metadata
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        trace_id,
                        (query or "")[:2000],
                        agent,
                        model,
                        engine,
                        (result or "")[:4000],
                        outcome,
                        started,
                        ended,
                        est_tokens,
                        round(lat, 4),
                        energy_j,
                        int(tool_count),
                        json.dumps(metadata or {}, ensure_ascii=False),
                    ),
                )
        except Exception:
            pass
        return trace_id

    def summary(self) -> dict[str, Any]:
        """Return aggregate OpenJarvis Intelligence-Per-Watt & local/cloud routing metrics."""
        with self._lock, self._connect() as conn:
            row = conn.execute(
                """
                SELECT
                    COUNT(*) AS total,
                    SUM(CASE WHEN engine IN ('local_router', 'ollama', 'openjarvis_server') THEN 1 ELSE 0 END) AS local_turns,
                    AVG(total_latency_seconds) AS avg_latency,
                    SUM(total_tokens) AS total_tokens,
                    SUM(energy_joules) AS total_joules
                FROM traces
                """
            ).fetchone()
            total = int(row["total"] or 0)
            local_turns = int(row["local_turns"] or 0)
            avg_lat = round(float(row["avg_latency"] or 0.0), 3)
            tot_tokens = int(row["total_tokens"] or 0)
            tot_joules = round(float(row["total_joules"] or 0.0), 2)
            local_pct = round((local_turns / float(total)) * 100.0, 1) if total > 0 else 0.0
            tok_per_joule = round(tot_tokens / tot_joules, 2) if tot_joules > 0 else 0.0
            return {
                "total_traces": total,
                "local_turns": local_turns,
                "local_ratio_pct": local_pct,
                "avg_latency_sec": avg_lat,
                "total_tokens": tot_tokens,
                "total_energy_joules": tot_joules,
                "tokens_per_joule": tok_per_joule,
                "db_path": str(self.db_path),
            }

    def recent_traces(self, limit: int = 15) -> list[dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                """
                SELECT trace_id, query, agent, model, engine, outcome,
                       total_latency_seconds, total_tokens, energy_joules, ended_at
                FROM traces
                ORDER BY ended_at DESC
                LIMIT ?
                """,
                (max(1, int(limit)),),
            ).fetchall()
            return [dict(r) for r in rows]
