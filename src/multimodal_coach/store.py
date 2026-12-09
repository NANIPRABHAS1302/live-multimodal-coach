"""Lazy-initialized SQLite store for coaching sessions, trajectories, and latency telemetry."""

from __future__ import annotations

import json
import math
import sqlite3
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from multimodal_coach.analyzer import SessionContext
from multimodal_coach.config import CoachingMode, get_mode_profile
from multimodal_coach.models import (
    AnalysisResult,
    FeedbackEventRecord,
    LatencyStats,
    Nudge,
    RubricScores,
    RubricTrajectoryPoint,
    SessionDetail,
    SessionSummary,
)


def _iso_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _parse_iso(value: str) -> datetime:
    dt = datetime.fromisoformat(value)
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt


def compute_percentile(sorted_values: list[float], percentile: float) -> float:
    """Compute linear-interpolated percentile on an already-sorted non-empty list."""
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return round(sorted_values[0], 2)
    rank = (percentile / 100.0) * (len(sorted_values) - 1)
    low = int(math.floor(rank))
    high = int(math.ceil(rank))
    if low == high:
        return round(sorted_values[low], 2)
    weight = rank - low
    return round(sorted_values[low] + (sorted_values[high] - sorted_values[low]) * weight, 2)


def build_latency_stats(latencies: list[float], target_budget_ms: int) -> LatencyStats:
    """Aggregate p50, p95, average, and within-budget percentage from raw latency samples."""
    if not latencies:
        return LatencyStats(
            count=0,
            avg_ms=0.0,
            p50_ms=0.0,
            p95_ms=0.0,
            within_budget_pct=100.0,
            target_budget_ms=target_budget_ms,
        )
    ordered = sorted(latencies)
    within = sum(1 for val in ordered if val <= target_budget_ms)
    return LatencyStats(
        count=len(ordered),
        avg_ms=round(sum(ordered) / len(ordered), 2),
        p50_ms=compute_percentile(ordered, 50.0),
        p95_ms=compute_percentile(ordered, 95.0),
        within_budget_pct=round((within / len(ordered)) * 100.0, 1),
        target_budget_ms=target_budget_ms,
    )


class SessionStore:
    """Thread-safe, lazy-initialized SQLite repository for Live Multimodal Coach."""

    def __init__(self, db_path: Path | str, target_latency_ms: int = 250) -> None:
        self.db_path = str(db_path)
        self.target_latency_ms = target_latency_ms
        self._lock = threading.RLock()
        self._conn: sqlite3.Connection | None = None
        self._initialized = False

    @property
    def is_initialized(self) -> bool:
        return self._initialized

    def _ensure_initialized(self) -> sqlite3.Connection:
        with self._lock:
            if self._initialized and self._conn is not None:
                return self._conn

            if self.db_path != ":memory:":
                path_obj = Path(self.db_path)
                path_obj.parent.mkdir(parents=True, exist_ok=True)

            conn = sqlite3.connect(self.db_path, check_same_thread=False)
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA foreign_keys = ON;")
            if self.db_path != ":memory:":
                conn.execute("PRAGMA journal_mode = WAL;")

            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS sessions (
                    id TEXT PRIMARY KEY,
                    mode TEXT NOT NULL,
                    prompt TEXT NOT NULL,
                    provider TEXT NOT NULL,
                    latest_rubric_json TEXT NOT NULL,
                    context_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    seq INTEGER NOT NULL,
                    event_type TEXT NOT NULL,
                    content_preview TEXT NOT NULL,
                    rubric_json TEXT NOT NULL,
                    nudges_json TEXT NOT NULL,
                    metrics_json TEXT NOT NULL,
                    latency_ms REAL NOT NULL,
                    provider TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (session_id) REFERENCES sessions(id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_events_session_seq
                    ON events(session_id, seq);
                """
            )
            conn.commit()
            self._conn = conn
            self._initialized = True
            return conn

    def close(self) -> None:
        """Close the underlying SQLite connection cleanly."""
        with self._lock:
            if self._conn is not None:
                self._conn.close()
                self._conn = None
                self._initialized = False

    def create_session(
        self,
        *,
        mode: CoachingMode,
        prompt: str | None = None,
        provider: str = "local",
    ) -> SessionSummary:
        conn = self._ensure_initialized()
        profile = get_mode_profile(mode)
        resolved_prompt = (prompt or "").strip() or profile.default_prompt
        session_id = uuid.uuid4().hex[:12]
        now = _iso_now()
        rubric = RubricScores()
        context = SessionContext()

        with self._lock:
            conn.execute(
                """
                INSERT INTO sessions (id, mode, prompt, provider, latest_rubric_json, context_json, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    session_id,
                    mode.value,
                    resolved_prompt,
                    provider,
                    rubric.model_dump_json(),
                    context.model_dump_json(),
                    now,
                    now,
                ),
            )
            conn.commit()

        ts = _parse_iso(now)
        return SessionSummary(
            session_id=session_id,
            mode=mode,
            prompt=resolved_prompt,
            provider=provider,
            event_count=0,
            latest_rubric=rubric,
            latency_stats=build_latency_stats([], self.target_latency_ms),
            created_at=ts,
            updated_at=ts,
        )

    def get_session_state(self, session_id: str) -> tuple[CoachingMode, str, SessionContext] | None:
        """Load minimal mutable context needed to process an incoming turn."""
        conn = self._ensure_initialized()
        with self._lock:
            row = conn.execute(
                "SELECT mode, prompt, context_json FROM sessions WHERE id = ?",
                (session_id,),
            ).fetchone()
        if row is None:
            return None
        return (
            CoachingMode(row["mode"]),
            str(row["prompt"]),
            SessionContext.model_validate_json(row["context_json"]),
        )

    def record_analysis(
        self,
        *,
        session_id: str,
        result: AnalysisResult,
        context: SessionContext,
        content_preview: str,
    ) -> LatencyStats:
        """Persist a turn's feedback event, updated rubric, and mutated session context."""
        conn = self._ensure_initialized()
        now = result.created_at.isoformat()
        with self._lock:
            seq_row = conn.execute(
                "SELECT COALESCE(MAX(seq), 0) AS max_seq FROM events WHERE session_id = ?",
                (session_id,),
            ).fetchone()
            next_seq = int(seq_row["max_seq"]) + 1

            conn.execute(
                """
                INSERT INTO events (
                    session_id, seq, event_type, content_preview,
                    rubric_json, nudges_json, metrics_json, latency_ms, provider, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    session_id,
                    next_seq,
                    result.event_type,
                    content_preview[:240],
                    result.rubric.model_dump_json(),
                    json.dumps([n.model_dump() for n in result.nudges]),
                    json.dumps(result.metrics),
                    result.latency_ms,
                    result.provider,
                    now,
                ),
            )
            conn.execute(
                """
                UPDATE sessions
                SET latest_rubric_json = ?, context_json = ?, updated_at = ?, provider = ?
                WHERE id = ?
                """,
                (
                    result.rubric.model_dump_json(),
                    context.model_dump_json(),
                    now,
                    result.provider,
                    session_id,
                ),
            )
            latency_rows = conn.execute(
                "SELECT latency_ms FROM events WHERE session_id = ?",
                (session_id,),
            ).fetchall()
            conn.commit()

        latencies = [float(r["latency_ms"]) for r in latency_rows]
        return build_latency_stats(latencies, self.target_latency_ms)

    def list_sessions(self, limit: int = 50) -> list[SessionSummary]:
        conn = self._ensure_initialized()
        with self._lock:
            rows = conn.execute(
                """
                SELECT id, mode, prompt, provider, latest_rubric_json, created_at, updated_at
                FROM sessions
                ORDER BY updated_at DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()

            summaries: list[SessionSummary] = []
            for row in rows:
                lat_rows = conn.execute(
                    "SELECT latency_ms FROM events WHERE session_id = ?",
                    (row["id"],),
                ).fetchall()
                latencies = [float(r["latency_ms"]) for r in lat_rows]
                summaries.append(
                    SessionSummary(
                        session_id=row["id"],
                        mode=CoachingMode(row["mode"]),
                        prompt=row["prompt"],
                        provider=row["provider"],
                        event_count=len(latencies),
                        latest_rubric=RubricScores.model_validate_json(row["latest_rubric_json"]),
                        latency_stats=build_latency_stats(latencies, self.target_latency_ms),
                        created_at=_parse_iso(row["created_at"]),
                        updated_at=_parse_iso(row["updated_at"]),
                    )
                )
            return summaries

    def get_session(self, session_id: str) -> SessionDetail | None:
        conn = self._ensure_initialized()
        with self._lock:
            row = conn.execute(
                """
                SELECT id, mode, prompt, provider, latest_rubric_json, context_json, created_at, updated_at
                FROM sessions
                WHERE id = ?
                """,
                (session_id,),
            ).fetchone()
            if row is None:
                return None

            event_rows = conn.execute(
                """
                SELECT id, session_id, seq, event_type, content_preview,
                       rubric_json, nudges_json, metrics_json, latency_ms, provider, created_at
                FROM events
                WHERE session_id = ?
                ORDER BY seq ASC
                """,
                (session_id,),
            ).fetchall()

        context = SessionContext.model_validate_json(row["context_json"])
        timeline: list[FeedbackEventRecord] = []
        trajectory: list[RubricTrajectoryPoint] = []
        latencies: list[float] = []

        for ev in event_rows:
            ev_rubric = RubricScores.model_validate_json(ev["rubric_json"])
            ev_nudges = [Nudge.model_validate(item) for item in json.loads(ev["nudges_json"])]
            ev_metrics: dict[str, Any] = json.loads(ev["metrics_json"])
            ev_dt = _parse_iso(ev["created_at"])
            ev_lat = float(ev["latency_ms"])
            latencies.append(ev_lat)

            timeline.append(
                FeedbackEventRecord(
                    id=int(ev["id"]),
                    session_id=str(ev["session_id"]),
                    seq=int(ev["seq"]),
                    event_type=str(ev["event_type"]),
                    content_preview=str(ev["content_preview"]),
                    rubric=ev_rubric,
                    nudges=ev_nudges,
                    metrics=ev_metrics,
                    latency_ms=ev_lat,
                    provider=str(ev["provider"]),
                    created_at=ev_dt,
                )
            )
            trajectory.append(
                RubricTrajectoryPoint(
                    seq=int(ev["seq"]),
                    event_type=str(ev["event_type"]),
                    rubric=ev_rubric,
                    latency_ms=ev_lat,
                    created_at=ev_dt,
                )
            )

        return SessionDetail(
            session_id=row["id"],
            mode=CoachingMode(row["mode"]),
            prompt=row["prompt"],
            provider=row["provider"],
            event_count=len(timeline),
            latest_rubric=RubricScores.model_validate_json(row["latest_rubric_json"]),
            latency_stats=build_latency_stats(latencies, self.target_latency_ms),
            created_at=_parse_iso(row["created_at"]),
            updated_at=_parse_iso(row["updated_at"]),
            transcript=context.full_transcript(),
            latest_code=context.latest_code,
            frame_count=context.frame_count,
            rubric_trajectory=trajectory,
            feedback_timeline=timeline,
        )
