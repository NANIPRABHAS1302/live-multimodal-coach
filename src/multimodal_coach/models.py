"""Pydantic v2 domain models for coaching sessions, telemetry, and WebSocket streams."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel, Field

from multimodal_coach.config import CoachingMode


def utc_now() -> datetime:
    """Return a timezone-aware UTC timestamp."""
    return datetime.now(timezone.utc)


class RubricScores(BaseModel):
    """Real-time interview coaching rubric scores (0-100)."""

    clarity: float = Field(default=65.0, ge=0.0, le=100.0)
    technical_depth: float = Field(default=55.0, ge=0.0, le=100.0)
    structure: float = Field(default=55.0, ge=0.0, le=100.0)
    visual_alignment: float = Field(default=50.0, ge=0.0, le=100.0)
    overall: float = Field(default=56.0, ge=0.0, le=100.0)


class Nudge(BaseModel):
    """Concise, actionable real-time coaching feedback item."""

    category: Literal[
        "clarity",
        "technical_depth",
        "structure",
        "visual_alignment",
        "pacing",
        "code",
        "complexity",
    ]
    severity: Literal["positive", "info", "warning"]
    message: str
    metric: str | None = None


class LatencyStats(BaseModel):
    """Aggregated server-side processing latency telemetry."""

    count: int = 0
    avg_ms: float = 0.0
    p50_ms: float = 0.0
    p95_ms: float = 0.0
    within_budget_pct: float = 100.0
    target_budget_ms: int = 250


class SessionCreateRequest(BaseModel):
    """Request body for POST /api/sessions."""

    mode: CoachingMode = CoachingMode.SYSTEM_DESIGN
    prompt: str | None = Field(default=None, max_length=2000)


class AnalyzeRequest(BaseModel):
    """Request body for REST fallback POST /api/sessions/{session_id}/analyze."""

    transcript: str | None = Field(default=None, max_length=20000)
    code: str | None = Field(default=None, max_length=50000)
    language: str | None = Field(default="python", max_length=50)
    frame_base64: str | None = Field(default=None, max_length=10_000_000)
    duration_sec: float | None = Field(default=None, gt=0.0, le=3600.0)


class AnalysisResult(BaseModel):
    """Structured real-time coaching response returned via REST or WebSocket."""

    session_id: str
    event_type: Literal["transcript", "code", "frame", "multimodal"]
    rubric: RubricScores
    nudges: list[Nudge] = Field(default_factory=list)
    metrics: dict[str, Any] = Field(default_factory=dict)
    latency_ms: float = Field(ge=0.0)
    within_budget: bool = True
    provider: str = "local"
    created_at: datetime = Field(default_factory=utc_now)


class FeedbackEventRecord(BaseModel):
    """Persisted turn-by-turn feedback event in a session timeline."""

    id: int
    session_id: str
    seq: int
    event_type: str
    content_preview: str
    rubric: RubricScores
    nudges: list[Nudge]
    metrics: dict[str, Any]
    latency_ms: float
    provider: str
    created_at: datetime


class RubricTrajectoryPoint(BaseModel):
    """Single point on a session's rubric score progression curve."""

    seq: int
    event_type: str
    rubric: RubricScores
    latency_ms: float
    created_at: datetime


class SessionSummary(BaseModel):
    """Compact session representation returned by list and create endpoints."""

    session_id: str
    mode: CoachingMode
    prompt: str
    provider: str
    event_count: int = 0
    latest_rubric: RubricScores = Field(default_factory=RubricScores)
    latency_stats: LatencyStats = Field(default_factory=LatencyStats)
    created_at: datetime
    updated_at: datetime


class SessionDetail(SessionSummary):
    """Full session state including transcript, rubric trajectory, and feedback timeline."""

    transcript: str = ""
    latest_code: str = ""
    frame_count: int = 0
    rubric_trajectory: list[RubricTrajectoryPoint] = Field(default_factory=list)
    feedback_timeline: list[FeedbackEventRecord] = Field(default_factory=list)


class WSInboundMessage(BaseModel):
    """Inbound JSON frame schema for WS /ws/coach/{session_id}."""

    type: Literal["transcript", "frame", "code", "ping"]
    payload: Any = None
