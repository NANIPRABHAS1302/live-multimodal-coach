"""Unit tests for lazy SQLite SessionStore persistence and latency telemetry."""

from __future__ import annotations

from pathlib import Path

from multimodal_coach.analyzer import LocalHeuristicCoach
from multimodal_coach.config import CoachingMode
from multimodal_coach.store import SessionStore, build_latency_stats, compute_percentile
from tests.conftest import make_png_base64


def test_store_lazy_initialization(temp_db_path: Path) -> None:
    store = SessionStore(db_path=temp_db_path, target_latency_ms=250)
    assert store.is_initialized is False
    assert temp_db_path.exists() is False

    session = store.create_session(mode=CoachingMode.SYSTEM_DESIGN)
    assert store.is_initialized is True
    assert temp_db_path.exists() is True
    assert session.mode == CoachingMode.SYSTEM_DESIGN
    store.close()


def test_store_session_crud_and_not_found(temp_db_path: Path) -> None:
    store = SessionStore(db_path=temp_db_path)
    try:
        s1 = store.create_session(mode=CoachingMode.DSA_CODING, prompt="Custom DSA prompt")
        s2 = store.create_session(mode=CoachingMode.BEHAVIORAL)

        listed = store.list_sessions()
        assert len(listed) == 2
        ids = {item.session_id for item in listed}
        assert ids == {s1.session_id, s2.session_id}

        detail = store.get_session(s1.session_id)
        assert detail is not None
        assert detail.prompt == "Custom DSA prompt"
        assert detail.event_count == 0
        assert store.get_session("does-not-exist") is None
    finally:
        store.close()


def test_store_persists_trajectory_transcript_and_reopens_cleanly(temp_db_path: Path) -> None:
    coach = LocalHeuristicCoach()
    store = SessionStore(db_path=temp_db_path, target_latency_ms=250)
    created = store.create_session(mode=CoachingMode.SYSTEM_DESIGN)
    sid = created.session_id

    state = store.get_session_state(sid)
    assert state is not None
    mode, prompt, ctx = state

    r1 = coach.analyze_sync(
        session_id=sid,
        mode=mode,
        prompt=prompt,
        context=ctx,
        transcript="First we deploy an API gateway with rate limiting and Redis caching.",
        duration_sec=5.0,
    )
    stats1 = store.record_analysis(session_id=sid, result=r1, context=ctx, content_preview="turn 1")
    assert stats1.count == 1

    r2 = coach.analyze_sync(
        session_id=sid,
        mode=mode,
        prompt=prompt,
        context=ctx,
        frame_base64=make_png_base64(draw_boxes=[(10, 10, 120, 100, (220, 38, 38))]),
    )
    stats2 = store.record_analysis(session_id=sid, result=r2, context=ctx, content_preview="frame 1")
    assert stats2.count == 2
    store.close()

    # Reopen from disk and confirm everything persisted
    reopened = SessionStore(db_path=temp_db_path, target_latency_ms=250)
    try:
        detail = reopened.get_session(sid)
        assert detail is not None
        assert detail.event_count == 2
        assert detail.frame_count == 1
        assert "Redis caching" in detail.transcript
        assert [pt.seq for pt in detail.rubric_trajectory] == [1, 2]
        assert len(detail.feedback_timeline) == 2
        assert detail.latency_stats.p50_ms >= 0.0
        assert detail.latency_stats.p95_ms >= detail.latency_stats.p50_ms
    finally:
        reopened.close()


def test_percentile_and_latency_stats_calculation() -> None:
    samples = [10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0, 90.0, 300.0]
    assert compute_percentile(sorted(samples), 50.0) == 55.0
    assert compute_percentile(sorted(samples), 95.0) == 205.5

    stats = build_latency_stats(samples, target_budget_ms=250)
    assert stats.count == 10
    assert stats.p50_ms == 55.0
    assert stats.p95_ms == 205.5
    assert stats.within_budget_pct == 90.0
