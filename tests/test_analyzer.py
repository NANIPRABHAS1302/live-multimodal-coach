"""Unit tests for configuration and the Multimodal Coaching Engine."""

from __future__ import annotations

import asyncio

import pytest

from multimodal_coach.analyzer import (
    GeminiMultimodalCoach,
    LocalHeuristicCoach,
    SessionContext,
    analyze_code_snippet,
    analyze_image_frame,
    create_coach_engine,
)
from multimodal_coach.config import CoachingMode, CoachSettings, ProviderMode
from tests.conftest import make_png_base64


def test_config_defaults_and_env_provider_toggle(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("COACH_PROVIDER", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    cfg = CoachSettings.from_env()
    assert cfg.default_mode == CoachingMode.SYSTEM_DESIGN
    assert cfg.target_latency_ms == 250
    assert cfg.resolve_provider() == "local"

    monkeypatch.setenv("COACH_PROVIDER", "gemini")
    monkeypatch.setenv("GEMINI_API_KEY", "test-key-123")
    cfg_gemini = CoachSettings.from_env()
    assert cfg_gemini.provider == ProviderMode.GEMINI
    assert cfg_gemini.resolve_provider() == "gemini"
    engine = create_coach_engine(cfg_gemini)
    assert isinstance(engine, GeminiMultimodalCoach)


def test_system_design_technical_depth_scoring() -> None:
    coach = LocalHeuristicCoach()
    ctx = SessionContext()

    result = coach.analyze_sync(
        session_id="s1",
        mode=CoachingMode.SYSTEM_DESIGN,
        prompt="Design a real-time whiteboard",
        context=ctx,
        transcript=(
            "First let's clarify requirements for 10M users and sub-100ms latency. "
            "Our architecture uses an API gateway, load balancer, WebSocket servers, "
            "Redis Pub/Sub for fanout, CRDTs for eventual consistency, and consistent hashing "
            "for horizontal scaling with failover monitoring."
        ),
        duration_sec=18.0,
    )

    assert result.provider == "local"
    assert result.within_budget is True
    assert result.latency_ms < 250.0
    assert result.rubric.technical_depth >= 75.0
    assert result.rubric.structure >= 70.0
    assert len(result.metrics["transcript"]["tech_terms_found"]) >= 5


def test_dsa_complexity_detection_and_missing_warning() -> None:
    coach = LocalHeuristicCoach()
    ctx = SessionContext()

    # Turn 1: verbose explanation without mentioning Big-O
    r1 = coach.analyze_sync(
        session_id="s2",
        mode=CoachingMode.DSA_CODING,
        prompt="Implement LRU Cache",
        context=ctx,
        transcript=(
            "I will store keys inside a dictionary and keep track of recent items in a "
            "doubly linked list so we can evict the oldest entry when capacity fills up."
        ),
        duration_sec=12.0,
    )
    assert any(n.category == "complexity" and n.severity == "warning" for n in r1.nudges)

    # Turn 2: explicitly articulate Big-O complexity
    r2 = coach.analyze_sync(
        session_id="s2",
        mode=CoachingMode.DSA_CODING,
        prompt="Implement LRU Cache",
        context=ctx,
        transcript=(
            "Both get and put run in O(1) time complexity with O(n) space complexity "
            "for the hash map and linked list nodes."
        ),
        duration_sec=10.0,
    )
    assert any(n.category == "complexity" and n.severity == "positive" for n in r2.nudges)
    assert r2.rubric.technical_depth > r1.rubric.technical_depth
    assert len(ctx.complexity_mentions) >= 2


def test_behavioral_star_progression_and_quantified_impact() -> None:
    coach = LocalHeuristicCoach()
    ctx = SessionContext()

    r1 = coach.analyze_sync(
        session_id="s3",
        mode=CoachingMode.BEHAVIORAL,
        prompt="Tell me about a production outage",
        context=ctx,
        transcript="During a holiday traffic spike we faced a severe database outage on our team.",
        duration_sec=7.0,
    )
    assert "situation" in ctx.detected_star_stages
    assert any("STAR check" in n.message for n in r1.nudges)

    r2 = coach.analyze_sync(
        session_id="s3",
        mode=CoachingMode.BEHAVIORAL,
        prompt="Tell me about a production outage",
        context=ctx,
        transcript=(
            "My role was responsible for restoring service under strict SLA constraints. "
            "I led the rollback and implemented a circuit breaker with stakeholder alignment. "
            "As a result, we reduced p95 latency by 62% and cut recovery time to 45 seconds."
        ),
        duration_sec=19.0,
    )
    assert set(ctx.detected_star_stages) == {"situation", "task", "action", "result"}
    assert r2.rubric.structure >= 90.0
    assert len(ctx.quantified_metrics) >= 2


def test_filler_word_ratio_penalizes_clarity() -> None:
    coach = LocalHeuristicCoach()

    crisp_ctx = SessionContext()
    crisp = coach.analyze_sync(
        session_id="crisp",
        mode=CoachingMode.SYSTEM_DESIGN,
        prompt="Design a cache",
        context=crisp_ctx,
        transcript=(
            "First we partition keys with consistent hashing across Redis shards. "
            "Next we add read replicas for availability and clear failover tradeoffs."
        ),
        duration_sec=10.0,
    )

    filler_ctx = SessionContext()
    filler = coach.analyze_sync(
        session_id="filler",
        mode=CoachingMode.SYSTEM_DESIGN,
        prompt="Design a cache",
        context=filler_ctx,
        transcript=(
            "Um like basically you know we sort of um actually put a cache and uh "
            "literally like you know I mean um scale it."
        ),
        duration_sec=10.0,
    )

    assert filler.metrics["transcript"]["filler_ratio"] > 0.35
    assert crisp.metrics["transcript"]["filler_ratio"] == 0.0
    assert crisp.rubric.clarity > filler.rubric.clarity
    assert any(n.category == "clarity" and n.severity == "warning" for n in filler.nudges)


def test_wpm_speaking_pace_detection() -> None:
    coach = LocalHeuristicCoach()

    # Fast speech: 40 words in 10s => 240 WPM
    fast_ctx = SessionContext()
    fast_text = " ".join(["architecture"] * 40)
    fast_res = coach.analyze_sync(
        session_id="fast",
        mode=CoachingMode.SYSTEM_DESIGN,
        prompt="Design a queue",
        context=fast_ctx,
        transcript=fast_text,
        duration_sec=10.0,
    )
    assert fast_res.metrics["transcript"]["wpm"] == 240.0
    assert any(n.category == "pacing" and n.severity == "warning" for n in fast_res.nudges)

    # Slow speech: 10 words in 10s => 60 WPM
    slow_ctx = SessionContext()
    slow_res = coach.analyze_sync(
        session_id="slow",
        mode=CoachingMode.SYSTEM_DESIGN,
        prompt="Design a queue",
        context=slow_ctx,
        transcript="We should carefully evaluate database partitioning and cache invalidation policies.",
        duration_sec=10.0,
    )
    assert slow_res.metrics["transcript"]["wpm"] == 60.0
    assert any(n.category == "pacing" and n.severity == "info" for n in slow_res.nudges)


def test_code_snippet_analysis_nested_loops_and_edge_cases() -> None:
    naive_code = """
def two_sum(nums, target):
    for i in range(len(nums)):
        for j in range(i + 1, len(nums)):
            if nums[i] + nums[j] == target:
                return [i, j]
"""
    naive_metrics = analyze_code_snippet(naive_code, "python")
    assert naive_metrics["likely_nested_loops"] is True
    assert naive_metrics["has_edge_checks"] is False
    assert "O(n^2)" in naive_metrics["estimated_complexity"]

    optimal_code = """
def two_sum(numbers, target):
    # O(n) time, O(n) space hash map lookup
    if not numbers:
        return []
    seen = {}
    for index, value in enumerate(numbers):
        complement = target - value
        if complement in seen:
            return [seen[complement], index]
        seen[value] = index
    return []
"""
    optimal_metrics = analyze_code_snippet(optimal_code, "python")
    assert optimal_metrics["likely_nested_loops"] is False
    assert optimal_metrics["has_edge_checks"] is True
    assert optimal_metrics["has_complexity_comment"] is True
    assert optimal_metrics["code_quality_score"] > naive_metrics["code_quality_score"]


def test_frame_analysis_blank_vs_drawn_and_visual_change_score() -> None:
    blank = make_png_base64(width=320, height=180)
    m_blank, sig1 = analyze_image_frame(blank, None)
    assert m_blank["valid"] is True
    assert m_blank["width"] == 320
    assert m_blank["height"] == 180
    assert m_blank["aspect_ratio"] == round(320 / 180, 3)
    assert m_blank["ink_density"] == 0.0

    # Identical frame should produce zero delta
    m_same, sig2 = analyze_image_frame(blank, sig1)
    assert m_same["visual_change_score"] == 0.0

    # Drawn architecture diagram should produce high ink density and significant visual change
    diagram = make_png_base64(
        width=320,
        height=180,
        draw_boxes=[
            (20, 30, 120, 140, (220, 38, 38)),
            (180, 40, 290, 150, (240, 240, 245)),
        ],
    )
    m_diag, sig3 = analyze_image_frame(diagram, sig2)
    assert m_diag["valid"] is True
    assert m_diag["ink_density"] > 0.2
    assert m_diag["visual_change_score"] > 0.25
    assert sig3 is not None


def test_frame_analysis_invalid_base64_handled_gracefully() -> None:
    coach = LocalHeuristicCoach()
    ctx = SessionContext()
    res = coach.analyze_sync(
        session_id="bad-frame",
        mode=CoachingMode.SYSTEM_DESIGN,
        prompt="Design CDN",
        context=ctx,
        frame_base64="not-a-valid-image-payload!!!",
    )
    assert res.metrics["frame"]["valid"] is False
    assert any(n.category == "visual_alignment" and n.severity == "warning" for n in res.nudges)


def test_gemini_adapter_graceful_fallback_without_key() -> None:
    settings = CoachSettings(provider=ProviderMode.GEMINI, gemini_api_key=None)
    adapter = GeminiMultimodalCoach(settings=settings)
    ctx = SessionContext()
    result = asyncio.run(
        adapter.analyze(
            session_id="gem-fallback",
            mode=CoachingMode.SYSTEM_DESIGN,
            prompt="Design a rate limiter",
            context=ctx,
            transcript="We can implement a token bucket rate limiter backed by Redis.",
        )
    )
    assert result.provider == "local"
    assert "provider_note" in result.metrics
    assert result.rubric.overall > 0


def test_code_recursion_detection() -> None:
    recursive_code = """
def dfs(node, visited):
    if node is None or node in visited:
        return 0
    visited.add(node)
    return 1 + dfs(node.next, visited)
"""
    metrics = analyze_code_snippet(recursive_code, "python")
    assert metrics["has_recursion"] is True
    assert metrics["has_edge_checks"] is True


def test_static_diagram_nudge_on_repeated_frame() -> None:
    coach = LocalHeuristicCoach()
    ctx = SessionContext()
    same_diagram = make_png_base64(draw_boxes=[(30, 30, 140, 120, (239, 68, 68))])

    r1 = coach.analyze_sync(
        session_id="static-1",
        mode=CoachingMode.SYSTEM_DESIGN,
        prompt="Design chat",
        context=ctx,
        frame_base64=same_diagram,
    )
    assert any(n.category == "visual_alignment" and n.severity == "positive" for n in r1.nudges)

    r2 = coach.analyze_sync(
        session_id="static-1",
        mode=CoachingMode.SYSTEM_DESIGN,
        prompt="Design chat",
        context=ctx,
        frame_base64=same_diagram,
    )
    assert r2.metrics["frame"]["visual_change_score"] == 0.0
    assert any("hasn't changed" in n.message for n in r2.nudges)


def test_system_design_prompts_for_whiteboard_when_no_frames_shared() -> None:
    coach = LocalHeuristicCoach()
    ctx = SessionContext()

    coach.analyze_sync(
        session_id="no-frame",
        mode=CoachingMode.SYSTEM_DESIGN,
        prompt="Design URL shortener",
        context=ctx,
        transcript="First we clarify requirements for 100k RPS and 10ms read latency.",
        duration_sec=5.0,
    )
    r2 = coach.analyze_sync(
        session_id="no-frame",
        mode=CoachingMode.SYSTEM_DESIGN,
        prompt="Design URL shortener",
        context=ctx,
        transcript="Next we introduce Redis caching, sharding, and load balancers with failover tradeoffs.",
        duration_sec=6.0,
    )
    assert any(n.category == "visual_alignment" and "No whiteboard diagram" in n.message for n in r2.nudges)
