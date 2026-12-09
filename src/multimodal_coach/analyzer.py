"""Multimodal Coaching Engine: offline LocalHeuristicCoach + optional GeminiMultimodalCoach."""

from __future__ import annotations

import base64
import io
import json
import math
import re
import time
from abc import ABC, abstractmethod
from typing import Any

import httpx
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, Field

from multimodal_coach.config import CoachingMode, CoachSettings, get_mode_profile
from multimodal_coach.models import AnalysisResult, Nudge, RubricScores

# ---------------------------------------------------------------------------
# Lexicons & Compiled Patterns (zero runtime overhead)
# ---------------------------------------------------------------------------

SINGLE_FILLERS = {
    "um",
    "umm",
    "uh",
    "uhh",
    "er",
    "erm",
    "like",
    "basically",
    "actually",
    "literally",
}

MULTI_WORD_FILLERS = (
    "you know",
    "i mean",
    "sort of",
    "kind of",
    "so yeah",
    "you see",
)

COMPLEXITY_REGEX = re.compile(
    r"\bO\s*\(\s*[0-9a-zA-Z\s\+\-\*/\^!]+\s*\)|\b(?:time|space|memory|auxiliary)\s+complexity\b|\bbig[\s\-]o\b|\bamortized\b",
    re.IGNORECASE,
)

QUANTIFIED_IMPACT_REGEX = re.compile(
    r"\b\d+(?:\.\d+)?\s*(?:%|(?:ms|s|sec|seconds|qps|rps|tps|mb|gb|tb|pb|k|m|x|million|billion|users|requests)\b)",
    re.IGNORECASE,
)

MODE_TECH_TERMS: dict[CoachingMode, set[str]] = {
    CoachingMode.SYSTEM_DESIGN: {
        "load balancer",
        "sharding",
        "partition",
        "partitioning",
        "replication",
        "replica",
        "cache",
        "caching",
        "redis",
        "cdn",
        "queue",
        "kafka",
        "pub/sub",
        "websocket",
        "consistency",
        "eventual consistency",
        "availability",
        "throughput",
        "latency",
        "backpressure",
        "rate limit",
        "rate limiter",
        "failover",
        "circuit breaker",
        "idempotency",
        "consensus",
        "raft",
        "consistent hashing",
        "write-ahead log",
        "wal",
        "index",
        "database",
        "nosql",
        "sql",
        "microservice",
        "api gateway",
        "bottleneck",
        "tradeoff",
        "trade-off",
        "sla",
        "slo",
        "crdt",
        "ot",
        "fanout",
        "horizontal scaling",
    },
    CoachingMode.DSA_CODING: {
        "hash map",
        "hashmap",
        "dictionary",
        "linked list",
        "doubly linked list",
        "binary search",
        "two pointers",
        "sliding window",
        "dynamic programming",
        "memoization",
        "tabulation",
        "recursion",
        "recursive",
        "iterative",
        "bfs",
        "dfs",
        "topological",
        "heap",
        "priority queue",
        "trie",
        "tree",
        "bst",
        "graph",
        "union find",
        "disjoint set",
        "monotonic stack",
        "queue",
        "stack",
        "invariant",
        "base case",
        "edge case",
        "amortized",
        "pointer",
        "cache",
        "lru",
        "eviction",
        "tradeoff",
        "trade-off",
        "greedy",
        "backtracking",
    },
    CoachingMode.BEHAVIORAL: {
        "ownership",
        "tradeoff",
        "trade-off",
        "stakeholder",
        "alignment",
        "escalation",
        "postmortem",
        "retrospective",
        "root cause",
        "rollback",
        "mitigation",
        "incident",
        "deadline",
        "mentored",
        "led",
        "cross-functional",
        "priority",
        "impact",
        "metrics",
        "latency",
        "reliability",
        "architecture",
        "compromise",
        "feedback",
        "conflict",
        "decision",
    },
}

STAR_MARKERS: dict[str, tuple[str, ...]] = {
    "situation": (
        "when i was",
        "at my previous",
        "during",
        "we faced",
        "the context",
        "situation",
        "outage",
        "on our team",
        "requirements",
        "problem was",
    ),
    "task": (
        "my goal",
        "responsible for",
        "my task",
        "needed to",
        "objective",
        "constraint",
        "had to ensure",
        "my role",
        "asked to",
    ),
    "action": (
        "i designed",
        "i implemented",
        "i built",
        "i proposed",
        "i refactored",
        "i coordinated",
        "i led",
        "i migrated",
        "we introduced",
        "i added",
        "i wrote",
        "i set up",
    ),
    "result": (
        "as a result",
        "reduced",
        "improved",
        "increased",
        "cut latency",
        "saved",
        "outcome",
        "in the end",
        "impact",
        "learned",
        "zero downtime",
    ),
}

ENGINEERING_STRUCTURE_MARKERS: dict[str, tuple[str, ...]] = {
    "requirements": (
        "requirement",
        "functional",
        "non-functional",
        "constraint",
        "scale",
        "assume",
        "clarify",
        "input",
        "output",
    ),
    "approach": (
        "architecture",
        "approach",
        "algorithm",
        "data structure",
        "component",
        "pipeline",
        "flow",
        "high level",
        "design",
    ),
    "tradeoffs": (
        "tradeoff",
        "trade-off",
        "alternatively",
        "instead of",
        "versus",
        "vs",
        "bottleneck",
        "pros and cons",
        "compared to",
    ),
    "validation": (
        "edge case",
        "failure",
        "failover",
        "test",
        "empty",
        "null",
        "overflow",
        "monitoring",
        "metrics",
        "alert",
    ),
}

TRANSITION_PHRASES = (
    "first",
    "second",
    "next",
    "finally",
    "to summarize",
    "in summary",
    "for example",
    "specifically",
    "therefore",
    "because",
)


# ---------------------------------------------------------------------------
# Session Context State (persisted as JSON in SQLite)
# ---------------------------------------------------------------------------


class SessionContext(BaseModel):
    """Incremental multimodal context maintained per coaching session."""

    transcript_chunks: list[str] = Field(default_factory=list)
    total_words: int = 0
    total_fillers: int = 0
    total_duration_sec: float = 0.0
    last_transcript_ts: float | None = None
    last_wpm: float | None = None
    detected_tech_terms: list[str] = Field(default_factory=list)
    detected_star_stages: list[str] = Field(default_factory=list)
    detected_structure_stages: list[str] = Field(default_factory=list)
    complexity_mentions: list[str] = Field(default_factory=list)
    quantified_metrics: list[str] = Field(default_factory=list)
    latest_code: str = ""
    code_language: str = "python"
    code_submissions: int = 0
    code_quality_score: float = 55.0
    frame_count: int = 0
    last_frame_signature: list[int] | None = None
    last_frame_metrics: dict[str, Any] = Field(default_factory=dict)
    visual_change_history: list[float] = Field(default_factory=list)
    turn_count: int = 0

    def full_transcript(self) -> str:
        return " ".join(chunk.strip() for chunk in self.transcript_chunks if chunk.strip())


# ---------------------------------------------------------------------------
# Pure Utility Functions
# ---------------------------------------------------------------------------


def _clamp(value: float, low: float = 0.0, high: float = 100.0) -> float:
    return round(max(low, min(high, value)), 1)


def _tokenize_words(text: str) -> list[str]:
    return re.findall(r"[a-zA-Z0-9_']+", text.lower())


def _count_fillers(text: str, words: list[str]) -> int:
    lowered = text.lower()
    single_count = sum(1 for w in words if w in SINGLE_FILLERS)
    multi_count = sum(len(re.findall(rf"\b{re.escape(phrase)}\b", lowered)) for phrase in MULTI_WORD_FILLERS)
    return single_count + multi_count


def _extract_matches(text: str, vocabulary: set[str]) -> set[str]:
    lowered = text.lower()
    found: set[str] = set()
    for term in vocabulary:
        if " " in term or "/" in term or "-" in term:
            if term in lowered:
                found.add(term)
        else:
            if re.search(rf"\b{re.escape(term)}\b", lowered):
                found.add(term)
    return found


def _detect_stages(text: str, stage_map: dict[str, tuple[str, ...]]) -> set[str]:
    lowered = text.lower()
    detected: set[str] = set()
    for stage, markers in stage_map.items():
        if any(marker in lowered for marker in markers):
            detected.add(stage)
    return detected


def _decode_frame_base64(frame_base64: str) -> bytes:
    cleaned = frame_base64.strip()
    if "," in cleaned and cleaned.lower().startswith("data:"):
        cleaned = cleaned.split(",", 1)[1]
    return base64.b64decode(cleaned, validate=False)


def analyze_image_frame(
    frame_base64: str,
    previous_signature: list[int] | None = None,
) -> tuple[dict[str, Any], list[int] | None]:
    """Decode a base64 image/canvas frame and compute deterministic visual activity metrics."""
    try:
        raw_bytes = _decode_frame_base64(frame_base64)
        if not raw_bytes:
            raise ValueError("Empty frame payload")
        with Image.open(io.BytesIO(raw_bytes)) as img:
            width, height = img.size
            img_format = (img.format or "UNKNOWN").upper()
            gray = img.convert("L")
            # Downsample to 32x32 for fast (<3ms) ink/edge telemetry and 16x16 for delta hash
            sample_32 = gray.resize((32, 32))
            pixels_32 = list(sample_32.tobytes())

            # Estimate background intensity using the most frequent quantized bucket (16 buckets)
            buckets: dict[int, int] = {}
            for p in pixels_32:
                b = p // 16
                buckets[b] = buckets.get(b, 0) + 1
            bg_bucket = max(buckets, key=lambda k: buckets[k])
            bg_val = bg_bucket * 16 + 8

            non_bg_pixels = sum(1 for p in pixels_32 if abs(p - bg_val) > 22)
            ink_density = round(non_bg_pixels / len(pixels_32), 4)

            # Edge activity (average horizontal + vertical local gradient normalized to 0..1)
            grad_sum = 0
            grad_count = 0
            for y in range(32):
                row_off = y * 32
                for x in range(32):
                    val = pixels_32[row_off + x]
                    if x + 1 < 32:
                        grad_sum += abs(val - pixels_32[row_off + x + 1])
                        grad_count += 1
                    if y + 1 < 32:
                        grad_sum += abs(val - pixels_32[row_off + 32 + x])
                        grad_count += 1
            edge_activity = round(min(1.0, (grad_sum / max(1, grad_count)) / 48.0), 4)

            sig_img = gray.resize((16, 16))
            signature = list(sig_img.tobytes())

            if previous_signature and len(previous_signature) == len(signature):
                abs_diff = sum(abs(a - b) for a, b in zip(signature, previous_signature))
                visual_change_score = round(min(1.0, abs_diff / (len(signature) * 64.0)), 4)
            else:
                visual_change_score = 1.0 if ink_density > 0.02 else 0.0

            aspect_ratio = round(width / max(1, height), 3)
            metrics = {
                "valid": True,
                "width": width,
                "height": height,
                "aspect_ratio": aspect_ratio,
                "format": img_format,
                "byte_size": len(raw_bytes),
                "ink_density": ink_density,
                "edge_activity": edge_activity,
                "visual_change_score": visual_change_score,
            }
            return metrics, signature
    except (ValueError, UnidentifiedImageError, OSError) as exc:
        return (
            {
                "valid": False,
                "error": f"Invalid image frame: {exc}",
                "width": 0,
                "height": 0,
                "aspect_ratio": 0.0,
                "byte_size": 0,
                "ink_density": 0.0,
                "edge_activity": 0.0,
                "visual_change_score": 0.0,
            },
            previous_signature,
        )


def analyze_code_snippet(code: str, language: str = "python") -> dict[str, Any]:
    """Perform fast static structural and algorithmic heuristics on a live code snippet."""
    lines = [line for line in code.splitlines()]
    non_empty = [line for line in lines if line.strip()]
    line_count = len(non_empty)

    lowered = code.lower()
    has_function = bool(re.search(r"\b(def|function|class|fn|func)\b|=>", code))
    has_comments = bool(re.search(r"(^|\s)(#|//|/\*|\"\"\"|''')", code, re.MULTILINE))
    has_edge_checks = bool(
        re.search(
            r"\b(if\s+not|==\s*none|is\s+none|===\s*null|==\s*null|len\([^)]+\)\s*(==|<=|<)\s*[01]|\.length\s*(===|<=|<)\s*[01]|raise\s+|throw\s+|return\s+none|return\s+-1)\b",
            lowered,
        )
    )
    has_complexity_comment = bool(COMPLEXITY_REGEX.search(code))

    loop_matches = re.findall(r"\b(for|while)\b", lowered)
    loop_count = len(loop_matches)

    # Estimate max indentation nesting depth
    max_indent = 0
    for line in non_empty:
        stripped = line.lstrip(" \t")
        indent_chars = len(line) - len(stripped)
        depth = indent_chars // 2
        if depth > max_indent:
            max_indent = depth

    # Detect nested loops roughly (2+ loops and nesting depth >= 2)
    likely_nested_loops = loop_count >= 2 and max_indent >= 2

    # Detect recursion (function name called inside body)
    fn_names = re.findall(r"\b(?:def|function|fn|func)\s+([a-zA-Z_][a-zA-Z0-9_]*)", code)
    has_recursion = False
    for name in fn_names:
        if len(re.findall(rf"\b{re.escape(name)}\s*\(", code)) >= 2:
            has_recursion = True
            break

    # Check identifier cleanliness (short single-letter non-index variables vs descriptive names)
    identifiers = re.findall(r"\b[a-zA-Z_][a-zA-Z0-9_]*\b", code)
    descriptive_ids = [ident for ident in identifiers if len(ident) >= 4]
    descriptive_ratio = round(len(descriptive_ids) / max(1, len(identifiers)), 3)

    estimated_complexity = "O(1)"
    if likely_nested_loops:
        estimated_complexity = "O(n^2) or higher"
    elif loop_count >= 1 or has_recursion:
        estimated_complexity = "O(n) or O(n log n)"

    quality = 50.0
    if has_function:
        quality += 12.0
    if has_edge_checks:
        quality += 14.0
    if has_comments:
        quality += 8.0
    if has_complexity_comment:
        quality += 10.0
    if descriptive_ratio >= 0.45:
        quality += 8.0
    if line_count < 3:
        quality -= 15.0
    if likely_nested_loops and not has_complexity_comment:
        quality -= 8.0

    return {
        "language": language,
        "line_count": line_count,
        "has_function": has_function,
        "has_comments": has_comments,
        "has_edge_checks": has_edge_checks,
        "has_complexity_comment": has_complexity_comment,
        "loop_count": loop_count,
        "likely_nested_loops": likely_nested_loops,
        "has_recursion": has_recursion,
        "max_nesting_depth": max_indent,
        "descriptive_identifier_ratio": descriptive_ratio,
        "estimated_complexity": estimated_complexity,
        "code_quality_score": _clamp(quality),
    }


# ---------------------------------------------------------------------------
# Coaching Engine Interface & Local Heuristic Implementation
# ---------------------------------------------------------------------------


class BaseCoachEngine(ABC):
    """Abstract interface for local or LLM-backed multimodal coaching engines."""

    provider_name: str = "local"

    @abstractmethod
    async def analyze(
        self,
        *,
        session_id: str,
        mode: CoachingMode,
        prompt: str,
        context: SessionContext,
        transcript: str | None = None,
        code: str | None = None,
        language: str = "python",
        frame_base64: str | None = None,
        duration_sec: float | None = None,
    ) -> AnalysisResult:
        """Analyze a multimodal turn and update context in place."""


class LocalHeuristicCoach(BaseCoachEngine):
    """Deterministic, zero-dependency offline coaching engine (< 250ms target budget)."""

    provider_name = "local"

    def __init__(self, target_latency_ms: int = 250) -> None:
        self.target_latency_ms = target_latency_ms

    def analyze_sync(
        self,
        *,
        session_id: str,
        mode: CoachingMode,
        prompt: str,
        context: SessionContext,
        transcript: str | None = None,
        code: str | None = None,
        language: str = "python",
        frame_base64: str | None = None,
        duration_sec: float | None = None,
    ) -> AnalysisResult:
        """Synchronous deterministic analysis core."""
        t0 = time.perf_counter()
        profile = get_mode_profile(mode)
        context.turn_count += 1

        modalities_present: list[str] = []
        nudges: list[Nudge] = []
        turn_metrics: dict[str, Any] = {"mode": mode.value, "turn": context.turn_count}

        # 1. Transcript analysis
        chunk_wpm: float | None = None
        chunk_filler_ratio: float | None = None
        if transcript and transcript.strip():
            modalities_present.append("transcript")
            cleaned = transcript.strip()
            context.transcript_chunks.append(cleaned)

            words = _tokenize_words(cleaned)
            word_count = len(words)
            filler_count = _count_fillers(cleaned, words)

            context.total_words += word_count
            context.total_fillers += filler_count

            now_ts = time.time()
            effective_duration: float | None = None
            if duration_sec is not None and duration_sec > 0:
                effective_duration = duration_sec
            elif context.last_transcript_ts is not None:
                delta = now_ts - context.last_transcript_ts
                if 0.4 <= delta <= 120.0:
                    effective_duration = delta
            context.last_transcript_ts = now_ts

            if effective_duration is not None and word_count > 0:
                context.total_duration_sec += effective_duration
                chunk_wpm = round((word_count / effective_duration) * 60.0, 1)
                context.last_wpm = chunk_wpm
            elif word_count >= 5:
                # Estimate baseline speaking duration at 140 WPM when no clock delta exists yet
                estimated_dur = max(1.0, (word_count / 140.0) * 60.0)
                context.total_duration_sec += estimated_dur
                chunk_wpm = round((word_count / estimated_dur) * 60.0, 1)
                context.last_wpm = chunk_wpm

            chunk_filler_ratio = round(filler_count / max(1, word_count), 4)
            cumulative_filler_ratio = round(context.total_fillers / max(1, context.total_words), 4)

            # Domain concepts, STAR / engineering structure, complexity, quantitative impact
            tech_hits = _extract_matches(cleaned, MODE_TECH_TERMS[mode])
            context.detected_tech_terms = sorted(set(context.detected_tech_terms) | tech_hits)

            star_hits = _detect_stages(cleaned, STAR_MARKERS)
            context.detected_star_stages = sorted(set(context.detected_star_stages) | star_hits)

            struct_hits = _detect_stages(cleaned, ENGINEERING_STRUCTURE_MARKERS)
            context.detected_structure_stages = sorted(set(context.detected_structure_stages) | struct_hits)

            complexity_hits = [m.group(0).strip() for m in COMPLEXITY_REGEX.finditer(cleaned)]
            if complexity_hits:
                context.complexity_mentions = sorted(set(context.complexity_mentions) | set(complexity_hits))

            quant_hits = [m.group(0).strip() for m in QUANTIFIED_IMPACT_REGEX.finditer(cleaned)]
            if quant_hits:
                context.quantified_metrics = sorted(set(context.quantified_metrics) | set(quant_hits))

            turn_metrics["transcript"] = {
                "chunk_words": word_count,
                "total_words": context.total_words,
                "chunk_fillers": filler_count,
                "filler_ratio": chunk_filler_ratio,
                "cumulative_filler_ratio": cumulative_filler_ratio,
                "wpm": chunk_wpm,
                "tech_terms_found": sorted(tech_hits),
                "total_tech_terms": len(context.detected_tech_terms),
                "star_stages": context.detected_star_stages,
                "structure_stages": context.detected_structure_stages,
                "complexity_mentions": context.complexity_mentions,
                "quantified_metrics": context.quantified_metrics,
            }

            # Transcript-specific actionable nudges
            if chunk_filler_ratio >= 0.08 and filler_count >= 2:
                nudges.append(
                    Nudge(
                        category="clarity",
                        severity="warning",
                        message=f"High filler-word density ({chunk_filler_ratio * 100:.1f}%). Pause silently for half a beat instead of saying 'um/like'.",
                        metric=f"filler={chunk_filler_ratio * 100:.1f}%",
                    )
                )
            elif word_count >= 12 and chunk_filler_ratio == 0.0:
                nudges.append(
                    Nudge(
                        category="clarity",
                        severity="positive",
                        message="Crisp delivery with zero filler words detected in this segment.",
                        metric="filler=0%",
                    )
                )

            if chunk_wpm is not None:
                if chunk_wpm > 185.0:
                    nudges.append(
                        Nudge(
                            category="pacing",
                            severity="warning",
                            message=f"Speaking fast ({chunk_wpm:.0f} WPM). Slow down around architecture tradeoffs so the interviewer can follow.",
                            metric=f"{chunk_wpm:.0f} WPM",
                        )
                    )
                elif chunk_wpm < 90.0:
                    nudges.append(
                        Nudge(
                            category="pacing",
                            severity="info",
                            message=f"Measured pace ({chunk_wpm:.0f} WPM). Keep momentum by summarizing your next design milestone aloud.",
                            metric=f"{chunk_wpm:.0f} WPM",
                        )
                    )

            if mode == CoachingMode.DSA_CODING and not context.complexity_mentions and context.total_words >= 18:
                nudges.append(
                    Nudge(
                        category="complexity",
                        severity="warning",
                        message="State explicit Big-O time and space complexity (e.g., O(n) time, O(1) auxiliary space).",
                        metric="Big-O missing",
                    )
                )
            elif mode == CoachingMode.DSA_CODING and complexity_hits:
                nudges.append(
                    Nudge(
                        category="complexity",
                        severity="positive",
                        message=f"Strong complexity articulation ({', '.join(complexity_hits[:2])}). Verify worst-case vs amortized bounds.",
                        metric=complexity_hits[0],
                    )
                )

            if mode == CoachingMode.SYSTEM_DESIGN:
                missing_struct = [
                    stage for stage in ("requirements", "approach", "tradeoffs", "validation")
                    if stage not in context.detected_structure_stages
                ]
                if len(context.detected_tech_terms) < 2 and context.total_words >= 15:
                    nudges.append(
                        Nudge(
                            category="technical_depth",
                            severity="warning",
                            message="Anchor your architecture with concrete primitives (caching, sharding, queues, consistency tradeoffs).",
                            metric=f"concepts={len(context.detected_tech_terms)}",
                        )
                    )
                elif missing_struct and context.total_words >= 20:
                    next_stage = missing_struct[0]
                    nudges.append(
                        Nudge(
                            category="structure",
                            severity="info",
                            message=f"Next structured step: explicitly cover '{next_stage}' (e.g., bottlenecks, failover, or SLA targets).",
                            metric=f"missing={next_stage}",
                        )
                    )

            if mode == CoachingMode.BEHAVIORAL:
                missing_star = [
                    s for s in ("situation", "task", "action", "result")
                    if s not in context.detected_star_stages
                ]
                if missing_star:
                    nudges.append(
                        Nudge(
                            category="structure",
                            severity="info",
                            message=f"STAR check: highlight your '{missing_star[0].upper()}' clearly to complete the narrative arc.",
                            metric=f"STAR {len(context.detected_star_stages)}/4",
                        )
                    )
                elif not context.quantified_metrics:
                    nudges.append(
                        Nudge(
                            category="technical_depth",
                            severity="info",
                            message="Full STAR arc detected—add a quantified outcome (%, latency ms, or revenue/reliability impact).",
                            metric="STAR 4/4",
                        )
                    )

        # 2. Code snippet analysis
        code_metrics: dict[str, Any] | None = None
        if code and code.strip():
            modalities_present.append("code")
            context.latest_code = code
            context.code_language = language or "python"
            context.code_submissions += 1

            code_metrics = analyze_code_snippet(code, language=context.code_language)
            context.code_quality_score = float(code_metrics["code_quality_score"])
            turn_metrics["code"] = code_metrics

            if code_metrics["has_complexity_comment"]:
                found_code_big_o = [m.group(0).strip() for m in COMPLEXITY_REGEX.finditer(code)]
                context.complexity_mentions = sorted(set(context.complexity_mentions) | set(found_code_big_o))

            if not code_metrics["has_edge_checks"] and code_metrics["line_count"] >= 4:
                nudges.append(
                    Nudge(
                        category="code",
                        severity="warning",
                        message="Add explicit edge-case guards (empty input, None/null checks, or boundary conditions).",
                        metric="edge-cases",
                    )
                )
            if code_metrics["likely_nested_loops"]:
                nudges.append(
                    Nudge(
                        category="complexity",
                        severity="warning",
                        message="Nested loops detected (~O(n^2)). Call out whether a hash map, sorting, or two pointers can reduce it.",
                        metric=str(code_metrics["estimated_complexity"]),
                    )
                )
            elif code_metrics["has_edge_checks"] and code_metrics["has_function"]:
                nudges.append(
                    Nudge(
                        category="code",
                        severity="positive",
                        message=f"Clean {context.code_language} structure ({code_metrics['line_count']} lines) with explicit boundary checks.",
                        metric=f"quality={code_metrics['code_quality_score']:.0f}",
                    )
                )

        # 3. Visual frame / diagram analysis
        frame_metrics: dict[str, Any] | None = None
        if frame_base64 and frame_base64.strip():
            modalities_present.append("frame")
            frame_metrics, new_sig = analyze_image_frame(frame_base64, context.last_frame_signature)
            turn_metrics["frame"] = frame_metrics

            if frame_metrics["valid"]:
                context.frame_count += 1
                context.last_frame_signature = new_sig
                context.last_frame_metrics = frame_metrics
                context.visual_change_history.append(float(frame_metrics["visual_change_score"]))
                context.visual_change_history = context.visual_change_history[-20:]

                ink = float(frame_metrics["ink_density"])
                delta = float(frame_metrics["visual_change_score"])

                if ink < 0.015:
                    nudges.append(
                        Nudge(
                            category="visual_alignment",
                            severity="warning",
                            message="Whiteboard/frame appears nearly blank. Sketch core boxes (client, API, data store) while speaking.",
                            metric=f"ink={ink * 100:.1f}%",
                        )
                    )
                elif context.frame_count >= 2 and delta < 0.03:
                    nudges.append(
                        Nudge(
                            category="visual_alignment",
                            severity="info",
                            message="Diagram hasn't changed since last snapshot—annotate data flow arrows or bottleneck callouts.",
                            metric=f"delta={delta:.2f}",
                        )
                    )
                else:
                    nudges.append(
                        Nudge(
                            category="visual_alignment",
                            severity="positive",
                            message=f"Active diagram update ({frame_metrics['width']}x{frame_metrics['height']}, change={delta:.2f}). Keep tying spoken flow to boxes.",
                            metric=f"delta={delta:.2f}",
                        )
                    )
            else:
                nudges.append(
                    Nudge(
                        category="visual_alignment",
                        severity="warning",
                        message="Could not decode visual frame; send a valid PNG or JPEG base64 snapshot.",
                        metric="invalid-frame",
                    )
                )
        elif mode == CoachingMode.SYSTEM_DESIGN and context.frame_count == 0 and context.turn_count >= 2:
            nudges.append(
                Nudge(
                    category="visual_alignment",
                    severity="info",
                    message="No whiteboard diagram shared yet—capture a canvas snapshot to boost visual alignment.",
                    metric="frames=0",
                )
            )

        # 4. Compute structured rubric scores (0-100)
        rubric = self._compute_rubric(mode=mode, context=context, profile_weights=profile.weights)

        if not nudges:
            nudges.append(
                Nudge(
                    category="structure",
                    severity="positive",
                    message=f"Steady progress in {profile.label} mode. Keep articulating tradeoffs and concrete metrics.",
                    metric=f"overall={rubric.overall:.0f}",
                )
            )

        # Keep concise top 4 nudges
        nudges = nudges[:4]

        if len(modalities_present) > 1:
            event_type = "multimodal"
        elif modalities_present:
            event_type = modalities_present[0]  # type: ignore[assignment]
        else:
            event_type = "transcript"

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        turn_metrics["rubric_overall"] = rubric.overall
        turn_metrics["prompt_excerpt"] = prompt[:120]

        return AnalysisResult(
            session_id=session_id,
            event_type=event_type,  # type: ignore[arg-type]
            rubric=rubric,
            nudges=nudges,
            metrics=turn_metrics,
            latency_ms=latency_ms,
            within_budget=latency_ms <= self.target_latency_ms,
            provider=self.provider_name,
        )

    def _compute_rubric(
        self,
        *,
        mode: CoachingMode,
        context: SessionContext,
        profile_weights: dict[str, float],
    ) -> RubricScores:
        # Clarity score: baseline 74, penalized by fillers and extreme WPM, boosted by transition words
        clarity = 74.0
        if context.total_words > 0:
            cum_filler_ratio = context.total_fillers / context.total_words
            clarity -= min(38.0, cum_filler_ratio * 240.0)
            if cum_filler_ratio < 0.02 and context.total_words >= 15:
                clarity += 10.0

            full_lower = context.full_transcript().lower()
            transitions = sum(1 for phrase in TRANSITION_PHRASES if phrase in full_lower)
            clarity += min(12.0, transitions * 3.0)

        if context.last_wpm is not None:
            if 115.0 <= context.last_wpm <= 165.0:
                clarity += 6.0
            elif context.last_wpm > 185.0:
                clarity -= min(18.0, (context.last_wpm - 185.0) * 0.25)
            elif context.last_wpm < 90.0:
                clarity -= min(12.0, (90.0 - context.last_wpm) * 0.2)

        if context.code_submissions > 0:
            clarity = (clarity * 0.7) + (context.code_quality_score * 0.3)

        # Technical depth score
        tech = 48.0
        tech += min(30.0, len(context.detected_tech_terms) * 6.5)
        tech += min(14.0, len(context.complexity_mentions) * 7.0)
        tech += min(10.0, len(context.quantified_metrics) * 4.5)
        if context.code_submissions > 0:
            tech = max(tech, (tech * 0.65) + (context.code_quality_score * 0.35))

        # Structure score
        structure = 46.0
        if mode == CoachingMode.BEHAVIORAL:
            structure += len(context.detected_star_stages) * 12.5
            structure += min(6.0, len(context.quantified_metrics) * 3.0)
        else:
            structure += len(context.detected_structure_stages) * 11.5
            structure += min(8.0, len(context.detected_star_stages) * 2.5)
            if context.code_submissions > 0 and context.code_quality_score >= 70.0:
                structure += 6.0

        # Visual alignment score
        if context.frame_count > 0:
            last_f = context.last_frame_metrics
            ink = float(last_f.get("ink_density", 0.0))
            edge = float(last_f.get("edge_activity", 0.0))
            avg_delta = (
                sum(context.visual_change_history) / len(context.visual_change_history)
                if context.visual_change_history
                else 0.0
            )
            visual = 54.0
            if ink >= 0.02:
                visual += min(22.0, math.sqrt(ink) * 42.0)
            else:
                visual -= 14.0
            visual += min(12.0, edge * 28.0)
            visual += min(14.0, avg_delta * 26.0)
            if context.total_words >= 10 and ink >= 0.02:
                visual += 5.0
        elif context.code_submissions > 0:
            visual = 58.0 + min(26.0, (context.code_quality_score - 45.0) * 0.6)
        else:
            visual = 42.0 if mode == CoachingMode.SYSTEM_DESIGN else 55.0

        clarity_c = _clamp(clarity)
        tech_c = _clamp(tech)
        structure_c = _clamp(structure)
        visual_c = _clamp(visual)

        overall = _clamp(
            clarity_c * profile_weights["clarity"]
            + tech_c * profile_weights["technical_depth"]
            + structure_c * profile_weights["structure"]
            + visual_c * profile_weights["visual_alignment"]
        )

        return RubricScores(
            clarity=clarity_c,
            technical_depth=tech_c,
            structure=structure_c,
            visual_alignment=visual_c,
            overall=overall,
        )

    async def analyze(
        self,
        *,
        session_id: str,
        mode: CoachingMode,
        prompt: str,
        context: SessionContext,
        transcript: str | None = None,
        code: str | None = None,
        language: str = "python",
        frame_base64: str | None = None,
        duration_sec: float | None = None,
    ) -> AnalysisResult:
        return self.analyze_sync(
            session_id=session_id,
            mode=mode,
            prompt=prompt,
            context=context,
            transcript=transcript,
            code=code,
            language=language,
            frame_base64=frame_base64,
            duration_sec=duration_sec,
        )


class GeminiMultimodalCoach(BaseCoachEngine):
    """Optional Gemini LLM vision/audio coaching adapter with deterministic local fallback."""

    provider_name = "gemini"

    def __init__(self, settings: CoachSettings, fallback: LocalHeuristicCoach | None = None) -> None:
        self.settings = settings
        self.fallback = fallback or LocalHeuristicCoach(target_latency_ms=settings.target_latency_ms)

    async def analyze(
        self,
        *,
        session_id: str,
        mode: CoachingMode,
        prompt: str,
        context: SessionContext,
        transcript: str | None = None,
        code: str | None = None,
        language: str = "python",
        frame_base64: str | None = None,
        duration_sec: float | None = None,
    ) -> AnalysisResult:
        t0 = time.perf_counter()
        # Always compute deterministic metrics & context update locally first
        baseline = self.fallback.analyze_sync(
            session_id=session_id,
            mode=mode,
            prompt=prompt,
            context=context,
            transcript=transcript,
            code=code,
            language=language,
            frame_base64=frame_base64,
            duration_sec=duration_sec,
        )

        if not self.settings.gemini_api_key:
            baseline.metrics["provider_note"] = "GEMINI_API_KEY unset; fell back to local heuristic coach."
            return baseline

        try:
            llm_nudges = await self._query_gemini(
                mode=mode,
                prompt=prompt,
                transcript=transcript,
                code=code,
                frame_base64=frame_base64,
                baseline=baseline,
            )
            if llm_nudges:
                latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                return baseline.model_copy(
                    update={
                        "nudges": llm_nudges[:4],
                        "latency_ms": latency_ms,
                        "within_budget": latency_ms <= self.settings.target_latency_ms,
                        "provider": "gemini",
                    }
                )
        except Exception as exc:
            baseline.metrics["gemini_fallback_reason"] = str(exc)

        return baseline

    async def _query_gemini(
        self,
        *,
        mode: CoachingMode,
        prompt: str,
        transcript: str | None,
        code: str | None,
        frame_base64: str | None,
        baseline: AnalysisResult,
    ) -> list[Nudge]:
        endpoint = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self.settings.gemini_model}:generateContent"
        )
        instruction = (
            "You are a concise real-time technical interview coach. "
            f"Mode: {mode.value}. Interview prompt: {prompt}. "
            "Return ONLY a JSON array of 1-3 objects with keys: "
            "category (clarity|technical_depth|structure|visual_alignment|pacing|code|complexity), "
            "severity (positive|info|warning), message (<= 140 chars), metric (short string)."
        )
        parts: list[dict[str, Any]] = [{"text": instruction}]
        if transcript:
            parts.append({"text": f"Candidate transcript chunk: {transcript}"})
        if code:
            parts.append({"text": f"Candidate code:\n{code}"})
        parts.append({"text": f"Local telemetry baseline: {json.dumps(baseline.rubric.model_dump())}"})

        if frame_base64:
            cleaned = frame_base64.split(",", 1)[1] if "," in frame_base64 else frame_base64
            parts.append({"inline_data": {"mime_type": "image/png", "data": cleaned}})

        payload = {
            "contents": [{"parts": parts}],
            "generationConfig": {"temperature": 0.2, "maxOutputTokens": 300},
        }

        async with httpx.AsyncClient(timeout=self.settings.remote_timeout_sec) as client:
            resp = await client.post(
                endpoint,
                params={"key": self.settings.gemini_api_key},
                json=payload,
            )
            resp.raise_for_status()
            data = resp.json()

        raw_text = (
            data.get("candidates", [{}])[0]
            .get("content", {})
            .get("parts", [{}])[0]
            .get("text", "")
            .strip()
        )
        if raw_text.startswith("```"):
            raw_text = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw_text, flags=re.DOTALL).strip()

        parsed = json.loads(raw_text)
        if not isinstance(parsed, list):
            return []
        return [Nudge.model_validate(item) for item in parsed[:4]]


def create_coach_engine(settings: CoachSettings) -> BaseCoachEngine:
    """Factory returning LocalHeuristicCoach by default or GeminiMultimodalCoach when enabled."""
    local = LocalHeuristicCoach(target_latency_ms=settings.target_latency_ms)
    if settings.resolve_provider() == "gemini":
        return GeminiMultimodalCoach(settings=settings, fallback=local)
    return local
