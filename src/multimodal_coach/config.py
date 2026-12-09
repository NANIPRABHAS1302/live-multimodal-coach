"""Configuration, coaching modes, latency budgets, and provider settings."""

from __future__ import annotations

import os
from enum import Enum
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field


class CoachingMode(str, Enum):
    """Supported technical interview coaching modes."""

    SYSTEM_DESIGN = "system_design"
    DSA_CODING = "dsa_coding"
    BEHAVIORAL = "behavioral"


class ProviderMode(str, Enum):
    """Coaching inference backend selector."""

    LOCAL = "local"
    GEMINI = "gemini"
    OPENAI = "openai"
    AUTO = "auto"


class ModeProfile(BaseModel):
    """Metadata, default prompt, and rubric weighting for a coaching mode."""

    model_config = ConfigDict(frozen=True)

    mode: CoachingMode
    label: str
    description: str
    default_prompt: str
    weights: dict[str, float]


MODE_PROFILES: dict[CoachingMode, ModeProfile] = {
    CoachingMode.SYSTEM_DESIGN: ModeProfile(
        mode=CoachingMode.SYSTEM_DESIGN,
        label="System Design",
        description="Distributed architecture, scalability tradeoffs, bottlenecks, and live whiteboard alignment.",
        default_prompt="Design a globally distributed real-time collaborative whiteboard supporting 10M DAU with sub-100ms sync latency.",
        weights={
            "clarity": 0.22,
            "technical_depth": 0.33,
            "structure": 0.20,
            "visual_alignment": 0.25,
        },
    ),
    CoachingMode.DSA_CODING: ModeProfile(
        mode=CoachingMode.DSA_CODING,
        label="DSA & Live Coding",
        description="Algorithmic reasoning, Big-O complexity articulation, edge cases, and clean code structure.",
        default_prompt="Implement an LRU Cache with O(1) get and put operations, then explain thread-safety and eviction tradeoffs.",
        weights={
            "clarity": 0.22,
            "technical_depth": 0.38,
            "structure": 0.25,
            "visual_alignment": 0.15,
        },
    ),
    CoachingMode.BEHAVIORAL: ModeProfile(
        mode=CoachingMode.BEHAVIORAL,
        label="Behavioral (STAR)",
        description="STAR narrative pacing, ownership clarity, quantified impact, and concise executive delivery.",
        default_prompt="Tell me about a high-stakes production outage or architectural disagreement you resolved under tight deadlines.",
        weights={
            "clarity": 0.35,
            "technical_depth": 0.20,
            "structure": 0.35,
            "visual_alignment": 0.10,
        },
    ),
}


def get_mode_profile(mode: CoachingMode) -> ModeProfile:
    """Return the immutable profile for a coaching mode."""
    return MODE_PROFILES[mode]


class CoachSettings(BaseModel):
    """Runtime settings for Live Multimodal Coach."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    app_name: str = "live-multimodal-coach"
    version: str = "1.0.0"
    default_mode: CoachingMode = CoachingMode.SYSTEM_DESIGN
    target_latency_ms: int = Field(default=250, ge=10, le=5000)
    frame_sampling_interval_ms: int = Field(default=1500, ge=100, le=30000)
    db_path: Path = Field(default_factory=lambda: Path("data/coach_sessions.db"))
    provider: ProviderMode = ProviderMode.LOCAL
    gemini_api_key: str | None = None
    openai_api_key: str | None = None
    gemini_model: str = "gemini-2.0-flash"
    remote_timeout_sec: float = Field(default=4.0, gt=0.1, le=30.0)
    cors_origins: list[str] = Field(
        default_factory=lambda: [
            "http://localhost:3000",
            "http://127.0.0.1:3000",
            "http://localhost:8000",
            "http://127.0.0.1:8000",
        ]
    )

    def resolve_provider(self) -> str:
        """Determine the active provider name based on configuration and API keys."""
        if self.provider == ProviderMode.GEMINI and self.gemini_api_key:
            return "gemini"
        if self.provider == ProviderMode.AUTO and self.gemini_api_key:
            return "gemini"
        return "local"

    @classmethod
    def from_env(cls) -> CoachSettings:
        """Build settings from environment variables with deterministic local defaults."""
        raw_mode = os.getenv("COACH_DEFAULT_MODE", CoachingMode.SYSTEM_DESIGN.value).strip().lower()
        try:
            default_mode = CoachingMode(raw_mode)
        except ValueError:
            default_mode = CoachingMode.SYSTEM_DESIGN

        raw_provider = os.getenv("COACH_PROVIDER", ProviderMode.LOCAL.value).strip().lower()
        try:
            provider = ProviderMode(raw_provider)
        except ValueError:
            provider = ProviderMode.LOCAL

        raw_origins = os.getenv("COACH_CORS_ORIGINS", "")
        cors_origins = (
            [origin.strip() for origin in raw_origins.split(",") if origin.strip()]
            if raw_origins.strip()
            else [
                "http://localhost:3000",
                "http://127.0.0.1:3000",
                "http://localhost:8000",
                "http://127.0.0.1:8000",
            ]
        )

        return cls(
            default_mode=default_mode,
            target_latency_ms=int(os.getenv("COACH_TARGET_LATENCY_MS", "250")),
            frame_sampling_interval_ms=int(os.getenv("COACH_FRAME_INTERVAL_MS", "1500")),
            db_path=Path(os.getenv("COACH_DB_PATH", "data/coach_sessions.db")),
            provider=provider,
            gemini_api_key=os.getenv("GEMINI_API_KEY") or None,
            openai_api_key=os.getenv("OPENAI_API_KEY") or None,
            gemini_model=os.getenv("COACH_GEMINI_MODEL", "gemini-2.0-flash"),
            remote_timeout_sec=float(os.getenv("COACH_REMOTE_TIMEOUT_SEC", "4.0")),
            cors_origins=cors_origins,
        )
