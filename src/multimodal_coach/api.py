"""FastAPI control plane & bidirectional low-latency WebSocket streaming gateway."""

from __future__ import annotations

import json
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from pydantic import ValidationError

from multimodal_coach.analyzer import BaseCoachEngine, create_coach_engine
from multimodal_coach.config import MODE_PROFILES, CoachSettings
from multimodal_coach.models import (
    AnalysisResult,
    AnalyzeRequest,
    SessionCreateRequest,
    SessionDetail,
    SessionSummary,
    WSInboundMessage,
)
from multimodal_coach.store import SessionStore

STATIC_INDEX_PATH = Path(__file__).resolve().parent / "static" / "index.html"


class ConnectionTracker:
    """Tracks active WebSocket sessions for health telemetry."""

    def __init__(self) -> None:
        self._active: dict[str, set[WebSocket]] = {}

    def register(self, session_id: str, ws: WebSocket) -> None:
        self._active.setdefault(session_id, set()).add(ws)

    def unregister(self, session_id: str, ws: WebSocket) -> None:
        bucket = self._active.get(session_id)
        if bucket is not None:
            bucket.discard(ws)
            if not bucket:
                self._active.pop(session_id, None)

    @property
    def total_connections(self) -> int:
        return sum(len(v) for v in self._active.values())


def _extract_ws_inputs(
    msg_type: str,
    payload: Any,
) -> tuple[str | None, str | None, str, str | None, float | None, str]:
    """Normalize flexible WebSocket payload shapes into (transcript, code, language, frame_base64, duration_sec, preview)."""
    transcript: str | None = None
    code: str | None = None
    language = "python"
    frame_base64: str | None = None
    duration_sec: float | None = None
    preview = ""

    if msg_type == "transcript":
        if isinstance(payload, str):
            transcript = payload
        elif isinstance(payload, dict):
            transcript = str(payload.get("text") or payload.get("transcript") or "")
            raw_dur = payload.get("duration_sec")
            if isinstance(raw_dur, (int, float)) and raw_dur > 0:
                duration_sec = float(raw_dur)
        preview = (transcript or "").strip()[:180] or "[empty transcript]"

    elif msg_type == "code":
        if isinstance(payload, str):
            code = payload
        elif isinstance(payload, dict):
            code = str(payload.get("code") or payload.get("text") or "")
            language = str(payload.get("language") or "python")
            if payload.get("transcript"):
                transcript = str(payload["transcript"])
        first_line = (code or "").strip().splitlines()[0] if (code or "").strip() else ""
        preview = f"[{language}] {first_line[:140]}"

    elif msg_type == "frame":
        if isinstance(payload, str):
            frame_base64 = payload
        elif isinstance(payload, dict):
            frame_base64 = str(
                payload.get("frame_base64")
                or payload.get("image")
                or payload.get("data_url")
                or payload.get("data")
                or ""
            )
            if payload.get("transcript"):
                transcript = str(payload["transcript"])
        preview = f"[frame snapshot: {len(frame_base64 or '')} b64 chars]"

    return transcript, code, language, frame_base64, duration_sec, preview


def create_app(settings: CoachSettings | None = None) -> FastAPI:
    """Create and configure the Live Multimodal Coach FastAPI application."""
    cfg = settings or CoachSettings.from_env()
    store = SessionStore(db_path=cfg.db_path, target_latency_ms=cfg.target_latency_ms)
    engine: BaseCoachEngine = create_coach_engine(cfg)
    tracker = ConnectionTracker()

    @asynccontextmanager
    async def lifespan(app_instance: FastAPI) -> AsyncIterator[None]:
        app_instance.state.settings = cfg
        app_instance.state.store = store
        app_instance.state.engine = engine
        app_instance.state.tracker = tracker
        try:
            yield
        finally:
            store.close()

    app = FastAPI(
        title="Live Multimodal Coach API",
        version=cfg.version,
        description="Low-Latency Multimodal Voice & Vision Streaming Assistant for Real-Time Technical Interview Coaching.",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    async def serve_standalone_studio() -> HTMLResponse:
        if not STATIC_INDEX_PATH.exists():
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Standalone studio HTML asset not found.",
            )
        return HTMLResponse(content=STATIC_INDEX_PATH.read_text(encoding="utf-8"))

    @app.get("/api/health")
    async def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "app": cfg.app_name,
            "version": cfg.version,
            "provider": engine.provider_name,
            "target_latency_ms": cfg.target_latency_ms,
            "frame_sampling_interval_ms": cfg.frame_sampling_interval_ms,
            "modes": [
                {
                    "id": profile.mode.value,
                    "label": profile.label,
                    "description": profile.description,
                    "default_prompt": profile.default_prompt,
                }
                for profile in MODE_PROFILES.values()
            ],
            "active_ws_connections": tracker.total_connections,
        }

    @app.post("/api/sessions", response_model=SessionSummary, status_code=status.HTTP_201_CREATED)
    async def create_session(payload: SessionCreateRequest) -> SessionSummary:
        return store.create_session(
            mode=payload.mode,
            prompt=payload.prompt,
            provider=engine.provider_name,
        )

    @app.get("/api/sessions", response_model=list[SessionSummary])
    async def list_sessions(limit: int = 50) -> list[SessionSummary]:
        bounded = max(1, min(limit, 200))
        return store.list_sessions(limit=bounded)

    @app.get("/api/sessions/{session_id}", response_model=SessionDetail)
    async def get_session(session_id: str) -> SessionDetail:
        detail = store.get_session(session_id)
        if detail is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Session '{session_id}' not found.",
            )
        return detail

    @app.post("/api/sessions/{session_id}/analyze", response_model=AnalysisResult)
    async def analyze_rest(session_id: str, payload: AnalyzeRequest) -> AnalysisResult:
        if not any([payload.transcript, payload.code, payload.frame_base64]):
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail="Provide at least one of transcript, code, or frame_base64.",
            )

        state = store.get_session_state(session_id)
        if state is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Session '{session_id}' not found.",
            )

        mode, prompt, context = state
        t0 = time.perf_counter()
        result = await engine.analyze(
            session_id=session_id,
            mode=mode,
            prompt=prompt,
            context=context,
            transcript=payload.transcript,
            code=payload.code,
            language=payload.language or "python",
            frame_base64=payload.frame_base64,
            duration_sec=payload.duration_sec,
        )
        total_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        result = result.model_copy(
            update={
                "latency_ms": total_ms,
                "within_budget": total_ms <= cfg.target_latency_ms,
            }
        )

        preview_parts: list[str] = []
        if payload.transcript:
            preview_parts.append(payload.transcript.strip()[:120])
        if payload.code:
            preview_parts.append(f"[code:{len(payload.code.splitlines())}L]")
        if payload.frame_base64:
            preview_parts.append("[frame]")
        store.record_analysis(
            session_id=session_id,
            result=result,
            context=context,
            content_preview=" ".join(preview_parts) or "[turn]",
        )
        return result

    @app.websocket("/ws/coach/{session_id}")
    async def coach_websocket(websocket: WebSocket, session_id: str) -> None:
        detail = store.get_session(session_id)
        if detail is None:
            await websocket.accept()
            await websocket.send_json(
                {
                    "type": "error",
                    "code": "SESSION_NOT_FOUND",
                    "message": f"Session '{session_id}' not found.",
                }
            )
            await websocket.close(code=4404)
            return

        await websocket.accept()
        tracker.register(session_id, websocket)

        try:
            await websocket.send_json(
                {
                    "type": "session_ready",
                    "session_id": session_id,
                    "mode": detail.mode.value,
                    "prompt": detail.prompt,
                    "provider": engine.provider_name,
                    "target_latency_ms": cfg.target_latency_ms,
                    "frame_sampling_interval_ms": cfg.frame_sampling_interval_ms,
                    "rubric": detail.latest_rubric.model_dump(),
                    "latency_stats": detail.latency_stats.model_dump(),
                }
            )

            while True:
                raw_text = await websocket.receive_text()
                t0 = time.perf_counter()

                try:
                    raw_obj = json.loads(raw_text)
                    message = WSInboundMessage.model_validate(raw_obj)
                except (json.JSONDecodeError, ValidationError) as exc:
                    await websocket.send_json(
                        {
                            "type": "error",
                            "code": "INVALID_FRAME",
                            "message": f"Malformed WebSocket frame: {exc}",
                        }
                    )
                    continue

                if message.type == "ping":
                    client_ts = message.payload.get("client_ts") if isinstance(message.payload, dict) else None
                    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                    await websocket.send_json(
                        {
                            "type": "pong",
                            "client_ts": client_ts,
                            "server_ts": datetime.now(timezone.utc).isoformat(),
                            "latency_ms": latency_ms,
                        }
                    )
                    continue

                state = store.get_session_state(session_id)
                if state is None:
                    await websocket.send_json(
                        {
                            "type": "error",
                            "code": "SESSION_NOT_FOUND",
                            "message": f"Session '{session_id}' is no longer available.",
                        }
                    )
                    await websocket.close(code=4404)
                    return

                mode, prompt, context = state
                transcript, code, language, frame_base64, duration_sec, preview = _extract_ws_inputs(
                    message.type, message.payload
                )

                if not any([transcript, code, frame_base64]):
                    await websocket.send_json(
                        {
                            "type": "error",
                            "code": "EMPTY_PAYLOAD",
                            "message": f"Frame type '{message.type}' requires a non-empty payload.",
                        }
                    )
                    continue

                result = await engine.analyze(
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
                total_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                result = result.model_copy(
                    update={
                        "latency_ms": total_ms,
                        "within_budget": total_ms <= cfg.target_latency_ms,
                    }
                )
                latency_stats = store.record_analysis(
                    session_id=session_id,
                    result=result,
                    context=context,
                    content_preview=preview,
                )

                await websocket.send_json(
                    {
                        "type": "coaching_update",
                        "session_id": session_id,
                        "event_type": result.event_type,
                        "rubric": result.rubric.model_dump(),
                        "nudges": [n.model_dump() for n in result.nudges],
                        "metrics": result.metrics,
                        "latency_ms": result.latency_ms,
                        "within_budget": result.within_budget,
                        "latency_stats": latency_stats.model_dump(),
                        "provider": result.provider,
                        "timestamp": result.created_at.isoformat(),
                    }
                )
        except WebSocketDisconnect:
            pass
        finally:
            tracker.unregister(session_id, websocket)

    return app


app = create_app()
