# Live Multimodal Coach v1.0

A **Low-Latency Multimodal Voice & Vision Streaming Assistant** built with **Next.js 15 (App Router, TypeScript, Tailwind CSS)** and **FastAPI WebSockets** for real-time technical interview coaching (`System Design`, `DSA & Live Coding`, `Behavioral STAR`) and live code/diagram feedback.

- **Sub-250ms Local Coaching Loop**: Deterministic, zero-API-key `LocalHeuristicCoach` runs offline in `< 15ms` per turn with structured rubric scoring (`Clarity`, `Technical Depth`, `Structure`, `Visual Alignment`) and actionable nudges.
- **Pluggable Multimodal LLM Adapter**: Set `COACH_PROVIDER=gemini` + `GEMINI_API_KEY` to enrich live feedback with Gemini vision/audio inference while preserving deterministic telemetry and graceful local fallback.
- **Dual Studio Experience**: Full **Next.js 15** obsidian-and-crimson studio in `frontend/` (Web Speech API mic capture, whiteboard + webcam/screen frame streaming, live code pad) **plus** a zero-build standalone WebSocket studio served directly by FastAPI at `/`.
- **Lazy SQLite Telemetry Store**: Persists sessions, turn-by-turn feedback timelines, rubric score trajectories, and server-side latency percentiles (`p50_ms`, `p95_ms`).

---

## WebSocket Streaming Architecture

```mermaid
flowchart LR
    subgraph Client["Studio Client (Next.js 15 or FastAPI Standalone /)"]
        MIC["Web Speech API / Transcript"]
        BOARD["Whiteboard Canvas / Webcam / Screen"]
        CODE["Live Code Pad"]
    end

    subgraph Backend["FastAPI Control Plane (Python 3.12)"]
        REST["REST API\n/api/sessions & /analyze"]
        WS["Bidirectional Gateway\nWS /ws/coach/{session_id}"]
        ENGINE["Multimodal Coaching Engine\nLocalHeuristicCoach (<250ms)\nor GeminiMultimodalCoach"]
        STORE[("Lazy SQLite Store\nSessions, Rubric Trajectory,\np50/p95 Latency Telemetry")]
    end

    MIC -->|JSON transcript frame| WS
    BOARD -->|Base64 PNG/JPEG frame| WS
    CODE -->|JSON code snippet| WS
    Client <-->|Session CRUD / REST fallback| REST
    WS --> ENGINE
    REST --> ENGINE
    ENGINE --> STORE
    WS -->|coaching_update: rubric + nudges + latency_ms| Client
```

---

## Project Structure

```text
live-multimodal-coach/
├── src/multimodal_coach/
│   ├── __init__.py
│   ├── config.py          # Coaching modes, <250ms latency budget, SQLite & provider settings
│   ├── models.py          # Pydantic v2 schemas for sessions, rubric scores, telemetry, WS frames
│   ├── analyzer.py        # LocalHeuristicCoach + optional GeminiMultimodalCoach adapter
│   ├── store.py           # Lazy-initialized SQLite store + p50/p95 latency telemetry
│   ├── api.py             # FastAPI REST endpoints, WS /ws/coach/{session_id}, standalone /
│   └── static/
│       └── index.html     # Standalone obsidian-and-crimson WebSocket studio
├── frontend/              # Next.js 15 (App Router, TypeScript, Tailwind CSS) studio
├── tests/                 # Comprehensive pytest suite (REST, WS, heuristics, SQLite)
├── .github/workflows/ci.yml
├── pyproject.toml
└── requirements.txt
```

---

## WebSocket Protocol Schema

Connect to `ws://127.0.0.1:8000/ws/coach/{session_id}` after creating a session via `POST /api/sessions`.

### Inbound Client Frames

| `type` | `payload` Schema | Purpose |
| :--- | :--- | :--- |
| `transcript` | `{ "text": string, "duration_sec"?: number }` | Stream spoken or typed explanation chunk |
| `frame` | `{ "frame_base64": string, "transcript"?: string }` | Stream base64 PNG/JPEG whiteboard, webcam, or screen snapshot |
| `code` | `{ "code": string, "language"?: string }` | Stream live interview code for complexity & edge-case checks |
| `ping` | `{ "client_ts"?: number }` | Measure round-trip WebSocket latency |

### Outbound Server Frames

```json
{
  "type": "coaching_update",
  "session_id": "a1b2c3d4e5f6",
  "event_type": "transcript",
  "rubric": {
    "clarity": 86.0,
    "technical_depth": 82.5,
    "structure": 78.0,
    "visual_alignment": 71.0,
    "overall": 79.8
  },
  "nudges": [
    {
      "category": "complexity",
      "severity": "positive",
      "message": "Strong complexity articulation (O(1)). Verify worst-case vs amortized bounds.",
      "metric": "O(1)"
    }
  ],
  "metrics": { "mode": "dsa_coding", "turn": 2 },
  "latency_ms": 2.4,
  "within_budget": true,
  "latency_stats": {
    "count": 2,
    "avg_ms": 2.1,
    "p50_ms": 2.1,
    "p95_ms": 2.37,
    "within_budget_pct": 100.0,
    "target_budget_ms": 250
  },
  "provider": "local",
  "timestamp": "2026-12-09T07:30:00+00:00"
}
```

### REST Endpoints

| Method | Path | Description |
| :--- | :--- | :--- |
| `GET` | `/` | Standalone dark-mode obsidian-and-crimson WebSocket studio |
| `GET` | `/api/health` | Health status, active provider, modes, target latency, live WS count |
| `POST` | `/api/sessions` | Create a new coaching session (`mode`, optional `prompt`) |
| `GET` | `/api/sessions` | List recent coaching sessions with latest rubric & latency telemetry |
| `GET` | `/api/sessions/{session_id}` | Full transcript, code, rubric score trajectory, timeline, `p50_ms`/`p95_ms` |
| `POST` | `/api/sessions/{session_id}/analyze` | REST fallback accepting transcript, code, and/or base64 image frame |

---

## Quickstart

### 1. Backend (Works Out of the Box at `http://127.0.0.1:8000`)

```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

pip install -r requirements.txt
uvicorn multimodal_coach.api:app --app-dir src --reload --port 8000
```

Open `http://127.0.0.1:8000/` for the built-in standalone studio immediately—no API keys or frontend build required.

### 2. Next.js 15 Live Coaching Studio (`frontend/`)

```bash
cd frontend
npm install
npm run dev
```

Open `http://localhost:3000` (configure `NEXT_PUBLIC_API_URL` and `NEXT_PUBLIC_WS_URL` if running the backend on a non-default host/port).

### 3. Optional Environment Variables

| Variable | Default | Description |
| :--- | :--- | :--- |
| `COACH_PROVIDER` | `local` | `local` (offline heuristic), `gemini`, or `auto` |
| `GEMINI_API_KEY` | *(unset)* | Enables `GeminiMultimodalCoach` live vision/text coaching |
| `OPENAI_API_KEY` | *(unset)* | Reserved optional provider credential |
| `COACH_DB_PATH` | `data/coach_sessions.db` | Path to lazy-initialized SQLite database |
| `COACH_TARGET_LATENCY_MS` | `250` | Latency budget threshold in milliseconds |
| `COACH_FRAME_INTERVAL_MS` | `1500` | Default auto-sampling interval for whiteboard/webcam frames |

### 4. Run Tests

```bash
pytest -v
```
