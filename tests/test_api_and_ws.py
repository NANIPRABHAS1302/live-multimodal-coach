"""Integration tests for FastAPI REST control plane and bidirectional WebSocket streaming."""

from __future__ import annotations

from fastapi.testclient import TestClient

from tests.conftest import make_png_base64


def test_health_endpoint_returns_modes_and_budget(client: TestClient) -> None:
    resp = client.get("/api/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["version"] == "1.0.0"
    assert body["provider"] == "local"
    assert body["target_latency_ms"] == 250
    mode_ids = {m["id"] for m in body["modes"]}
    assert mode_ids == {"system_design", "dsa_coding", "behavioral"}


def test_root_serves_standalone_dark_studio_html(client: TestClient) -> None:
    resp = client.get("/")
    assert resp.status_code == 200
    assert "text/html" in resp.headers["content-type"]
    html = resp.text
    assert "LIVE MULTIMODAL COACH" in html
    assert "/ws/coach/" in html
    assert "whiteboard" in html


def test_rest_session_lifecycle(client: TestClient) -> None:
    create_resp = client.post(
        "/api/sessions",
        json={"mode": "dsa_coding", "prompt": "Implement a Trie with prefix search"},
    )
    assert create_resp.status_code == 201
    session = create_resp.json()
    sid = session["session_id"]
    assert session["mode"] == "dsa_coding"
    assert session["prompt"] == "Implement a Trie with prefix search"

    list_resp = client.get("/api/sessions")
    assert list_resp.status_code == 200
    assert any(item["session_id"] == sid for item in list_resp.json())

    detail_resp = client.get(f"/api/sessions/{sid}")
    assert detail_resp.status_code == 200
    assert detail_resp.json()["session_id"] == sid

    missing_resp = client.get("/api/sessions/nonexistent-id")
    assert missing_resp.status_code == 404


def test_rest_analyze_multimodal_fallback(client: TestClient) -> None:
    sid = client.post("/api/sessions", json={"mode": "system_design"}).json()["session_id"]
    frame = make_png_base64(draw_boxes=[(25, 25, 160, 120, (239, 68, 68))])

    resp = client.post(
        f"/api/sessions/{sid}/analyze",
        json={
            "transcript": "First we clarify requirements and add Kafka queues with Redis caching and failover.",
            "code": "def route(req):\n    if not req:\n        return None\n    return req",
            "language": "python",
            "frame_base64": frame,
            "duration_sec": 8.0,
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["event_type"] == "multimodal"
    assert data["within_budget"] is True
    assert data["latency_ms"] < 250.0
    assert "transcript" in data["metrics"]
    assert "code" in data["metrics"]
    assert data["metrics"]["frame"]["valid"] is True

    detail = client.get(f"/api/sessions/{sid}").json()
    assert detail["event_count"] == 1
    assert detail["frame_count"] == 1
    assert "Kafka queues" in detail["transcript"]


def test_rest_analyze_validation_and_missing_session(client: TestClient) -> None:
    sid = client.post("/api/sessions", json={"mode": "behavioral"}).json()["session_id"]

    empty_resp = client.post(f"/api/sessions/{sid}/analyze", json={})
    assert empty_resp.status_code == 422

    missing_resp = client.post(
        "/api/sessions/unknown-session/analyze",
        json={"transcript": "hello"},
    )
    assert missing_resp.status_code == 404


def test_websocket_ready_and_ping_pong(client: TestClient) -> None:
    sid = client.post("/api/sessions", json={"mode": "system_design"}).json()["session_id"]

    with client.websocket_connect(f"/ws/coach/{sid}") as ws:
        ready = ws.receive_json()
        assert ready["type"] == "session_ready"
        assert ready["session_id"] == sid
        assert ready["target_latency_ms"] == 250

        ws.send_json({"type": "ping", "payload": {"client_ts": 1700000000}})
        pong = ws.receive_json()
        assert pong["type"] == "pong"
        assert pong["client_ts"] == 1700000000
        assert pong["latency_ms"] >= 0.0


def test_websocket_bidirectional_multimodal_streaming_and_persistence(client: TestClient) -> None:
    sid = client.post("/api/sessions", json={"mode": "dsa_coding"}).json()["session_id"]
    frame1 = make_png_base64(draw_boxes=[(15, 20, 110, 100, (220, 38, 38))])
    frame2 = make_png_base64(
        draw_boxes=[
            (15, 20, 110, 100, (220, 38, 38)),
            (160, 40, 280, 140, (244, 244, 246)),
        ]
    )

    with client.websocket_connect(f"/ws/coach/{sid}") as ws:
        assert ws.receive_json()["type"] == "session_ready"

        # 1. Stream transcript chunk
        ws.send_json(
            {
                "type": "transcript",
                "payload": {
                    "text": "We use a hash map and doubly linked list for O(1) time complexity and O(n) space complexity.",
                    "duration_sec": 7.5,
                },
            }
        )
        u1 = ws.receive_json()
        assert u1["type"] == "coaching_update"
        assert u1["event_type"] == "transcript"
        assert u1["within_budget"] is True
        assert u1["latency_ms"] < 250.0
        assert len(u1["nudges"]) >= 1

        # 2. Stream code snippet
        ws.send_json(
            {
                "type": "code",
                "payload": {
                    "language": "python",
                    "code": "def get(cache, key):\n    # O(1)\n    if key not in cache:\n        return -1\n    return cache[key]",
                },
            }
        )
        u2 = ws.receive_json()
        assert u2["type"] == "coaching_update"
        assert u2["event_type"] == "code"
        assert u2["metrics"]["code"]["has_edge_checks"] is True

        # 3. Stream two evolving whiteboard frames
        ws.send_json({"type": "frame", "payload": {"frame_base64": frame1}})
        u3 = ws.receive_json()
        assert u3["type"] == "coaching_update"
        assert u3["event_type"] == "frame"
        assert u3["metrics"]["frame"]["valid"] is True

        ws.send_json({"type": "frame", "payload": {"frame_base64": frame2}})
        u4 = ws.receive_json()
        assert u4["type"] == "coaching_update"
        assert u4["metrics"]["frame"]["visual_change_score"] > 0.1
        assert u4["latency_stats"]["count"] == 4
        assert u4["latency_stats"]["p95_ms"] < 250.0

    # Confirm all 4 streamed WS turns persisted to SQLite and are visible via REST
    detail = client.get(f"/api/sessions/{sid}").json()
    assert detail["event_count"] == 4
    assert detail["frame_count"] == 2
    assert len(detail["rubric_trajectory"]) == 4
    assert len(detail["feedback_timeline"]) == 4
    assert detail["latency_stats"]["count"] == 4
    assert detail["latency_stats"]["p50_ms"] < 250.0
    assert detail["latency_stats"]["p95_ms"] < 250.0


def test_websocket_recovers_from_malformed_and_empty_frames(client: TestClient) -> None:
    sid = client.post("/api/sessions", json={"mode": "behavioral"}).json()["session_id"]

    with client.websocket_connect(f"/ws/coach/{sid}") as ws:
        assert ws.receive_json()["type"] == "session_ready"

        # Malformed JSON
        ws.send_text("{bad json")
        err1 = ws.receive_json()
        assert err1["type"] == "error"
        assert err1["code"] == "INVALID_FRAME"

        # Unknown frame type
        ws.send_json({"type": "unsupported_type", "payload": "abc"})
        err2 = ws.receive_json()
        assert err2["type"] == "error"
        assert err2["code"] == "INVALID_FRAME"

        # Empty payload
        ws.send_json({"type": "transcript", "payload": {"text": ""}})
        err3 = ws.receive_json()
        assert err3["type"] == "error"
        assert err3["code"] == "EMPTY_PAYLOAD"

        # Connection stays alive and handles valid ping afterwards
        ws.send_json({"type": "ping", "payload": {}})
        assert ws.receive_json()["type"] == "pong"


def test_websocket_unknown_session_returns_error(client: TestClient) -> None:
    with client.websocket_connect("/ws/coach/missing-session-id") as ws:
        err = ws.receive_json()
        assert err["type"] == "error"
        assert err["code"] == "SESSION_NOT_FOUND"
