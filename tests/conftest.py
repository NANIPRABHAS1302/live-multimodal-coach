"""Shared pytest fixtures and image frame generators for Live Multimodal Coach."""

from __future__ import annotations

import base64
import io
from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from multimodal_coach.api import create_app
from multimodal_coach.config import CoachSettings


def make_png_base64(
    *,
    width: int = 320,
    height: int = 180,
    bg_color: tuple[int, int, int] = (10, 10, 14),
    draw_boxes: list[tuple[int, int, int, int, tuple[int, int, int]]] | None = None,
    as_data_url: bool = True,
) -> str:
    """Generate a deterministic PNG image encoded as base64 (optionally data URL)."""
    img = Image.new("RGB", (width, height), color=bg_color)
    if draw_boxes:
        drawer = ImageDraw.Draw(img)
        for x0, y0, x1, y1, color in draw_boxes:
            drawer.rectangle([x0, y0, x1, y1], fill=color, outline=(255, 255, 255), width=2)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}" if as_data_url else encoded


@pytest.fixture()
def temp_db_path(tmp_path: Path) -> Path:
    return tmp_path / "test_coach.db"


@pytest.fixture()
def test_settings(temp_db_path: Path) -> CoachSettings:
    return CoachSettings(
        db_path=temp_db_path,
        target_latency_ms=250,
        frame_sampling_interval_ms=1500,
    )


@pytest.fixture()
def client(test_settings: CoachSettings) -> Iterator[TestClient]:
    app = create_app(test_settings)
    with TestClient(app) as test_client:
        yield test_client
