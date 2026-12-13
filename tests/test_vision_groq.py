"""Kiểm thử Groq Qwen 3.8 27B Vision qua OpenAI-compatible API, không gọi mạng thật."""

from __future__ import annotations

import json
from typing import Any

import httpx

import app.config as cfg
import app.vision as vision_mod
from tests.test_end_to_end import isolated_env  # noqa: F401


class _FakeResponse:
    def __init__(self, payload: dict[str, Any], status_code: int = 200):
        self._payload = payload
        self.status_code = status_code

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise httpx.HTTPStatusError("mock error", request=None, response=self)

    def json(self) -> dict[str, Any]:
        return self._payload


def test_groq_qwen_vision_uses_existing_groq_credentials_without_changing_chat_provider(
    isolated_env, monkeypatch
):
    client, db, _ = isolated_env
    db.upsert_product(
        {
            "sku": "DT-YDP70",
            "barcode": "8936000012345",
            "name": "DTNest - Yến chưng đường phèn 70ml",
            "brand": "DTNest",
            "retail_price": 50000,
        }
    )

    captured: list[dict[str, Any]] = []
    fake_key = "FAKE_GROQ_KEY_1234567890"
    fake_ocr = {
        "is_product_photo": True,
        "ocr_text": "8936000012345 Yến chưng đường phèn 70ml",
        "brand": "DTNest",
        "product_name": "Yến chưng đường phèn",
        "volume": "70ml",
        "barcode": "8936000012345",
        "confidence": "high",
    }

    class FakeAsyncClient:
        def __init__(self, *args, **kwargs):
            self.timeout = kwargs.get("timeout")

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        async def post(self, url, headers=None, json=None):
            captured.append(
                {"url": url, "headers": headers or {}, "json": json or {}, "timeout": self.timeout}
            )
            return _FakeResponse(
                {"choices": [{"message": {"content": __import__("json").dumps(fake_ocr, ensure_ascii=False)}}]}
            )

    monkeypatch.setattr(vision_mod.httpx, "AsyncClient", FakeAsyncClient)
    monkeypatch.setattr(cfg.settings, "llm_mode", "auto")
    monkeypatch.setattr(cfg.settings, "llm_base_url", "https://api.groq.com/openai/v1")
    monkeypatch.setattr(cfg.settings, "llm_api_key", fake_key)
    monkeypatch.setattr(cfg.settings, "llm_primary_provider", "upbase")
    monkeypatch.setattr(cfg.settings, "vision_provider", "groq")
    monkeypatch.setattr(cfg.settings, "vision_model", "")
    monkeypatch.setattr(cfg.settings, "vision_api_key", "")
    monkeypatch.setattr(cfg.settings, "vision_base_url", "")

    tiny_png = (
        "data:image/png;base64,"
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="
    )
    response = client.post(
        "/api/chat",
        json={"user_id": "groq_img_1", "message": "Đây là sản phẩm nào?", "image_url": tiny_png},
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["mode_used"] == "vision_sku_match"
    assert "DT-YDP70" in body["reply"]

    assert len(captured) == 1
    request = captured[0]
    assert request["url"] == "https://api.groq.com/openai/v1/chat/completions"
    assert request["headers"]["Authorization"] == f"Bearer {fake_key}"
    assert request["json"]["model"] == "qwen/qwen3.8-27b"
    assert "max_completion_tokens" in request["json"]
    parts = request["json"]["messages"][1]["content"]
    assert parts[1]["image_url"]["url"].startswith("data:image/png;base64,")

    topology = client.get("/api/ai-topology").json()["ai_core"]["vision_llm"]
    assert topology["provider"] == "groq"
    assert topology["effective_model"] == "qwen/qwen3.8-27b"
    assert topology["api_key_set"] is True
    assert fake_key not in json.dumps(topology)

    test_vision = client.post("/api/settings/test-vision")
    assert test_vision.status_code == 200
    assert test_vision.json()["ok"] is True
    assert test_vision.json()["provider"] == "groq"


def test_groq_provider_requires_groq_host_and_key(isolated_env, monkeypatch):
    import asyncio

    from app.vision import extract_product_from_image

    client, _, _ = isolated_env
    _ = client
    monkeypatch.setattr(cfg.settings, "llm_mode", "auto")
    monkeypatch.setattr(cfg.settings, "vision_provider", "groq")
    monkeypatch.setattr(cfg.settings, "llm_base_url", "https://example.test/v1")
    monkeypatch.setattr(cfg.settings, "llm_api_key", "FAKE_KEY_1234567890")
    monkeypatch.setattr(cfg.settings, "vision_model", "")

    class NeverCallClient:
        def __init__(self, *args, **kwargs):
            raise AssertionError("Không được gọi Groq khi endpoint không phải api.groq.com")

    monkeypatch.setattr(vision_mod.httpx, "AsyncClient", NeverCallClient)
    result = asyncio.run(
        extract_product_from_image(
            "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="
        )
    )
    assert result == {"ok": False, "reason": "vision_disabled"}
