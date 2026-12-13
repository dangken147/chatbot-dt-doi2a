"""Kiểm thử tích hợp Google Gemini Vision (:generateContent + X-goog-api-key + inline_data)."""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest

import app.config as cfg
import app.vision as vision_mod
from tests.test_end_to_end import isolated_env  # noqa: F401


class _FakeResponse:
    def __init__(self, status_code: int, payload: dict[str, Any]):
        self.status_code = status_code
        self._payload = payload
        self.text = json.dumps(payload, ensure_ascii=False)

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise httpx.HTTPStatusError("err", request=None, response=self)

    def json(self) -> dict[str, Any]:
        return self._payload


def test_gemini_vision_ocr_matches_sku_and_uses_x_goog_key(isolated_env, monkeypatch):
    client, db, _ = isolated_env
    db.upsert_products(
        [
            {
                "sku": "DT-YDP70",
                "barcode": "8936000012345",
                "name": "DTNest - Yến chưng đường phèn 70ml",
                "retail_price": 50000,
            }
        ]
    )

    captured: list[dict[str, Any]] = []

    class FakeAsyncClient:
        def __init__(self, *args, **kwargs):
            self.timeout = kwargs.get("timeout")

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        async def post(self, url: str, headers: dict[str, str] | None = None, json: dict[str, Any] | None = None):
            captured.append({"url": url, "headers": headers or {}, "json": json or {}, "timeout": self.timeout})
            return _FakeResponse(
                200,
                {
                    "candidates": [
                        {
                            "content": {
                                "parts": [
                                    {
                                        "text": '{"is_product_photo": true, "ocr_text": "8936000012345 Yen chung duong phen 70ml", "brand": "DTNest", "product_name": "Yến chưng đường phèn", "volume": "70ml", "barcode": "8936000012345", "confidence": "high"}'
                                    }
                                ]
                            }
                        }
                    ]
                },
            )

    monkeypatch.setattr(vision_mod.httpx, "AsyncClient", FakeAsyncClient)
    monkeypatch.setattr(cfg.settings, "llm_mode", "auto")
    monkeypatch.setattr(cfg.settings, "llm_base_url", "")
    monkeypatch.setattr(cfg.settings, "llm_api_key", "")
    monkeypatch.setattr(cfg.settings, "vision_base_url", "https://generativelanguage.googleapis.com/v1beta")
    monkeypatch.setattr(cfg.settings, "vision_api_key", "FAKE_GEMINI_KEY_1234567890")
    monkeypatch.setattr(cfg.settings, "vision_model", "gemini-flash-latest")

    tiny_png = (
        "data:image/png;base64,"
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="
    )
    r = client.post(
        "/api/chat",
        json={"user_id": "gem_u1", "message": "Mẫu này giá sao shop?", "image_url": tiny_png},
    )
    assert r.status_code == 200
    body = r.json()
    assert body["mode_used"] == "vision_sku_match"
    assert "DT-YDP70" in body["reply"]
    assert "50.000đ" in body["reply"]

    assert len(captured) == 1
    req = captured[0]
    assert req["url"] == "https://generativelanguage.googleapis.com/v1beta/models/gemini-flash-latest:generateContent"
    assert req["headers"].get("X-goog-api-key") == "FAKE_GEMINI_KEY_1234567890"
    parts = req["json"]["contents"][0]["parts"]
    assert parts[1]["inline_data"]["mime_type"] == "image/png"
    assert float(req["timeout"]) >= 25.0

    # Topology & test-vision cũng phải nhận active
    topo = client.get("/api/ai-topology").json()
    assert topo["ai_core"]["vision_llm"]["status"] == "active"

    tv = client.post("/api/settings/test-vision")
    assert tv.status_code == 200
    assert tv.json()["ok"] is True


def test_settings_masks_and_preserves_vision_api_key(isolated_env):
    client, _, _ = isolated_env
    res = client.put(
        "/api/settings",
        json={
            "VISION_BASE_URL": "https://generativelanguage.googleapis.com/v1beta",
            "VISION_MODEL": "gemini-flash-latest",
            "VISION_API_KEY": "FAKE_SECRET_GEMINI_XYZ9",
        },
    )
    assert res.status_code == 200
    s = res.json()
    assert s["VISION_BASE_URL"] == "https://generativelanguage.googleapis.com/v1beta"
    assert s["VISION_MODEL"] == "gemini-flash-latest"
    assert s["VISION_API_KEY_SET"] is True
    assert s["VISION_API_KEY"] == "FAKE••••XYZ9"

    # Lưu lại bằng chuỗi che -> key thật vẫn được giữ nguyên
    res2 = client.put(
        "/api/settings",
        json={
            "VISION_MODEL": "gemini-flash-latest",
            "VISION_API_KEY": s["VISION_API_KEY"],
        },
    )
    assert res2.status_code == 200
    assert cfg.settings.vision_api_key == "FAKE_SECRET_GEMINI_XYZ9"


def test_gemini_vision_api_failure_is_generic_and_never_leaks_key(isolated_env, monkeypatch):
    import asyncio

    from app.vision import extract_product_from_image

    client, _, _ = isolated_env
    _ = client
    fake_key = "FAKE_GEMINI_PRIVATE_KEY_9876"
    monkeypatch.setattr(cfg.settings, "llm_mode", "auto")
    monkeypatch.setattr(cfg.settings, "vision_base_url", "https://generativelanguage.googleapis.com/v1beta")
    monkeypatch.setattr(cfg.settings, "vision_api_key", fake_key)
    monkeypatch.setattr(cfg.settings, "vision_model", "gemini-flash-latest")

    class FailingClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        async def post(self, url, headers=None, json=None):
            raise httpx.ConnectError(f"request failed; key={headers['X-goog-api-key']}")

    monkeypatch.setattr(vision_mod.httpx, "AsyncClient", FailingClient)
    tiny_png = (
        "data:image/png;base64,"
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="
    )
    result = asyncio.run(extract_product_from_image(tiny_png))
    assert result == {"ok": False, "reason": "vision_api_failed"}
    assert fake_key not in json.dumps(result)


def test_gemini_vision_rejects_non_json_response(isolated_env, monkeypatch):
    import asyncio

    from app.vision import extract_product_from_image

    client, _, _ = isolated_env
    _ = client
    monkeypatch.setattr(cfg.settings, "llm_mode", "auto")
    monkeypatch.setattr(cfg.settings, "vision_base_url", "https://generativelanguage.googleapis.com/v1beta")
    monkeypatch.setattr(cfg.settings, "vision_api_key", "FAKE_GEMINI_KEY_1234567890")
    monkeypatch.setattr(cfg.settings, "vision_model", "gemini-flash-latest")

    class NonJsonResponse(_FakeResponse):
        def __init__(self):
            super().__init__(
                200,
                {"candidates": [{"content": {"parts": [{"text": "Không đọc được ảnh này."}]}}]},
            )

    class FakeAsyncClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        async def post(self, *args, **kwargs):
            return NonJsonResponse()

    monkeypatch.setattr(vision_mod.httpx, "AsyncClient", FakeAsyncClient)
    tiny_png = (
        "data:image/png;base64,"
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="
    )
    result = asyncio.run(extract_product_from_image(tiny_png))
    assert result == {"ok": False, "reason": "vision_non_json"}


def test_gemini_vision_rejects_non_google_or_http_endpoint(isolated_env, monkeypatch):
    import asyncio

    from app.vision import extract_product_from_image

    client, _, _ = isolated_env
    _ = client
    monkeypatch.setattr(cfg.settings, "llm_mode", "auto")
    monkeypatch.setattr(cfg.settings, "vision_base_url", "http://attacker.example/v1beta")
    monkeypatch.setattr(cfg.settings, "vision_api_key", "FAKE_GEMINI_KEY_1234567890")
    monkeypatch.setattr(cfg.settings, "vision_model", "gemini-flash-latest")

    class NeverCallClient:
        def __init__(self, *args, **kwargs):
            raise AssertionError("Không được gửi API key tới endpoint không tin cậy")

    monkeypatch.setattr(vision_mod.httpx, "AsyncClient", NeverCallClient)
    tiny_png = (
        "data:image/png;base64,"
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="
    )
    result = asyncio.run(extract_product_from_image(tiny_png))
    assert result == {"ok": False, "reason": "vision_invalid_endpoint"}


def test_gemini_vision_respects_global_offline_kill_switch(isolated_env, monkeypatch):
    import asyncio

    from app.vision import extract_product_from_image

    client, _, _ = isolated_env
    _ = client
    monkeypatch.setattr(cfg.settings, "llm_mode", "offline")
    monkeypatch.setattr(cfg.settings, "vision_base_url", "https://generativelanguage.googleapis.com/v1beta")
    monkeypatch.setattr(cfg.settings, "vision_api_key", "FAKE_GEMINI_KEY_1234567890")
    monkeypatch.setattr(cfg.settings, "vision_model", "gemini-flash-latest")

    class NeverCallClient:
        def __init__(self, *args, **kwargs):
            raise AssertionError("Không được gọi mạng ở chế độ offline")

    monkeypatch.setattr(vision_mod.httpx, "AsyncClient", NeverCallClient)
    result = asyncio.run(extract_product_from_image("data:image/png;base64,not-used"))
    assert result == {"ok": False, "reason": "vision_disabled"}
