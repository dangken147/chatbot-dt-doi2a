"""Kiểm thử upload ảnh multipart trong tab Lịch sử chat & Vận hành.

Dùng isolated_env và mock engine.chat để đảm bảo file được xác thực, chuyển sang
Data URL đúng định dạng và không gọi Vision/network hay ghi ảnh xuống đĩa.
"""

from __future__ import annotations

import base64

from tests.test_end_to_end import isolated_env  # noqa: F401

TINY_PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="
)


def test_chat_image_multipart_validates_and_forwards_without_persisting_file(
    isolated_env, monkeypatch
):
    client, _, engine = isolated_env
    captured: dict = {}

    async def fake_chat(**kwargs):
        captured.update(kwargs)
        return {
            "reply": "Dạ em đã nhận ảnh.",
            "intent": "product_price_recommend",
            "mode_used": "vision_sku_match",
            "latency_ms": 4,
            "cards": [],
            "order_saved": None,
            "support_saved": None,
            "order_active": False,
        }

    monkeypatch.setattr(engine, "chat", fake_chat)
    response = client.post(
        "/api/chat/image",
        data={
            "user_id": "upload_test_user",
            "message": "Mẫu này là sản phẩm nào?",
            "channel": "web",
            "dry_run": "false",
        },
        files={"image": ("tiny.png", TINY_PNG, "image/png")},
    )

    assert response.status_code == 200, response.text
    assert response.json()["mode_used"] == "vision_sku_match"
    assert captured["user_id"] == "upload_test_user"
    assert captured["message"] == "Mẫu này là sản phẩm nào?"
    assert captured["channel"] == "web"
    assert captured["dry_run"] is False
    assert len(captured["image_urls"]) == 1
    assert captured["image_urls"][0].startswith("data:image/png;base64,")
    encoded = captured["image_urls"][0].split(",", 1)[1]
    assert base64.b64decode(encoded) == TINY_PNG


def test_chat_image_multipart_rejects_mime_mismatch(isolated_env, monkeypatch):
    client, _, engine = isolated_env

    async def unexpected_chat(**kwargs):
        raise AssertionError("Không được gọi engine khi MIME khai báo không khớp nội dung")

    monkeypatch.setattr(engine, "chat", unexpected_chat)
    response = client.post(
        "/api/chat/image",
        data={"user_id": "mime_test"},
        files={"image": ("not-jpeg.jpg", TINY_PNG, "image/jpeg")},
    )
    assert response.status_code == 415
    assert "không khớp" in response.json()["detail"].lower()


def test_chat_image_multipart_rejects_oversize_file(isolated_env, monkeypatch):
    client, _, engine = isolated_env

    async def unexpected_chat(**kwargs):
        raise AssertionError("Ảnh quá cỡ không được chuyển vào engine")

    monkeypatch.setattr(engine, "chat", unexpected_chat)
    oversized = b"\x89PNG\r\n\x1a\n" + b"0" * (4 * 1024 * 1024)
    response = client.post(
        "/api/chat/image",
        data={"user_id": "oversize_test"},
        files={"image": ("large.png", oversized, "image/png")},
    )
    assert response.status_code == 413
    assert "4 MB" in response.json()["detail"]


def test_chat_image_multipart_rejects_non_image_payload(isolated_env, monkeypatch):
    client, _, engine = isolated_env

    async def unexpected_chat(**kwargs):
        raise AssertionError("Payload không phải ảnh không được chuyển vào engine")

    monkeypatch.setattr(engine, "chat", unexpected_chat)
    response = client.post(
        "/api/chat/image",
        data={"user_id": "invalid_test"},
        files={"image": ("document.bin", b"not an image", "image/png")},
    )
    assert response.status_code == 415
