"""Client Zalo Bot Platform (bot-api.zaloplatforms.com).

Chỉ dùng Bot Token; tuyệt đối không ghi token ra log hay phản hồi API.
Webhook xác thực bằng header ``X-Bot-Api-Secret-Token`` do Zalo gửi kèm.
"""

from __future__ import annotations

import hmac
import mimetypes
import re
from pathlib import Path
from typing import Any

import httpx

from app.config import settings

API_BASE = "https://bot-api.zaloplatforms.com"
MAX_TEXT_LEN = 2000
TEXT_CHUNK_LEN = 1900
TEXT_EVENTS = {"message.text.received"}
IMAGE_EVENTS = {"message.image.received"}
SUPPORTED_EVENTS = TEXT_EVENTS | IMAGE_EVENTS


class ZaloBotError(RuntimeError):
    """Lỗi gọi Zalo Bot API, thông điệp đã được làm sạch (không chứa token)."""


def api_url(method: str, token: str | None = None) -> str:
    bot_token = (token or settings.zalo_bot_token).strip()
    return f"{API_BASE}/bot{bot_token}/{method.lstrip('/')}"


async def call_api(
    method: str, payload: dict[str, Any] | None = None, timeout: float = 10.0
) -> dict[str, Any]:
    bot_token = settings.zalo_bot_token
    if not bot_token:
        raise ZaloBotError("Chưa cấu hình ZALO_BOT_TOKEN.")

    try:
        async with httpx.AsyncClient(timeout=timeout) as client:
            resp = await client.post(api_url(method, bot_token), json=payload or {})
    except httpx.HTTPError:
        raise ZaloBotError("Không kết nối được tới Zalo Bot API.") from None

    try:
        data = resp.json()
    except ValueError:
        raise ZaloBotError(
            f"Zalo Bot trả về dữ liệu không hợp lệ (HTTP {resp.status_code})."
        ) from None

    if not isinstance(data, dict):
        raise ZaloBotError("Zalo Bot trả về dữ liệu không hợp lệ.")
    if resp.status_code >= 400 or not data.get("ok"):
        code = data.get("error_code")
        desc = (
            data.get("description")
            or data.get("message")
            or f"HTTP {resp.status_code}"
        )
        prefix = f"mã {code}: " if code not in (None, "") else ""
        raise ZaloBotError(f"Zalo Bot API lỗi {prefix}{desc}")
    return data


async def get_me() -> dict[str, Any]:
    """Kiểm tra Bot Token; trả thông tin bot nếu token hợp lệ."""
    return await call_api("getMe")


async def send_text(chat_id: str, text: str) -> dict[str, Any]:
    """Gửi văn bản, tự chia nhỏ nếu dài quá giới hạn 2000 ký tự của Zalo."""
    target = (chat_id or "").strip()
    if not target:
        raise ZaloBotError("Thiếu chat_id để gửi tin Zalo.")
    chunks = split_text(text)
    if not chunks:
        raise ZaloBotError("Nội dung trả lời rỗng, không gửi Zalo.")

    last: dict[str, Any] = {}
    for chunk in chunks:
        last = await call_api("sendMessage", {"chat_id": target, "text": chunk})
    return last


async def send_photo(chat_id: str, photo_url: str, caption: str = "") -> dict[str, Any]:
    """Gửi ảnh theo URL HTTPS công khai qua Zalo Bot Platform (/sendPhoto)."""
    target = (chat_id or "").strip()
    url = (photo_url or "").strip()
    if not target:
        raise ZaloBotError("Thiếu chat_id để gửi ảnh Zalo.")
    if not url:
        raise ZaloBotError("Thiếu URL ảnh để gửi Zalo.")
    payload: dict[str, Any] = {"chat_id": target, "photo": url}
    clean_caption = (caption or "").strip()[:MAX_TEXT_LEN]
    if clean_caption:
        payload["caption"] = clean_caption
    return await call_api("sendPhoto", payload)


async def send_photo_file(
    chat_id: str, file_path: Path | str, caption: str = "", timeout: float = 15.0
) -> dict[str, Any]:
    """Tải trực tiếp file ảnh local lên Zalo Bot API (/sendPhoto multipart/form-data, hỗ trợ tối đa 10MB)."""
    bot_token = settings.zalo_bot_token
    if not bot_token:
        raise ZaloBotError("Chưa cấu hình ZALO_BOT_TOKEN.")
    target = (chat_id or "").strip()
    if not target:
        raise ZaloBotError("Thiếu chat_id để gửi ảnh Zalo.")
    path = Path(file_path)
    if not path.is_file():
        raise ZaloBotError("Không tìm thấy tệp ảnh sản phẩm để gửi Zalo.")
    mime = mimetypes.guess_type(path.name)[0] or "image/jpeg"
    if mime not in {"image/jpeg", "image/png", "image/webp"}:
        mime = "image/jpeg"
    form_data: dict[str, str] = {"chat_id": target}
    clean_caption = (caption or "").strip()[:MAX_TEXT_LEN]
    if clean_caption:
        form_data["caption"] = clean_caption
    try:
        file_bytes = path.read_bytes()
        async with httpx.AsyncClient(timeout=timeout) as client:
            resp = await client.post(
                api_url("sendPhoto", bot_token),
                data=form_data,
                files={"photo": (path.name, file_bytes, mime)},
            )
    except (httpx.HTTPError, OSError):
        raise ZaloBotError("Không tải được ảnh lên Zalo Bot API.") from None
    try:
        data = resp.json()
    except ValueError:
        raise ZaloBotError(
            f"Zalo Bot trả về dữ liệu không hợp lệ (HTTP {resp.status_code})."
        ) from None
    if not isinstance(data, dict):
        raise ZaloBotError("Zalo Bot trả về dữ liệu không hợp lệ.")
    if resp.status_code >= 400 or not data.get("ok"):
        code = data.get("error_code")
        desc = (
            data.get("description")
            or data.get("message")
            or f"HTTP {resp.status_code}"
        )
        prefix = f"mã {code}: " if code not in (None, "") else ""
        raise ZaloBotError(f"Zalo Bot API lỗi {prefix}{desc}")
    return data


def split_text(text: str) -> list[str]:
    remaining = (text or "").strip()
    if not remaining:
        return []
    chunks: list[str] = []
    while len(remaining) > MAX_TEXT_LEN:
        cut = remaining.rfind("\n", 0, TEXT_CHUNK_LEN)
        if cut < TEXT_CHUNK_LEN // 2:
            cut = remaining.rfind(" ", 0, TEXT_CHUNK_LEN)
        if cut <= 0:
            cut = TEXT_CHUNK_LEN
        chunk = remaining[:cut].rstrip()
        if chunk:
            chunks.append(chunk)
        remaining = remaining[cut:].lstrip()
    if remaining:
        chunks.append(remaining)
    return chunks


async def set_webhook(url: str, secret_token: str) -> dict[str, Any]:
    return await call_api(
        "setWebhook", {"url": url.strip(), "secret_token": secret_token}
    )


async def delete_webhook() -> dict[str, Any]:
    return await call_api("deleteWebhook")


async def get_webhook_info() -> dict[str, Any]:
    return await call_api("getWebhookInfo")


async def test_webhook() -> dict[str, Any]:
    return await call_api("testWebhook")


def verify_webhook_secret(header_value: str | None) -> bool:
    """So khớp hằng thời gian header Zalo gửi với secret đã cấu hình."""
    expected = settings.zalo_bot_webhook_secret
    if not expected:
        return False
    return hmac.compare_digest((header_value or "").strip(), expected)


def normalize_update(body: dict[str, Any]) -> dict[str, Any]:
    """Chuẩn hóa payload webhook/getUpdates của Zalo Bot về dạng phẳng."""
    event_name = str(body.get("event_name") or "").strip()
    message = body.get("message") if isinstance(body.get("message"), dict) else {}
    chat = message.get("chat") if isinstance(message.get("chat"), dict) else {}
    sender = message.get("from") if isinstance(message.get("from"), dict) else {}

    text = str(message.get("text") or message.get("caption") or "").strip()
    photo_url = str(message.get("photo_url") or "").strip()
    image_urls = [photo_url] if photo_url else []

    # getUpdates/update dạng Telegram không có event_name: suy luận từ nội dung.
    if not event_name and (text or image_urls):
        event_name = "message.image.received" if image_urls else "message.text.received"

    return {
        "event_name": event_name,
        "message_id": str(message.get("message_id") or "").strip(),
        "chat_id": str(chat.get("id") or "").strip(),
        "chat_type": str(chat.get("chat_type") or "").strip(),
        "user_id": str(sender.get("id") or "").strip(),
        "display_name": str(sender.get("display_name") or "").strip(),
        "is_bot": bool(sender.get("is_bot")),
        "text": text,
        "image_urls": image_urls,
        "supported": event_name in SUPPORTED_EVENTS,
    }


def build_simulated_update(
    chat_id: str, text: str, image_url: str = ""
) -> dict[str, Any]:
    clean_chat = (chat_id or "").strip() or "test_zalo_chat"
    clean_text = (text or "").strip()
    clean_image = (image_url or "").strip()
    event_name = "message.image.received" if clean_image else "message.text.received"
    message: dict[str, Any] = {
        "message_id": "zalo_simulated_local",
        "date": 0,
        "message_type": "CHAT_PHOTO" if clean_image else "CHAT_TEXT",
        "from": {"id": clean_chat, "display_name": "Khách Zalo", "is_bot": False},
        "chat": {"id": clean_chat, "chat_type": "PRIVATE"},
    }
    if clean_image:
        message["photo_url"] = clean_image
        if clean_text:
            message["caption"] = clean_text
    else:
        message["text"] = clean_text
    return {"event_name": event_name, "message": message}


def safe_bot_name(payload: dict[str, Any]) -> tuple[str, str]:
    result = payload.get("result") if isinstance(payload.get("result"), dict) else {}
    bot_id = str(result.get("id") or "")
    name = str(
        result.get("account_name")
        or result.get("name")
        or result.get("display_name")
        or ""
    )
    return bot_id, name
