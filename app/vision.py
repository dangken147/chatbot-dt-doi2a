"""Đọc chữ & mã vạch trên ảnh sản phẩm (Vision OCR -> JSON) với chốt chặn SSRF & giới hạn 4MB."""

from __future__ import annotations

import base64
import ipaddress
import json
import re
import socket
from typing import Any
from urllib.parse import urljoin, urlparse

import httpx

from app.config import settings

MAX_IMAGE_BYTES = 4 * 1024 * 1024
ALLOWED_IMAGE_MIMES = {"image/jpeg", "image/png", "image/webp"}

_DATA_URL_RE = re.compile(
    r"^data:(image/(?:jpeg|jpg|png|webp));base64,([A-Za-z0-9+/=\s]+)$",
    re.IGNORECASE,
)


def _is_safe_public_url(url: str) -> tuple[bool, str]:
    """Chặn SSRF: chỉ cho phép URL HTTPS trỏ tới IP public hợp lệ."""
    try:
        parsed = urlparse((url or "").strip())
    except Exception:
        return False, "invalid_url"

    if parsed.scheme.lower() != "https":
        return False, "only_https_allowed"

    host = (parsed.hostname or "").strip().lower()
    if not host or host == "localhost" or host.endswith(".local"):
        return False, "blocked_local_host"

    try:
        ip_obj = ipaddress.ip_address(host)
        if not ip_obj.is_global:
            return False, "blocked_private_ip"
        return True, "ok"
    except ValueError:
        pass

    try:
        infos = socket.getaddrinfo(host, None)
    except OSError:
        return False, "dns_resolve_failed"

    if not infos:
        return False, "dns_empty"

    for info in infos:
        ip_raw = str(info[4][0]).split("%")[0]
        try:
            ip_obj = ipaddress.ip_address(ip_raw)
        except ValueError:
            return False, "invalid_resolved_ip"
        if not ip_obj.is_global:
            return False, "blocked_private_ip"

    return True, "ok"


async def fetch_image_as_data_url(
    image_source: str, max_bytes: int = MAX_IMAGE_BYTES
) -> tuple[str | None, str]:
    """Chuyển URL HTTPS an toàn hoặc data URL thành data URL base64 <= 4MB."""
    src = (image_source or "").strip()
    if not src:
        return None, "empty_image"

    if src.lower().startswith("data:"):
        m = _DATA_URL_RE.match(src)
        if not m:
            return None, "unsupported_data_url"
        mime = m.group(1).lower()
        if mime == "image/jpg":
            mime = "image/jpeg"
        b64_body = re.sub(r"\s+", "", m.group(2))
        try:
            raw = base64.b64decode(b64_body, validate=True)
        except Exception:
            return None, "invalid_base64"
        if not raw or len(raw) > max_bytes:
            return None, "image_too_large"
        clean_b64 = base64.b64encode(raw).decode("ascii")
        return f"data:{mime};base64,{clean_b64}", "ok"

    current_url = src
    try:
        async with httpx.AsyncClient(timeout=8.0, follow_redirects=False) as client:
            for _ in range(3):
                safe, reason = _is_safe_public_url(current_url)
                if not safe:
                    return None, reason
                resp = await client.get(current_url)
                if resp.status_code in {301, 302, 303, 307, 308}:
                    loc = (resp.headers.get("location") or "").strip()
                    if not loc:
                        return None, "empty_redirect"
                    current_url = urljoin(current_url, loc)
                    continue
                if resp.status_code != 200:
                    return None, f"http_{resp.status_code}"
                ctype = (resp.headers.get("content-type") or "").split(";")[0].strip().lower()
                if ctype == "image/jpg":
                    ctype = "image/jpeg"
                if ctype not in ALLOWED_IMAGE_MIMES:
                    return None, f"unsupported_mime:{ctype or 'unknown'}"
                raw = resp.content
                if not raw or len(raw) > max_bytes:
                    return None, "image_too_large"
                b64 = base64.b64encode(raw).decode("ascii")
                return f"data:{ctype};base64,{b64}", "ok"
            return None, "too_many_redirects"
    except Exception:
        return None, "image_fetch_failed"


async def extract_product_from_image(
    image_source: str, user_caption: str = ""
) -> dict[str, Any]:
    """Chỉ dùng Vision AI đọc chữ/mã vạch trên bao bì (OCR JSON) — tuyệt đối không tự đoán giá."""
    model = settings.effective_vision_model
    if settings.llm_mode == "offline" or not settings.has_openai_config or not model:
        return {"ok": False, "reason": "vision_disabled"}

    data_url, err = await fetch_image_as_data_url(image_source)
    if not data_url:
        return {"ok": False, "reason": err}

    prompt = (
        "Bạn là bộ đọc chữ trên bao bì (OCR). Chỉ nhìn ảnh và trích xuất thông tin in trên sản phẩm thành JSON thuần "
        '(không thêm giải thích hay giá bán): '
        '{"is_product_photo": bool, "ocr_text": str, "brand": str, "product_name": str, '
        '"volume": str, "barcode": str, "confidence": "high"|"medium"|"low"}. '
        "Nếu ảnh mờ, không có chữ sản phẩm hoặc không phải ảnh sản phẩm, đặt is_product_photo=false và confidence='low'."
    )
    user_parts: list[dict[str, Any]] = [
        {"type": "text", "text": f"Chú thích khách gửi kèm: {user_caption or '(không có)'}"},
        {"type": "image_url", "image_url": {"url": data_url}},
    ]
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": prompt},
            {"role": "user", "content": user_parts},
        ],
        "temperature": 0.0,
        "max_tokens": 260,
    }
    endpoint = f"{settings.llm_base_url}/chat/completions"
    headers = {
        "Authorization": f"Bearer {settings.llm_api_key}",
        "Content-Type": "application/json",
    }

    try:
        async with httpx.AsyncClient(timeout=max(float(settings.llm_timeout_sec or 8.0), 10.0)) as client:
            resp = await client.post(endpoint, headers=headers, json=payload)
            resp.raise_for_status()
            data = resp.json()
            raw_content = (
                data.get("choices", [{}])[0]
                .get("message", {})
                .get("content", "")
                .strip()
            )
            m = re.search(r"\{[\s\S]*\}", raw_content)
            if not m:
                return {"ok": False, "reason": "vision_non_json"}
            parsed = json.loads(m.group(0))
            if not isinstance(parsed, dict):
                return {"ok": False, "reason": "vision_invalid_json"}
            return {
                "ok": True,
                "is_product_photo": bool(parsed.get("is_product_photo", True)),
                "ocr_text": str(parsed.get("ocr_text") or "").strip(),
                "brand": str(parsed.get("brand") or "").strip(),
                "product_name": str(parsed.get("product_name") or "").strip(),
                "volume": str(parsed.get("volume") or "").strip(),
                "barcode": re.sub(r"\s+", "", str(parsed.get("barcode") or "").strip()),
                "confidence": str(parsed.get("confidence") or "medium").strip().lower(),
            }
    except Exception:
        return {"ok": False, "reason": "vision_api_failed"}
