"""Client gọi API Model 4B chuẩn OpenAI qua httpx, tự fallback Offline Hybrid nếu timeout/lỗi."""

from __future__ import annotations

from typing import Any

import httpx

from app.config import load_bot_identity, load_system_prompt, settings


async def generate_llm_reply(
    user_message: str,
    context_block: str,
    history: list[dict[str, str]],
    draft_answer: str,
) -> tuple[str, str]:
    """
    Trả về (reply_text, mode_used).
    mode_used = 'live_llm' nếu gọi thành công API 4B; ngược lại 'offline_hybrid'.
    """
    if settings.llm_mode == "offline" or not settings.has_live_llm_config:
        return draft_answer, "offline_hybrid"

    identity = load_bot_identity()
    system_prompt = load_system_prompt()
    messages: list[dict[str, str]] = [
        {
            "role": "system",
            "content": (
                f"{system_prompt}\n\n"
                f"[DANH XƯNG & VĂN PHONG ĐANG CẤU HÌNH]\n"
                f"- Tên thương hiệu: {identity['brand_name']}\n"
                f"- Giọng điệu: {identity['tone_style']}\n"
                f"- Điều chỉnh theo đối tượng: {identity['persona_rules']}\n\n"
                f"[KHO KIẾN THỨC CHỈ ĐƯỢC DÙNG — KHÔNG TỰ BỊA THÊM]\n"
                f"{context_block}\n\n"
                f"[GỢI Ý CÂU TRẢ LỜI CHUẨN ĐÃ TÍNH SẴN]\n"
                f"{draft_answer}\n\n"
                "Hãy diễn đạt lại thật tự nhiên, ngắn gọn đúng 2-3 câu, giữ NGUYÊN 100% mọi con số giá, mã SKU, diện tích và lưu ý an toàn."
            ),
        }
    ]
    # Chỉ đưa tối đa 3 lượt hội thoại gần nhất để không tràn context model 4B
    for msg in history[-6:]:
        messages.append({"role": msg["role"], "content": msg["content"]})
    messages.append({"role": "user", "content": user_message})

    endpoint = f"{settings.llm_base_url}/chat/completions"
    headers = {
        "Authorization": f"Bearer {settings.llm_api_key}",
        "Content-Type": "application/json",
    }
    payload: dict[str, Any] = {
        "model": settings.llm_model,
        "messages": messages,
        "temperature": 0.3,
        "max_tokens": 260,
    }

    try:
        async with httpx.AsyncClient(timeout=settings.llm_timeout_sec) as client:
            resp = await client.post(endpoint, headers=headers, json=payload)
            resp.raise_for_status()
            data = resp.json()
            text = (
                data.get("choices", [{}])[0]
                .get("message", {})
                .get("content", "")
                .strip()
            )
            if text:
                return text, "live_llm"
    except Exception:
        # Không bao giờ im ngang (T18): tự động rơi êm về Offline Hybrid
        pass

    return draft_answer, "offline_hybrid"
