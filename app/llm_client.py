"""Client gọi API Model 4B chuẩn OpenAI + Bộ Hậu Kiểm Chống Bịa (Output Verifier) & <reminder> đáy prompt."""

from __future__ import annotations

import re
from typing import Any

import httpx

from app.config import load_bot_identity, load_system_prompt, settings
from app.pricing import normalize_text

MAX_LLM_REPLY_CHARS = 450

_REASONING_MODEL_HINTS = ("gpt-oss", "deepseek-r1", "qwq", "thinking", "/o1", "/o3")


def is_reasoning_model(model_name: str) -> bool:
    low = (model_name or "").strip().lower()
    return any(h in low for h in _REASONING_MODEL_HINTS) or low.startswith(("o1", "o3"))


def build_llm_payload(
    model: str,
    messages: list[dict[str, str]],
    max_tokens: int = 220,
    temperature: float = 0.1,
) -> dict[str, Any]:
    """Dựng payload OpenAI-compatible; tự động tối ưu cho reasoning model (gpt-oss, r1...) tránh rỗng content."""
    reasoning = is_reasoning_model(model)
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max(max_tokens, 512) if reasoning else max_tokens,
    }
    if reasoning:
        payload["reasoning_effort"] = "low"
    return payload

UNSAFE_MEDICAL_PHRASES = (
    "chua khoi",
    "tri dut diem",
    "khoi benh",
    "dac tri",
    "thay the thuoc",
)

PROMO_CLAIM_PHRASES = (
    "freeship",
    "mien phi ship",
    "mien phi giao",
    "tang kem",
    "mua 1 tang 1",
    "mua 2 tang 1",
)

_NUM_UNIT_RE = re.compile(
    r"\b(\d+(?:[.,]\d+)*)\s*(k|d|dong|vnd|%|ha|ml|g|gr|kg)?\b",
    re.IGNORECASE,
)


def _extract_canonical_numbers(text: str) -> set[str]:
    """Trích các con số định lượng chuẩn hóa (60.000 -> 60000, 60k -> 60000, 9,81 -> 9.81)."""
    norm = normalize_text(text)
    nums: set[str] = set()
    for m in _NUM_UNIT_RE.finditer(norm):
        raw_num = m.group(1)
        unit = (m.group(2) or "").lower()

        # Xử lý dạng nghìn đồng kiểu 60k -> 60000
        if unit == "k" and raw_num.isdigit():
            nums.add(str(int(raw_num) * 1000))
            nums.add(raw_num)
            continue

        # Dạng ngăn cách hàng nghìn: 60.000 hoặc 1.200.000
        if re.fullmatch(r"\d{1,3}(?:\.\d{3})+", raw_num):
            nums.add(raw_num.replace(".", ""))
            continue

        # Dạng thập phân: 9,81 hoặc 9.81
        canonical = raw_num.replace(",", ".")
        try:
            val = float(canonical)
        except ValueError:
            continue

        # Bỏ qua số đếm nhỏ 1-9 không đi kèm đơn vị (VD: "2 lựa chọn", "3 câu")
        if not unit and val.is_integer() and 0 <= int(val) <= 9:
            continue

        nums.add(str(int(val)) if val.is_integer() else canonical)
    return nums


def verify_llm_output(candidate: str, allowed_source: str) -> tuple[bool, str]:
    """
    Hậu kiểm câu trả lời của Model 4B trước khi gửi cho khách:
    1. Không rỗng và không dài lan man (> 450 ký tự).
    2. Không chứa cam kết y tế nguy hiểm ở dạng khẳng định.
    3. Không tự bịa ưu đãi/freeship không có trong nguồn.
    4. 100% con số định lượng trong câu trả lời phải tồn tại trong nguồn cho phép.
    """
    text = (candidate or "").strip()
    if not text:
        return False, "empty_output"
    if len(text) > MAX_LLM_REPLY_CHARS:
        return False, "too_long"

    norm_cand = normalize_text(text)
    norm_src = normalize_text(allowed_source)

    for phrase in UNSAFE_MEDICAL_PHRASES:
        idx = norm_cand.find(phrase)
        if idx != -1:
            prefix = norm_cand[max(0, idx - 24) : idx]
            if "khong" not in prefix and "chua" not in prefix:
                return False, f"unsafe_medical:{phrase}"

    for promo in PROMO_CLAIM_PHRASES:
        if promo in norm_cand and promo not in norm_src:
            idx = norm_cand.find(promo)
            prefix = norm_cand[max(0, idx - 20) : idx]
            if "khong" not in prefix and "chua" not in prefix:
                return False, f"hallucinated_promo:{promo}"

    cand_nums = _extract_canonical_numbers(text)
    if cand_nums:
        src_nums = _extract_canonical_numbers(allowed_source)
        # Bổ sung cả dạng bỏ dấu chấm/phẩy thô để không chặn nhầm số điện thoại/mã số
        src_digits = re.sub(r"[.,\s]", "", norm_src)
        for num in cand_nums:
            if num not in src_nums and num not in src_digits:
                return False, f"unverified_number:{num}"

    return True, "ok"


async def generate_llm_reply(
    user_message: str,
    context_block: str,
    history: list[dict[str, str]],
    draft_answer: str,
    session_summary: str = "",
) -> tuple[str, str]:
    """
    Trả về (reply_text, mode_used).
    - 'live_llm'          : Model 4B trả lời và vượt qua Output Verifier.
    - 'verified_fallback' : Model 4B trả lời nhưng bịa số/từ cấm/dài dòng -> dùng draft_answer an toàn.
    - 'offline_hybrid'    : Chưa cấu hình API 4B hoặc API lỗi/timeout.
    """
    if settings.llm_mode == "offline" or not settings.has_live_llm_config:
        return draft_answer, "offline_hybrid"

    identity = load_bot_identity()
    system_prompt = load_system_prompt()

    sys_parts: list[str] = []
    if system_prompt:
        sys_parts.append(system_prompt)
    else:
        brand = identity.get("brand_name") or "cửa hàng"
        sys_parts.append(
            f"Bạn là Trợ lý AI tư vấn khách hàng của {brand}. Chỉ trả lời dựa trên kho dữ liệu cung cấp, không tự bịa."
        )

    ident_lines = [
        f"- Tên thương hiệu: {identity['brand_name']}" if identity.get("brand_name") else "",
        f"- Giọng điệu: {identity['tone_style']}" if identity.get("tone_style") else "",
        f"- Điều chỉnh theo đối tượng: {identity['persona_rules']}" if identity.get("persona_rules") else "",
    ]
    ident_block = "\n".join(line for line in ident_lines if line)
    if ident_block:
        sys_parts.append(f"[DANH XƯNG & VĂN PHONG]\n{ident_block}")

    if session_summary:
        sys_parts.append(f"[TÓM TẮT NGỮ CẢNH ĐÃ NÉN]\n{session_summary}")

    if context_block:
        sys_parts.append(f"[DỮ LIỆU ĐÚNG NHÁNH — CHỈ ĐƯỢC DÙNG]\n{context_block}")

    sys_parts.append(f"[CÂU TRẢ LỜI GỢI Ý ĐÃ KIỂM CHỨNG]\n{draft_answer}")

    messages: list[dict[str, str]] = [{"role": "system", "content": "\n\n".join(sys_parts)}]
    # Chỉ giữ số tin gần nhất theo cấu hình compact_keep_recent để chống dính giá cũ ở model nhỏ
    keep_n = max(2, int(settings.compact_keep_recent or 4))
    for msg in history[-keep_n:]:
        messages.append({"role": msg["role"], "content": msg["content"]})

    # Ghim <reminder> ở đáy prompt để chống quên luật ở model nhỏ (Lost-in-the-Middle)
    reminder = (
        "\n\n<reminder>\n"
        "1. Giữ nguyên 100% mọi con số giá, mã SKU và lưu ý an toàn từ dữ liệu cung cấp.\n"
        "2. Tuyệt đối không bịa thêm freeship, khuyến mãi hay công dụng chữa bệnh.\n"
        "3. Trả lời tối đa 3 câu ngắn gọn, tự nhiên.\n"
        "</reminder>"
    )
    messages.append({"role": "user", "content": f"{user_message}{reminder}"})

    endpoint = f"{settings.llm_base_url}/chat/completions"
    headers = {
        "Authorization": f"Bearer {settings.llm_api_key}",
        "Content-Type": "application/json",
    }
    payload = build_llm_payload(
        model=settings.llm_model,
        messages=messages,
        max_tokens=220,
        temperature=0.1,
    )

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
                allowed = f"{context_block}\n{draft_answer}\n{session_summary}"
                ok, _ = verify_llm_output(text, allowed)
                if ok:
                    return text, "live_llm"
                return draft_answer, "verified_fallback"
    except Exception:
        # Không bao giờ im ngang: tự động rơi êm về Offline Hybrid
        pass

    return draft_answer, "offline_hybrid"
