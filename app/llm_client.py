"""Client gọi API Model 4B chuẩn OpenAI + Bộ Hậu Kiểm Chống Bịa (Output Verifier) & <reminder> đáy prompt."""

from __future__ import annotations

import re
from typing import Any

import httpx

from app.config import load_bot_identity, load_system_prompt, settings
from app.pricing import normalize_text
from app.pronoun import build_region_style_rule

MAX_LLM_REPLY_CHARS = 450
SKU_TOKEN_RE = re.compile(r"\b[A-Z]{2,}(?:-[A-Z0-9]+)*\d[A-Z0-9]*\b|\b[A-Z]+\d+[A-Z0-9]*\b")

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
    r"\b(\d+(?:[.,]\d+)*)\s*(k|d|dong|vnd|%|ha|ml|g|gr|kg|trieu|tr|ty|ti)?\b",
    re.IGNORECASE,
)


def _extract_canonical_numbers(text: str) -> set[str]:
    """Trích các con số định lượng chuẩn hóa (60.000 -> 60000, 60k -> 60000, 200 tỷ -> 200000000000)."""
    norm = normalize_text(text)
    nums: set[str] = set()
    for m in _NUM_UNIT_RE.finditer(norm):
        raw_num = m.group(1)
        unit = (m.group(2) or "").lower()

        # Xử lý dạng triệu / tỷ (200 tỷ -> 200000000000) để không nhầm với 200
        if unit in {"trieu", "tr", "ty", "ti"}:
            mult = 1_000_000_000 if unit in {"ty", "ti"} else 1_000_000
            try:
                val = float(raw_num.replace(",", "."))
                nums.add(str(int(round(val * mult))))
                continue
            except ValueError:
                pass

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


def verify_llm_output(
    candidate: str, allowed_source: str, extra_sku_source: str = ""
) -> tuple[bool, str]:
    """
    Hậu kiểm câu trả lời của Model 4B trước khi gửi cho khách:
    1. Không rỗng và không dài lan man (> 450 ký tự).
    2. Không chứa cam kết y tế nguy hiểm ở dạng khẳng định.
    3. Không tự bịa ưu đãi/freeship không có trong nguồn.
    4. 100% con số định lượng trong câu trả lời phải tồn tại trong nguồn cho phép.
    5. Mọi mã SKU/sản phẩm in hoa kèm số phải tồn tại trong nguồn hoặc tin nhắn khách gửi.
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
        # Chỉ fallback so chuỗi số dài >= 6 chữ số (Hotline, MST, barcode); không khớp chuỗi con với số ngắn như "200" trong "320000"
        src_long_tokens = {
            re.sub(r"[.\-\s]", "", m)
            for m in re.findall(r"\d[\d.\-\s]{5,}\d", norm_src)
        }
        for num in cand_nums:
            in_long = len(num) >= 6 and any(num == tok or num in tok for tok in src_long_tokens)
            if num not in src_nums and not in_long:
                return False, f"unverified_number:{num}"

    sku_src = f"{allowed_source}\n{extra_sku_source}".replace("\u2011", "-").upper()
    for tok in SKU_TOKEN_RE.findall(text.replace("\u2011", "-")):
        if tok.upper() not in sku_src:
            return False, f"unverified_sku:{tok}"

    return True, "ok"


def strip_markdown(text: str) -> str:
    """Loại bỏ ký tự định dạng Markdown (**, *, _, ~~, #, `) để hiển thị văn bản thuần sạch trên Messenger."""
    s = (text or "").strip()
    if not s:
        return ""
    s = re.sub(r"\[([^\]]+)\]\((https?://[^)]+)\)", r"\1 (\2)", s)
    s = re.sub(r"(?m)^\s*#{1,6}\s+", "", s)
    s = re.sub(r"(?m)^(\s*)\*\s+", r"\1- ", s)
    s = re.sub(r"\*\*(.+?)\*\*", r"\1", s)
    s = re.sub(r"__(.+?)__", r"\1", s)
    s = re.sub(r"~~(.+?)~~", r"\1", s)
    s = re.sub(r"`([^`]+)`", r"\1", s)
    s = re.sub(r"(?<!\w)\*(?!\s)([^*\n]+?)(?<!\s)\*(?!\w)", r"\1", s)
    s = re.sub(r"(?<!\w)_(?!\s)([^_\n]+?)(?<!\s)_(?!\w)", r"\1", s)
    s = s.replace("**", "")
    s = re.sub(r"[ \t]+\n", "\n", s)
    s = re.sub(r"\n{3,}", "\n\n", s)
    return s.strip()


def extract_upbase_reply(data: Any, _depth: int = 0) -> str:
    """Trích chuỗi phản hồi từ schema linh hoạt của ai.upbase.vn mà không văng lỗi."""
    if isinstance(data, str):
        return data.strip()
    if not isinstance(data, dict) or _depth > 1:
        return ""
    choices = data.get("choices")
    if isinstance(choices, list) and choices and isinstance(choices[0], dict):
        msg = choices[0].get("message")
        if isinstance(msg, dict) and isinstance(msg.get("content"), str) and msg["content"].strip():
            return msg["content"].strip()
    for key in ("answer", "reply", "response", "content", "text", "message"):
        val = data.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
        if isinstance(val, dict):
            nested = extract_upbase_reply(val, _depth + 1)
            if nested:
                return nested
    inner = data.get("data")
    if isinstance(inner, (dict, str)):
        return extract_upbase_reply(inner, _depth + 1)
    return ""


def build_upbase_question(
    user_message: str,
    context_block: str,
    draft_answer: str,
    session_summary: str = "",
    customer_pronoun: str = "",
    customer_region: str = "",
    show_sku: bool = False,
) -> str:
    """Đóng gói ngữ cảnh kiểm chứng thành chuỗi question gọn (<= 2000 ký tự) cho ai.upbase.vn."""
    parts = [f"Câu hỏi khách: {user_message.strip()}"]
    if session_summary:
        parts.append(f"[Ngữ cảnh trước]: {session_summary.strip()[:220]}")
    if context_block:
        parts.append(f"[Dữ liệu kiểm chứng]: {context_block.strip()[:900]}")
    if draft_answer:
        parts.append(f"[Gợi ý chuẩn]: {draft_answer.strip()[:650]}")
    rules = [
        (
            "Trả lời tối đa 3 câu ngắn gọn, giữ nguyên 100% số giá/SKU, không bịa khuyến mãi hay chữa bệnh."
            if show_sku
            else "Trả lời tối đa 3 câu ngắn gọn, giữ nguyên 100% con số giá, không bịa khuyến mãi hay chữa bệnh."
        ),
        "Viết văn bản thuần (plain text) cho Messenger, không dùng định dạng Markdown (**, *, _, #, `).",
    ]
    if not show_sku:
        rules.append(
            "Không tự đưa mã hàng/mã SKU nội bộ cho khách trừ khi khách hỏi mã. Nếu liệt kê từ 2 mẫu trở lên, tách mỗi mẫu 1 dòng bắt đầu bằng '- '."
        )
    if customer_pronoun:
        rules.append(f'Gọi khách là "{customer_pronoun}".')
    region_rule = build_region_style_rule(customer_region, customer_pronoun)
    if region_rule:
        rules.append(region_rule)
    parts.append("[Yêu cầu]: " + " ".join(rules))
    return "\n".join(parts)[:2000]


async def _call_openai_chat(messages: list[dict[str, str]]) -> str | None:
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
            return text or None
    except Exception:
        return None


async def _call_upbase_chat(question: str) -> str | None:
    endpoint = f"{settings.upbase_base_url}/chat/completions"
    headers = {
        "Authorization": f"Bearer {settings.upbase_api_key}",
        "Content-Type": "application/json",
    }
    try:
        async with httpx.AsyncClient(timeout=settings.llm_timeout_sec) as client:
            resp = await client.post(endpoint, headers=headers, json={"question": question})
            resp.raise_for_status()
            text = extract_upbase_reply(resp.json())
            return text or None
    except Exception:
        return None


async def generate_llm_reply(
    user_message: str,
    context_block: str,
    history: list[dict[str, str]],
    draft_answer: str,
    session_summary: str = "",
    customer_pronoun: str = "",
    customer_region: str = "",
    show_sku: bool = False,
) -> tuple[str, str]:
    """
    Trả về (reply_text, mode_used).
    - 'live_llm'          : OpenAI/Groq (Primary) trả lời và vượt qua Output Verifier.
    - 'live_llm_upbase'   : Upbase AI (Primary) trả lời và vượt qua Output Verifier.
    - 'live_llm_fallback' : Primary lỗi hoặc bị chặn -> Secondary cứu thành công.
    - 'verified_fallback' : Có phản hồi từ AI nhưng tất cả đều bị Verifier chặn -> dùng draft_answer.
    - 'offline_hybrid'    : Tắt offline hoặc tất cả provider lỗi/timeout.
    """
    if settings.llm_mode == "offline" or not settings.has_live_llm_config:
        return draft_answer, "offline_hybrid"
    order = settings.active_provider_order()
    if not order:
        return draft_answer, "offline_hybrid"

    openai_messages: list[dict[str, str]] | None = None
    if "openai" in order:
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

        openai_messages = [{"role": "system", "content": "\n\n".join(sys_parts)}]
        # Chỉ giữ số tin gần nhất theo cấu hình compact_keep_recent để chống dính giá cũ ở model nhỏ
        keep_n = max(2, int(settings.compact_keep_recent or 4))
        for msg in history[-keep_n:]:
            openai_messages.append({"role": msg["role"], "content": msg["content"]})

        # Ghim <reminder> ở đáy prompt để chống quên luật ở model nhỏ (Lost-in-the-Middle)
        extra_rules: list[str] = []
        rule_idx = 5
        if not show_sku:
            extra_rules.append(
                f"{rule_idx}. Không tự đưa mã hàng/mã SKU nội bộ vào câu trả lời trừ khi khách hỏi mã; khi liệt kê từ 2 mẫu trở lên thì xuống dòng gọn bằng '- '."
            )
            rule_idx += 1
        if customer_pronoun:
            extra_rules.append(f'{rule_idx}. Xưng hô: gọi khách là "{customer_pronoun}" (không dùng "anh/chị" chung chung).')
            rule_idx += 1
        region_rule = build_region_style_rule(customer_region, customer_pronoun)
        if region_rule:
            extra_rules.append(f"{rule_idx}. {region_rule}")
        extra_block = ("\n".join(extra_rules) + "\n") if extra_rules else ""
        rule1 = (
            "1. Giữ nguyên 100% mọi con số giá, mã SKU và lưu ý an toàn từ dữ liệu cung cấp.\n"
            if show_sku
            else "1. Giữ nguyên 100% mọi con số giá và lưu ý an toàn từ dữ liệu cung cấp.\n"
        )
        reminder = (
            "\n\n<reminder>\n"
            f"{rule1}"
            "2. Tuyệt đối không bịa thêm freeship, khuyến mãi hay công dụng chữa bệnh.\n"
            "3. Bám sát ý chính và giọng điệu tự nhiên của [CÂU TRẢ LỜI GỢI Ý ĐÃ KIỂM CHỨNG] (chỉ chỉnh nhẹ chi tiết cho khớp ngữ cảnh khách hỏi), không đáp máy móc kiểu 'không có thông tin liên quan'. Trả lời tối đa 3 câu ngắn gọn.\n"
            "4. Viết văn bản thuần (plain text) cho Messenger: tuyệt đối không dùng định dạng Markdown (không in đậm **...**, không *...*, không _, không #, không `...`).\n"
            f"{extra_block}"
            "</reminder>"
        )
        openai_messages.append({"role": "user", "content": f"{user_message}{reminder}"})

    allowed = f"{context_block}\n{draft_answer}\n{session_summary}"
    saw_verifier_reject = False

    for idx, provider in enumerate(order):
        if provider == "openai" and openai_messages is not None:
            text = await _call_openai_chat(openai_messages)
        elif provider == "upbase":
            q = build_upbase_question(
                user_message=user_message,
                context_block=context_block,
                draft_answer=draft_answer,
                session_summary=session_summary,
                customer_pronoun=customer_pronoun,
                customer_region=customer_region,
                show_sku=show_sku,
            )
            text = await _call_upbase_chat(q)
        else:
            text = None

        if not text:
            continue
        text = strip_markdown(text)
        if not text:
            continue

        ok, _ = verify_llm_output(text, allowed, extra_sku_source=user_message)
        if ok:
            if idx > 0:
                return text, "live_llm_fallback"
            return text, ("live_llm_upbase" if provider == "upbase" else "live_llm")
        saw_verifier_reject = True

    if saw_verifier_reject:
        return draft_answer, "verified_fallback"
    return draft_answer, "offline_hybrid"
