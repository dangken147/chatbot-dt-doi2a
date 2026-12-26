"""Client gọi API Model 4B chuẩn OpenAI + Bộ Hậu Kiểm Chống Bịa (Output Verifier), Prompt Caching 4 tầng & <reminder> đáy prompt."""

from __future__ import annotations

import asyncio
import contextvars
import hashlib
import json
import re
import sys
import time
import weakref
from collections import OrderedDict
from typing import Any
from urllib.parse import urlparse

import httpx

from app.config import load_bot_identity, load_system_prompt, settings
from app.pricing import SKU_CODE_RE, normalize_text
from app.pronoun import FORMAL_NEUTRAL_PRONOUN, build_region_style_rule

MAX_LLM_REPLY_CHARS = 450
MAX_AGENT_REPLY_CHARS = 1100
_L2_CACHE_MAX_SIZE = 256
_INTERNAL_LEAK_RE = re.compile(
    r"\b(?:search_products|quote_cart|lookup_knowledge|prepare_order_summary|"
    r"confirm_order|cancel_order|escalate_to_human|tool_calls?)\b|\{\s*\"(?:sku|items|action|status)\"",
    re.IGNORECASE,
)
_FORBIDDEN_COPY_RE = re.compile(r"\bquy\s+cach\b", re.IGNORECASE)
_HEAVY_MARKDOWN_RE = re.compile(r"\*\*|```|^#{1,6}\s", re.MULTILINE)

_L2_CACHE: OrderedDict[str, tuple[float, str, str]] = OrderedDict()
_L2_CACHE_GEN: int = 0
_CURRENT_PREFIX_HASH: contextvars.ContextVar[str] = contextvars.ContextVar(
    "llm_prefix_hash", default=""
)
_HTTP_CLIENTS: weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, httpx.AsyncClient] = (
    weakref.WeakKeyDictionary()
)
_CACHE_METRICS: dict[str, Any] = {
    "l2_hits": 0,
    "l2_misses": 0,
    "provider_calls": 0,
    "provider_prompt_tokens": 0,
    "provider_cached_tokens": 0,
    "provider_completion_tokens": 0,
    "last_prefix_hash": "",
    "last_prefix_chars": 0,
}

_STATIC_INVARIANT_RULES = (
    "[QUY TẮC CỐ ĐỊNH]\n"
    "- Viết văn bản thuần (plain text) tự nhiên như nhân viên tư vấn trên Messenger/Zalo: tuyệt đối không dùng Markdown (không **, *, _, #, `), không dùng dấu gạch ngang dài '—', không nhắc từ nội bộ (CTKM, hệ thống, hồ sơ, Google Sheet).\n"
    "- Tuyệt đối không tự bịa giá tiền, freeship, khuyến mãi hay công dụng chữa bệnh/đặc trị.\n"
    "- Khi liệt kê từ 2 sản phẩm trở lên, đánh số thứ tự mỗi sản phẩm 1 dòng đúng mẫu '1. Tên sản phẩm đầy đủ: Giá', '2. ...' (giữ đúng thứ tự trong gợi ý, dùng dấu ':', tuyệt đối không dùng '+' giữa tên và giá, không cắt bớt tên sản phẩm) rồi chừa 1 dòng trống trước câu chốt.\n"
    "- Trả lời ngắn gọn tối đa 3 câu, đi thẳng vào ý khách hỏi."
)

_REASONING_MODEL_HINTS = ("gpt-oss", "deepseek-r1", "qwq", "thinking", "/o1", "/o3")


def is_reasoning_model(model_name: str) -> bool:
    low = (model_name or "").strip().lower()
    return any(h in low for h in _REASONING_MODEL_HINTS) or low.startswith(("o1", "o3"))


def _unwrap_openai_payload(data: Any) -> dict[str, Any]:
    """Bóc vỏ envelope {"data": {"choices": ...}} khi endpoint bọc dữ liệu trong trường data."""
    if not isinstance(data, dict):
        return {}
    if "choices" in data:
        return data
    inner = data.get("data")
    if isinstance(inner, dict) and "choices" in inner:
        return inner
    return data


def _needs_disable_thinking(base_url: str, model: str) -> bool:
    """FPT AI Factory Qwen3/Qwen4 bật thinking mặc định làm trễ ~10s và rỗng content -> tắt thinking."""
    host = (urlparse((base_url or "").strip()).hostname or "").lower()
    is_fpt = host == "token-api.fpt.ai" or host.endswith(".fpt.ai")
    low = (model or "").strip().lower()
    return bool(is_fpt and ("qwen3" in low or "qwen4" in low))


def build_llm_payload(
    model: str,
    messages: list[dict[str, str]],
    max_tokens: int = 220,
    temperature: float = 0.1,
    *,
    base_url: str = "",
) -> dict[str, Any]:
    """Dựng payload OpenAI-compatible; tối ưu reasoning model và tắt thinking cho Qwen trên FPT."""
    reasoning = is_reasoning_model(model)
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max(max_tokens, 512) if reasoning else max_tokens,
    }
    if reasoning:
        payload["reasoning_effort"] = "low"
    if _needs_disable_thinking(base_url or settings.llm_base_url, model):
        payload["chat_template_kwargs"] = {"enable_thinking": False}
    return payload

UNSAFE_MEDICAL_PHRASES = (
    "chua khoi",
    "chua benh",
    "chua duoc benh",
    "tri benh",
    "tri duoc benh",
    "tri dut diem",
    "khoi benh",
    "het benh",
    "dac tri",
    "thay the thuoc",
    "phong chong ung thu",
    "ngan ngua ung thu",
    "chua ung thu",
    "chua duoc ung thu",
    "tri ung thu",
    "chua tieu duong",
    "chua duoc tieu duong",
    "tri tieu duong",
    "chua huyet ap",
    "tri huyet ap",
    "dieu tri cao huyet ap",
)

PROMO_CLAIM_PHRASES = (
    "freeship",
    "free ship",
    "mien ship",
    "mien phi ship",
    "mien phi giao",
    "mien phi van chuyen",
    "tang kem",
    "tang them",
    "tang qua",
    "mua 1 tang 1",
    "mua 2 tang 1",
    "giam gia",
    "chiet khau",
    "tang hop",
    "tang hu",
)

_PROMO_BUY_GET_RE = re.compile(
    r"\bmua\s+(\d+)\s+(?:[a-z]+\s+){0,2}tang\s+(?:ngay\s+|them\s+)?(\d+)\b",
    re.IGNORECASE,
)


def _extract_buy_get_pairs(punct_text: str, raw_lower: str) -> set[tuple[str, str]]:
    """Trích các cặp (mua_X, tang_Y) khẳng định để không chặn nhầm rút gọn 'mua 1 tặng 2' từ 'Mua 1 hộp tặng 2 gói'."""
    pairs: set[tuple[str, str]] = set()
    for m in _PROMO_BUY_GET_RE.finditer(punct_text):
        if not _is_negated_in_clause(punct_text, raw_lower, m.start()):
            pairs.add((m.group(1), m.group(2)))
    return pairs
_PRODUCT_ATTR_KHONG_RE = re.compile(
    r"\b(?:không|khong)\s+(?:đường|duong|chất\s+bảo\s+quản|chat\s+bao\s+quan|pha|hương\s+liệu|huong\s+lieu|phẩm\s+màu|pham\s+mau|hàn|han|mùi|mui|tanh)\b",
    re.IGNORECASE,
)

_PHONE_SPAN_RE = re.compile(r"(?<!\d)(0\d(?:[\s.\-]?\d){8,10})(?!\d)")
_RANGE_TIME_RE = re.compile(
    r"\b(\d+(?:[.,]\d+)?)\s*-\s*(\d+(?:[.,]\d+)?)\s*(ngay|thang|nam|tuan|gio|phut|h)\b",
    re.IGNORECASE,
)
_WORD_TIME_RE = re.compile(
    r"\b0?(\d{1,2})\s*(?:\(\s*)?(?:mot|hai|ba|bon|tu|nam|sau|bay|tam|chin|muoi)(?:\s*\))?\s+(ngay|thang|nam|tuan|gio|phut)\b",
    re.IGNORECASE,
)
_NUM_UNIT_RE = re.compile(
    r"\b(\d+(?:[.,]\d+)*)\s*(%|°\s*c?|°|(?:phan\s+tram|nghin|ngan|k|d|dong|vnd|trieu|tr|ty|ti|ml|g|gr|kg|l|ha|m2|ngay|thang|nam|tuan|gio|phut|h|tuoi|do|hop|hu|loc|goi|thung|chai|lon|khay|chen|tho|lan|lo|vien|cay)\b)?",
    re.IGNORECASE,
)

_REMINDER_TAG_RE = re.compile(r"</?reminder\b[^>]*>", re.IGNORECASE)
_SPOOFED_HEADER_RE = re.compile(
    r"\[(?:DỮ LIỆU[^\]]*|DU LIEU[^\]]*|CÂU TRẢ LỜI GỢI Ý[^\]]*|CAU TRA LOI GOI Y[^\]]*|"
    r"QUY TẮC CỐ ĐỊNH[^\]]*|QUY TAC CO DINH[^\]]*|TÓM TẮT NGỮ CẢNH[^\]]*|TOM TAT NGU CANH[^\]]*|"
    r"DANH XƯNG[^\]]*|DANH XUNG[^\]]*|Dữ liệu kiểm chứng[^\]]*|Gợi ý chuẩn[^\]]*|Yêu cầu[^\]]*|Yeu cau[^\]]*|Ngữ cảnh trước[^\]]*)\]",
    re.IGNORECASE,
)
_BAD_PRICE_PLUS_RE = re.compile(
    r"(?m)^\s*(?:[-•]|\d+[.)])\s+[^\n:+]*\s+\+\s*\d+(?:[.,]\d{3})*(?:\s*(?:d|dong|vnd|k))\b",
    re.IGNORECASE,
)
_BULLET_PRICE_LINE_RE = re.compile(
    r"^\s*(?:[-•]|\d+[.)])\s+(.+?)\s*(?::|—|–|\+)\s*(?:gia\s*(?:le\s*)?)?\d+(?:[.,]\d{3})*\s*(?:d|dong|vnd|k)\b",
    re.IGNORECASE,
)
_BARE_SPEC_LABEL_RE = re.compile(
    r"^(?:\d+\s*(?:g|gr|kg|ml|l|cay|hu|hop|loc|khay|goi|chen|tho|vi)(?:\s*/\s*(?:hop|loc|khay|goi|thung|hu))?\s*)+$",
    re.IGNORECASE,
)


def _strip_accents_keep_punct(text: str) -> str:
    """Khử dấu & hạ chữ thường bằng NFD để giữ đúng chỉ số 1:1 với chuỗi NFC gốc."""
    import unicodedata

    if not text:
        return ""
    s = unicodedata.normalize("NFC", text).replace("đ", "d").replace("Đ", "D")
    s = unicodedata.normalize("NFD", s)
    s = "".join(ch for ch in s if not unicodedata.combining(ch))
    return s.lower()


def _unit_group(unit: str) -> str:
    u = re.sub(r"\s+", " ", (unit or "").strip().lower())
    if not u:
        return "bare"
    if u in {"%", "phan tram"}:
        return "pct"
    if u in {"k", "nghin", "ngan", "d", "dong", "vnd", "trieu", "tr", "ty", "ti"}:
        return "money"
    if u in {"ml", "g", "gr", "kg", "l", "ha", "m2"}:
        return "measure"
    if u in {"ngay", "thang", "nam", "tuan", "gio", "phut", "h"}:
        return "time"
    if u == "tuoi":
        return "age"
    if u in {"do", "°", "°c", "° c"}:
        return "temp"
    return "qty"


def _is_negated_in_clause(punct_text: str, raw_lower: str, pos: int) -> bool:
    """Kiểm tra phủ định trong cùng mệnh đề trên chuỗi CÒN dấu câu (và phân biệt dấu tiếng Việt 'đừng' vs 'dùng'/'đúng', 'chưa' vs 'chữa')."""
    start = max(0, pos - 55)
    window_punct = punct_text[start:pos]
    # Cắt từ dấu ngắt mệnh đề hoặc liên từ đối lập gần nhất
    parts = re.split(r"[,.;:!?\n]|\b(?:nhung|tuy nhien)\b", window_punct)
    clause_punct = parts[-1]
    # Lấy đúng đoạn tương ứng trên chuỗi giữ dấu tiếng Việt (cùng độ dài phần đuôi)
    raw_window = raw_lower[max(0, len(raw_lower) - len(punct_text) + pos - len(clause_punct)) : max(0, len(raw_lower) - len(punct_text) + pos)]
    cleaned_raw = _PRODUCT_ATTR_KHONG_RE.sub(" ", raw_window)
    cleaned_punct = _PRODUCT_ATTR_KHONG_RE.sub(" ", clause_punct)
    # Ưu tiên khớp có dấu chính xác để 'dùng'/'đúng' và 'chữa' không bao giờ bị hiểu là phủ định
    if re.search(r"\b(?:không|chưa|chẳng|đừng|ko)\b", cleaned_raw):
        return True
    # Chỉ dùng fallback không dấu nếu mệnh đề hoàn toàn không có dấu tiếng Việt
    if cleaned_raw == cleaned_punct:
        return bool(re.search(r"\b(?:khong|chua)\b", cleaned_punct))
    return False


def _has_affirmative_phrase(
    punct_text: str,
    raw_lower: str,
    pattern: str,
    *,
    is_regex: bool = False,
) -> bool:
    rx = pattern if is_regex else rf"\b{re.escape(pattern)}\b"
    for m in re.finditer(rx, punct_text):
        if not _is_negated_in_clause(punct_text, raw_lower, m.start()):
            return True
    return False


def _sanitize_untrusted_text(text: str) -> str:
    """Khử thẻ <reminder> và các tiêu đề khối giả mạo từ input/history người dùng (lặp tới điểm cố định)."""
    s = text or ""
    for _ in range(3):
        nxt = _SPOOFED_HEADER_RE.sub("", _REMINDER_TAG_RE.sub("", s))
        if nxt == s:
            break
        s = nxt
    return s.strip()


def _extract_canonical_numbers(text: str) -> set[tuple[str, str]]:
    """Trích cặp (số chuẩn hóa, nhóm đơn vị) để chặn đổi đơn vị như 50g -> 50% hoặc bịa 5 năm / 7 ngày."""
    raw = _strip_accents_keep_punct(text)
    nums: set[tuple[str, str]] = set()

    # Gom số điện thoại có khoảng trắng/chấm/gạch thành 1 token 'bare' duy nhất trước khi quét số lẻ
    def _collapse_phone(match: re.Match[str]) -> str:
        digits = re.sub(r"\D+", "", match.group(1))
        if len(digits) >= 9:
            nums.add((digits, "bare"))
            return " "
        return match.group(0)

    raw = _PHONE_SPAN_RE.sub(_collapse_phone, raw)

    # Tách khoảng thời gian (vd: "3-5 ngày") và dạng ghi chữ trong ngoặc ("03 (ba) ngày")
    for m in _RANGE_TIME_RE.finditer(raw):
        for g in (m.group(1), m.group(2)):
            c = g.replace(",", ".")
            try:
                v = float(c)
                nums.add((str(int(v)) if v.is_integer() else c, "time"))
            except ValueError:
                pass
    for m in _WORD_TIME_RE.finditer(raw):
        nums.add((str(int(m.group(1))), "time"))

    for m in _NUM_UNIT_RE.finditer(raw):
        raw_num = m.group(1)
        unit = re.sub(r"\s+", " ", (m.group(2) or "").strip().lower())
        group = _unit_group(unit)

        if unit in {"trieu", "tr", "ty", "ti"}:
            mult = 1_000_000_000 if unit in {"ty", "ti"} else 1_000_000
            try:
                val = float(raw_num.replace(",", "."))
                nums.add((str(int(round(val * mult))), "money"))
                continue
            except ValueError:
                pass

        if unit in {"k", "nghin", "ngan"}:
            try:
                if re.fullmatch(r"\d{1,3}(?:[.,]\d{3})+", raw_num):
                    k_val = float(re.sub(r"[.,]", "", raw_num))
                else:
                    k_val = float(raw_num.replace(",", "."))
                nums.add((str(int(round(k_val * 1000))), "money"))
                continue
            except ValueError:
                pass

        # Hỗ trợ số hàng nghìn dấu chấm (150.000), dấu phẩy (150,000), và trộn thập phân US/EU (150,000.00 / 200.000,5)
        if re.fullmatch(r"\d{1,3}(?:\.\d{3})+", raw_num) or re.fullmatch(r"\d{1,3}(?:,\d{3})+", raw_num):
            val_str = re.sub(r"[.,]", "", raw_num)
            nums.add((val_str, "money" if group in {"bare", "money"} else group))
            continue

        if re.fullmatch(r"\d{1,3}(?:,\d{3})+\.\d+", raw_num):
            canonical = raw_num.replace(",", "")
        elif re.fullmatch(r"\d{1,3}(?:\.\d{3})+,\d+", raw_num):
            canonical = raw_num.replace(".", "").replace(",", ".")
        else:
            canonical = raw_num.replace(",", ".")

        try:
            val = float(canonical)
        except ValueError:
            # Fail-closed: không bao giờ bỏ qua số lạ gây lọt giá bịa
            fallback_digits = re.sub(r"\D+", "", raw_num)
            if fallback_digits:
                nums.add((fallback_digits, "money" if group in {"bare", "money"} else group))
            continue

        # Chỉ bỏ qua số đếm nhỏ 0-9 khi KHÔNG gắn đơn vị định lượng/thời gian/tiền/phần trăm
        if group == "bare" and val.is_integer() and 0 <= int(val) <= 9:
            continue

        nums.add((str(int(val)) if val.is_integer() else canonical, group))
    return nums


def verify_llm_output(
    candidate: str,
    allowed_source: str,
    extra_sku_source: str = "",
    budget_source: str = "",
) -> tuple[bool, str]:
    """
    Hậu kiểm câu trả lời của Model 4B trước khi gửi cho khách:
    1. Không rỗng và không dài lan man (> 450 ký tự).
    2. Không chứa cam kết y tế nguy hiểm ở dạng khẳng định (quét mọi lần xuất hiện).
    3. Không tự bịa ưu đãi/freeship không có trong nguồn (quét mọi lần xuất hiện).
    4. 100% con số định lượng phải khớp đúng cả giá trị lẫn nhóm đơn vị trong nguồn cho phép.
    5. Mọi mã SKU/sản phẩm in hoa kèm số phải tồn tại trong nguồn hoặc tin nhắn khách gửi.
    """
    text = (candidate or "").strip()
    if not text:
        return False, "empty_output"
    if len(text) > MAX_LLM_REPLY_CHARS:
        return False, "too_long"

    norm_cand = normalize_text(text)
    norm_src = normalize_text(allowed_source)

    # Chặn bịa dạng chế biến / tách "rong nho" thành quả nho (Case #16).
    cand_norm = _strip_accents_keep_punct(text).lower()
    src_norm = _strip_accents_keep_punct(allowed_source).lower()
    for term in ("say kho", "yen kho", "yen tho", "to yen tho", "yen tinh che"):
        if re.search(rf"\b{term}\b", cand_norm) and not re.search(rf"\b{term}\b", src_norm):
            return False, f"unverified_product_form:{term}"
    if (
        "rong nho" in src_norm
        and re.search(r"\b(?:va nho|qua nho|trai nho|hat nho)\b", cand_norm)
        and not re.search(r"\b(?:qua nho|trai nho)\b", src_norm)
    ):
        return False, "unverified_ingredient:nho"

    raw_cand_low = text.lower()
    raw_src_low = (allowed_source or "").lower()

    for phrase in UNSAFE_MEDICAL_PHRASES:
        if _has_affirmative_phrase(cand_norm, raw_cand_low, phrase):
            return False, f"unsafe_medical:{phrase}"

    for promo in PROMO_CLAIM_PHRASES:
        if _has_affirmative_phrase(src_norm, raw_src_low, promo):
            continue
        if _has_affirmative_phrase(cand_norm, raw_cand_low, promo):
            return False, f"hallucinated_promo:{promo}"

    for m_bg in _PROMO_BUY_GET_RE.finditer(cand_norm):
        bg_phrase = m_bg.group(0)
        if not _has_affirmative_phrase(src_norm, raw_src_low, bg_phrase) and not _is_negated_in_clause(
            cand_norm, raw_cand_low, m_bg.start()
        ):
            return False, f"hallucinated_promo:{bg_phrase}"

    # Tách riêng số ngân sách theo đúng vị trí xuất hiện (per-occurrence) thay vì whitelist toàn câu
    budget_money_nums: set[str] = set()
    if budget_source:
        for m_b in re.finditer(r"ngan\s+sach\s*:\s*([^\n|]+)", _strip_accents_keep_punct(budget_source)):
            for b_val, b_grp in _extract_canonical_numbers(m_b.group(1)):
                if b_grp == "money":
                    budget_money_nums.add(b_val)

    cand_for_nums = text
    if budget_money_nums:
        def _mask_verified_budget_span(match: re.Match[str]) -> str:
            span_nums = _extract_canonical_numbers(match.group(0))
            if span_nums and all(g == "money" and v in budget_money_nums for v, g in span_nums):
                return "ngan sach "
            return match.group(0)

        cand_for_nums = re.sub(
            r"\bngan\s+sach\s+(?:tam\s+|khoang\s+|duoi\s+)?(\d+(?:[.,]\d+)*)\s*(k|d|dong|vnd|trieu|tr)?\b",
            _mask_verified_budget_span,
            _strip_accents_keep_punct(text),
        )

    cand_nums = _extract_canonical_numbers(cand_for_nums)
    if cand_nums:
        src_nums = _extract_canonical_numbers(allowed_source)
        src_vals = {v for v, _ in src_nums}
        src_money_or_big_bare = {
            v for v, g in src_nums if g == "money" or (g == "bare" and v.isdigit() and int(v) >= 1000)
        }
        src_long_tokens = {
            re.sub(r"[.\-\s]", "", m)
            for m in re.findall(r"\d[\d.\-\s]{5,}\d", _strip_accents_keep_punct(allowed_source))
        }
        for num, group in cand_nums:
            if (num, group) in src_nums:
                continue
            if group == "money" and num in src_money_or_big_bare:
                continue
            if group == "bare":
                in_long = len(num) >= 6 and any(num == tok or num in tok for tok in src_long_tokens)
                if num in src_vals or in_long:
                    continue
            return False, f"unverified_number:{num}"

    sku_src = f"{allowed_source}\n{extra_sku_source}\n{budget_source}".replace("\u2011", "-").upper()
    for tok in SKU_CODE_RE.findall(text.replace("\u2011", "-")):
        if tok.upper() not in sku_src:
            return False, f"unverified_sku:{tok}"

    # 6. Chặn LLM dùng dấu '+' để tách tên/quy cách với giá tiền (vd '- 500 g + 66.000đ')
    plain_no_accent = _strip_accents_keep_punct(text)
    if _BAD_PRICE_PLUS_RE.search(plain_no_accent):
        return False, "bad_price_separator"

    # 7. Khi liệt kê >= 2 dòng sản phẩm kèm giá, chặn cắt cụt tên sản phẩm chỉ còn quy cách trơn (vd '- 500 g: 66.000đ')
    bullet_labels: list[str] = []
    for raw_ln in plain_no_accent.splitlines():
        m_bp = _BULLET_PRICE_LINE_RE.match(raw_ln)
        if m_bp:
            bullet_labels.append(m_bp.group(1).strip(" -–—()"))
    if len(bullet_labels) >= 2 and any(_BARE_SPEC_LABEL_RE.fullmatch(lbl) for lbl in bullet_labels):
        return False, "truncated_product_label"

    return True, "ok"


def verify_agent_reply(
    reply: str,
    allowed_tool_facts: str,
    *,
    allow_long_summary: bool = True,
    user_message: str = "",
) -> tuple[bool, str]:
    """Hậu kiểm phân tầng cho Agent: khóa cứng 0% chữa bệnh, 0% bịa giá/KM, 0% lộ tool/quy cách; không chặn vặt tuổi/số thứ tự."""
    text = (reply or "").strip()
    if not text:
        return False, "empty_output"
    max_chars = MAX_AGENT_REPLY_CHARS if allow_long_summary else MAX_LLM_REPLY_CHARS
    if len(text) > max_chars:
        return False, "too_long"

    if _INTERNAL_LEAK_RE.search(text):
        return False, "internal_leak"
    if _HEAVY_MARKDOWN_RE.search(text):
        return False, "markdown_forbidden"

    cand_norm = _strip_accents_keep_punct(text).lower()
    src_norm = _strip_accents_keep_punct(allowed_tool_facts or "").lower()
    if _FORBIDDEN_COPY_RE.search(cand_norm):
        return False, "forbidden_term:quy_cach"

    raw_cand_low = __import__("unicodedata").normalize("NFC", text).lower()
    raw_src_low = __import__("unicodedata").normalize("NFC", allowed_tool_facts or "").lower()

    for term in ("say kho", "yen kho", "yen tho", "to yen tho", "yen tinh che"):
        if re.search(rf"\b{term}\b", src_norm):
            continue
        if term in ("yen tho", "to yen tho"):
            has_raw_yen_tho = False
            for m in re.finditer(rf"\b{re.escape(term)}\b", cand_norm):
                if _is_negated_in_clause(cand_norm, raw_cand_low, m.start()):
                    continue
                raw_slice = raw_cand_low[max(0, m.start() - 2) : m.end() + 2]
                if "thố" in raw_slice:
                    continue
                has_raw_yen_tho = True
                break
            if has_raw_yen_tho:
                return False, f"unverified_product_form:{term}"
        elif _has_affirmative_phrase(cand_norm, raw_cand_low, term):
            return False, f"unverified_product_form:{term}"
    if (
        "rong nho" in src_norm
        and re.search(r"\b(?:va nho|qua nho|trai nho|hat nho)\b", cand_norm)
        and not re.search(r"\b(?:qua nho|trai nho)\b", src_norm)
    ):
        return False, "unverified_ingredient:nho"

    for phrase in UNSAFE_MEDICAL_PHRASES:
        if _has_affirmative_phrase(cand_norm, raw_cand_low, phrase):
            return False, f"unsafe_medical:{phrase}"

    src_bg_pairs = _extract_buy_get_pairs(src_norm, raw_src_low)
    src_has_gift_promo = bool(re.search(r"\btang\s+\d+\b", src_norm))
    _GIFT_SYNONYM_PHRASES = {"tang kem", "tang them", "tang qua", "tang hop", "tang hu"}
    _BUY_GET_LITERAL_PAIRS = {"mua 1 tang 1": ("1", "1"), "mua 2 tang 1": ("2", "1")}
    for promo in PROMO_CLAIM_PHRASES:
        if promo in _GIFT_SYNONYM_PHRASES and src_has_gift_promo:
            continue
        if promo in _BUY_GET_LITERAL_PAIRS and _BUY_GET_LITERAL_PAIRS[promo] in src_bg_pairs:
            continue
        if _has_affirmative_phrase(src_norm, raw_src_low, promo):
            continue
        if _has_affirmative_phrase(cand_norm, raw_cand_low, promo):
            return False, f"hallucinated_promo:{promo}"

    for m_bg in _PROMO_BUY_GET_RE.finditer(cand_norm):
        bg_phrase = m_bg.group(0)
        bg_pair = (m_bg.group(1), m_bg.group(2))
        if bg_pair in src_bg_pairs:
            continue
        if not _has_affirmative_phrase(src_norm, raw_src_low, bg_phrase) and not _is_negated_in_clause(
            cand_norm, raw_cand_low, m_bg.start()
        ):
            return False, f"hallucinated_promo:{bg_phrase}"

    cand_nums = _extract_canonical_numbers(text)
    if cand_nums:
        src_nums = _extract_canonical_numbers(allowed_tool_facts or "")
        user_bare_vals = {
            v for v, _ in _extract_canonical_numbers(user_message or "")
        } | set(re.findall(r"\b\d{4,11}\b", user_message or ""))
        src_money_vals = {
            v for v, g in src_nums if g == "money" or (g == "bare" and v.isdigit() and int(v) >= 1000)
        }
        src_pct_vals = {v for v, g in src_nums if g == "pct"}
        for num, group in cand_nums:
            if group == "money" and num not in src_money_vals:
                return False, f"unverified_price:{num}"
            if group == "pct" and num not in src_pct_vals:
                return False, f"unverified_percent:{num}"
            # Chặn số tiền trần không kèm đơn vị (vd "giá 99000"), bỏ qua SĐT, năm và số khách vừa nhắc (vd "09012", số nhà)
            if group == "bare" and num.isdigit():
                ival = int(num)
                is_phone = len(num) in (9, 10, 11) and num.startswith("0")
                is_year = 1990 <= ival <= 2099
                if (
                    ival >= 1000
                    and not is_phone
                    and not is_year
                    and num not in src_money_vals
                    and num not in user_bare_vals
                    and f"0{num}" not in user_bare_vals
                ):
                    return False, f"unverified_price:{num}"

    if _BAD_PRICE_PLUS_RE.search(cand_norm):
        return False, "bad_price_separator"

    return True, "ok"


_UNSOLICITED_SKU_PAREN_RE = re.compile(
    r"\s*\(\s*(?:(?:mã(?:\s+(?:hàng|sp|sản\s+phẩm|sku))?|sku)\s*[:\-]?\s*)?([A-Z]{2,6}(?:-[A-Z0-9]{2,10})+|[A-Z]{2,5}\d{2,6}[A-Z0-9]*)\s*\)",
    re.IGNORECASE,
)


def strip_unsolicited_sku(text: str, user_message: str = "", draft_answer: str = "") -> str:
    """Loại bỏ ngoặc mã SKU nội bộ như '(mã KN-YDP70)' khi khách không hỏi mã (Case #22)."""
    keep_src = f"{user_message}\n{draft_answer}".upper()

    def _drop_if_unsolicited(match: re.Match[str]) -> str:
        code = (match.group(1) or "").upper()
        if code and code in keep_src:
            return match.group(0)
        return ""

    out = _UNSOLICITED_SKU_PAREN_RE.sub(_drop_if_unsolicited, text or "")
    out = re.sub(r" {2,}", " ", out)
    out = re.sub(r" ([.,!?;:])", r"\1", out)
    return out.strip()


def strip_markdown(text: str) -> str:
    """Loại bỏ Markdown và ký tự khoảng trắng/gạch nối Unicode ẩn để hiển thị plain text sạch trên Messenger."""
    s = (
        (text or "")
        .replace("\u202f", " ")
        .replace("\u00a0", " ")
        .replace("\u2009", " ")
        .replace("\u200b", "")
        .replace("\ufeff", "")
        .replace("\u2011", "-")
        .strip()
    )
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
    s = re.sub(r"(?m)^([ \t]*)(.*)$", lambda m: m.group(1) + re.sub(r" {2,}", " ", m.group(2)), s)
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
    rules = [
        (
            "Trả lời tối đa 3 câu ngắn gọn, giữ nguyên 100% số giá/SKU, không bịa khuyến mãi hay chữa bệnh."
            if show_sku
            else "Trả lời tối đa 3 câu ngắn gọn, giữ nguyên 100% con số giá, không bịa khuyến mãi hay chữa bệnh."
        ),
        "Viết văn bản thuần (plain text) tự nhiên như nhân viên tư vấn trên Messenger/Zalo: không dùng Markdown (**, *, _, #, `), không dùng dấu gạch ngang dài '—', tránh từ nội bộ (CTKM, hệ thống, hồ sơ, Google Sheet). Khi liệt kê từ 2 sản phẩm trở lên, đánh số thứ tự mỗi sản phẩm 1 dòng đúng mẫu '1. Tên sản phẩm đầy đủ: Giá', '2. ...' (giữ đúng thứ tự trong gợi ý, dùng dấu ':', tuyệt đối không dùng '+' nối tên và giá, không cắt bớt tên sản phẩm) rồi chừa 1 dòng trống trước câu chốt.",
    ]
    if not show_sku:
        rules.append(
            "Không tự đưa mã hàng/mã SKU nội bộ cho khách trừ khi khách hỏi mã. Nếu liệt kê từ 2 mẫu trở lên, đánh số 1., 2., 3. mỗi mẫu 1 dòng."
        )
    if customer_pronoun == FORMAL_NEUTRAL_PRONOUN:
        rules.append(
            'Gọi khách là "quý khách" (xưng "em"), lịch sự trang trọng, không dùng "anh/chị" hay "bạn".'
        )
    elif customer_pronoun:
        rules.append(f'Gọi khách là "{customer_pronoun}".')
    else:
        rules.append(
            'Chưa rõ giới tính khách: xưng "em", gọi "anh/chị" (vế sau có thể đổi mềm sang "mình"), '
            'tuyệt đối không tự đoán "anh", "chị" hay "bạn".'
        )
    region_rule = build_region_style_rule(customer_region, customer_pronoun)
    if region_rule:
        rules.append(region_rule)

    # Bảo toàn ngân sách cố định cho [Dữ liệu kiểm chứng] và [Yêu cầu], chống tin nhắn khách quá dài đẩy mất luật an toàn
    user_part = f"Câu hỏi khách: {_sanitize_untrusted_text(user_message)[:450]}"
    req_part = "[Yêu cầu]: " + " ".join(rules)
    budget = max(200, 2000 - len(user_part) - len(req_part) - 6)

    parts = [user_part]
    if session_summary and budget > 40:
        s_txt = f"[Ngữ cảnh trước]: {session_summary.strip()[:min(220, budget - 20)]}"
        parts.append(s_txt)
        budget -= len(s_txt) + 1
    if context_block and budget > 60:
        c_cap = min(900, max(200, budget - 260)) if draft_answer else min(900, budget - 25)
        c_txt = f"[Dữ liệu kiểm chứng]: {context_block.strip()[:max(40, c_cap)]}"
        parts.append(c_txt)
        budget -= len(c_txt) + 1
    if draft_answer and budget > 40:
        d_cap = min(650, budget - 20)
        parts.append(f"[Gợi ý chuẩn]: {draft_answer.strip()[:max(20, d_cap)]}")
    parts.append(req_part)
    return "\n".join(parts)[:2000]


def _normalize_static_block(text: str) -> str:
    """Chuẩn hóa newline & khoảng trắng cuối dòng để static prefix bất biến từng byte."""
    s = (text or "").replace("\r\n", "\n").replace("\r", "\n")
    return "\n".join(line.rstrip() for line in s.splitlines()).strip()


def build_static_system_prefix(
    identity: dict[str, Any],
    system_prompt: str,
) -> tuple[str, str]:
    """Dựng khối prefix tĩnh ở đầu messages[0]['content'] để tối đa hóa Prompt Caching KV ở provider."""
    parts: list[str] = []
    clean_sys = _normalize_static_block(system_prompt)
    if clean_sys:
        parts.append(clean_sys)
    else:
        brand = (identity.get("brand_name") or "").strip() or "cửa hàng"
        parts.append(
            f"Bạn là Trợ lý AI tư vấn khách hàng của {brand}. Chỉ trả lời dựa trên kho dữ liệu cung cấp, không tự bịa."
        )

    ident_lines = [
        f"- Tên thương hiệu: {identity['brand_name'].strip()}" if identity.get("brand_name") else "",
        f"- Giọng điệu: {identity['tone_style'].strip()}" if identity.get("tone_style") else "",
        f"- Điều chỉnh theo đối tượng: {identity['persona_rules'].strip()}" if identity.get("persona_rules") else "",
    ]
    ident_block = "\n".join(line for line in ident_lines if line)
    if ident_block:
        parts.append(f"[DANH XƯNG & VĂN PHONG]\n{ident_block}")

    parts.append(_STATIC_INVARIANT_RULES)
    static_prefix = "\n\n".join(parts)
    prefix_hash = hashlib.sha256(static_prefix.encode("utf-8")).hexdigest()[:16]
    return static_prefix, prefix_hash


def record_l2_cache_hit() -> None:
    _CACHE_METRICS["l2_hits"] = int(_CACHE_METRICS["l2_hits"]) + 1


def record_l2_cache_miss() -> None:
    _CACHE_METRICS["l2_misses"] = int(_CACHE_METRICS["l2_misses"]) + 1


def clear_llm_cache() -> None:
    """Xóa toàn bộ L2 response cache trong RAM và tăng generation để chặn in-flight ghi ngược."""
    global _L2_CACHE_GEN
    _L2_CACHE_GEN += 1
    _L2_CACHE.clear()
    agent_mod = sys.modules.get("app.agent_core")
    if agent_mod is not None and hasattr(agent_mod, "clear_agent_l2_cache"):
        agent_mod.clear_agent_l2_cache()


def get_llm_cache_stats() -> dict[str, Any]:
    """Trả thống kê live cho L2 cache và provider prompt caching."""
    l2_hits = int(_CACHE_METRICS["l2_hits"])
    l2_misses = int(_CACHE_METRICS["l2_misses"])
    l2_total = l2_hits + l2_misses
    l2_hit_rate = round((l2_hits / l2_total) * 100.0, 2) if l2_total > 0 else 0.0

    prompt_toks = int(_CACHE_METRICS["provider_prompt_tokens"])
    cached_toks = int(_CACHE_METRICS["provider_cached_tokens"])
    provider_cache_hit_rate = (
        round((cached_toks / prompt_toks) * 100.0, 2) if prompt_toks > 0 else 0.0
    )

    agent_mod = sys.modules.get("app.agent_core")
    agent_l2_size = (
        len(getattr(agent_mod, "_AGENT_L2_CACHE", ()))
        if agent_mod is not None
        else 0
    )

    ttl_sec = int(getattr(settings, "llm_cache_ttl_sec", 300) or 0)
    return {
        "enabled": ttl_sec > 0,
        "ttl_sec": ttl_sec,
        "l2_size": len(_L2_CACHE) + agent_l2_size,
        "agent_l2_size": agent_l2_size,
        "l2_max_size": _L2_CACHE_MAX_SIZE,
        "l2_hits": l2_hits,
        "l2_misses": l2_misses,
        "l2_hit_rate": l2_hit_rate,
        "provider_calls": int(_CACHE_METRICS["provider_calls"]),
        "provider_prompt_tokens": prompt_toks,
        "provider_cached_tokens": cached_toks,
        "provider_completion_tokens": int(_CACHE_METRICS["provider_completion_tokens"]),
        "provider_cache_hit_rate": provider_cache_hit_rate,
        "last_prefix_hash": str(_CACHE_METRICS["last_prefix_hash"]),
        "last_prefix_chars": int(_CACHE_METRICS["last_prefix_chars"]),
    }


def _is_l2_cacheable(
    history: list[dict[str, str]],
    context_block: str,
    session_summary: str = "",
    order: list[str] | None = None,
) -> bool:
    """Chỉ cache L2 lượt đơn OpenAI-primary không có bộ nhớ phiên và không phải xã giao / tâm sự."""
    ttl_sec = int(getattr(settings, "llm_cache_ttl_sec", 300) or 0)
    if ttl_sec <= 0 or history or (session_summary or "").strip():
        return False
    if order is not None and (not order or order[0] != "openai"):
        return False
    ctx_low = (context_block or "").lower()
    if "giao tiếp xã giao" in ctx_low or "tâm sự" in ctx_low:
        return False
    return True


def _make_l2_cache_key(
    *,
    prefix_hash: str,
    order: list[str],
    user_message: str,
    context_block: str,
    draft_answer: str,
    session_summary: str,
    customer_pronoun: str,
    customer_region: str,
    show_sku: bool,
) -> str:
    # Giữ nguyên dấu tiếng Việt (chỉ gom khoảng trắng & hạ chữ thường) để tránh đụng độ đồng âm như 'có'/'cô'
    norm_user = " ".join((user_message or "").strip().lower().split())
    region_style_txt = build_region_style_rule(customer_region, customer_pronoun) or ""
    payload = [
        prefix_hash,
        settings.llm_model,
        settings.llm_base_url,
        ",".join(order),
        norm_user,
        context_block or "",
        draft_answer or "",
        session_summary or "",
        customer_pronoun or "",
        customer_region or "",
        region_style_txt,
        "1" if show_sku else "0",
    ]
    raw = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _is_openai_official_endpoint(base_url: str) -> bool:
    host = (urlparse((base_url or "").strip()).hostname or "").lower()
    return host == "api.openai.com"


def _get_http_client() -> httpx.AsyncClient:
    """Tái sử dụng kết nối TCP/TLS theo từng event loop (an toàn cho cả FastAPI lẫn asyncio.run trong pytest)."""
    loop = asyncio.get_running_loop()
    client = _HTTP_CLIENTS.get(loop)
    if client is None or client.is_closed:
        client = httpx.AsyncClient(
            timeout=settings.llm_timeout_sec,
            limits=httpx.Limits(max_keepalive_connections=10, max_connections=20),
        )
        _HTTP_CLIENTS[loop] = client
    else:
        client.timeout = httpx.Timeout(settings.llm_timeout_sec)
    return client


async def close_llm_http_clients() -> None:
    """Đóng sạch keep-alive httpx.AsyncClient gắn với event loop hiện tại khi tắt server."""
    try:
        current_loop = asyncio.get_running_loop()
    except RuntimeError:
        current_loop = None
    if current_loop is not None:
        client = _HTTP_CLIENTS.pop(current_loop, None)
        if client is not None and not client.is_closed:
            try:
                await client.aclose()
            except Exception:
                pass
        return
    # Fallback nếu gọi ngoài running loop: chỉ dọn tham chiếu
    _HTTP_CLIENTS.clear()


def _record_provider_usage(data: Any) -> None:
    """Cộng dồn telemetry prompt_tokens / cached_tokens từ phản hồi OpenAI-compatible."""
    _CACHE_METRICS["provider_calls"] += 1
    if not isinstance(data, dict):
        return
    usage = data.get("usage")
    if not isinstance(usage, dict):
        return
    try:
        prompt_tokens = int(usage.get("prompt_tokens") or 0)
    except (TypeError, ValueError):
        prompt_tokens = 0
    try:
        completion_tokens = int(usage.get("completion_tokens") or 0)
    except (TypeError, ValueError):
        completion_tokens = 0
    details = usage.get("prompt_tokens_details")
    raw_cached = (
        details.get("cached_tokens")
        if isinstance(details, dict) and details.get("cached_tokens") is not None
        else usage.get("cached_tokens")
    )
    try:
        cached_tokens = int(raw_cached or 0)
    except (TypeError, ValueError):
        cached_tokens = 0

    if prompt_tokens > 0:
        _CACHE_METRICS["provider_prompt_tokens"] += prompt_tokens
    if cached_tokens > 0:
        _CACHE_METRICS["provider_cached_tokens"] += cached_tokens
    if completion_tokens > 0:
        _CACHE_METRICS["provider_completion_tokens"] += completion_tokens


def _parse_retry_after_seconds(raw_hdr: str) -> float | None:
    """Chuyển đổi header Retry-After / x-ratelimit-reset-tokens (vd '450ms', '2m10s', '8.2s', '12') sang giây."""
    s = (raw_hdr or "").strip().lower()
    if not s:
        return None
    if re.fullmatch(r"\d+(?:\.\d+)?", s):
        try:
            return float(s)
        except ValueError:
            return None
    total = 0.0
    matched = False
    for val_s, unit in re.findall(r"(\d+(?:\.\d+)?)\s*(ms|h|m|s)", s):
        matched = True
        v = float(val_s)
        if unit == "ms":
            total += v / 1000.0
        elif unit == "h":
            total += v * 3600.0
        elif unit == "m":
            total += v * 60.0
        else:
            total += v
    return total if matched else None


async def call_openai_with_tools(
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None,
    *,
    model: str,
    timeout_sec: float,
    max_tokens: int = 512,
    temperature: float = 0.2,
    base_url: str = "",
    api_key: str = "",
) -> dict[str, Any]:
    """Gọi OpenAI-compatible /chat/completions hỗ trợ Native Function Calling + đa provider (FPT/Groq/OpenAI)."""
    eff_url = (base_url or settings.llm_base_url or "").strip().rstrip("/")
    eff_key = (api_key or settings.llm_api_key or "").strip()
    if not (eff_url and eff_key and model):
        return {
            "ok": False,
            "content": "",
            "tool_calls": [],
            "model": model,
            "status_code": None,
            "error": "missing_config",
        }
    endpoint = f"{eff_url}/chat/completions"
    headers = {
        "Authorization": f"Bearer {eff_key}",
        "Content-Type": "application/json",
    }
    reasoning = is_reasoning_model(model)
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max(max_tokens, 768) if reasoning else max_tokens,
    }
    if reasoning:
        payload["reasoning_effort"] = "low"
    if _needs_disable_thinking(eff_url, model):
        payload["chat_template_kwargs"] = {"enable_thinking": False}
    if tools:
        payload["tools"] = tools
        payload["tool_choice"] = "auto"

    try:
        client = _get_http_client()
        resp = await client.post(
            endpoint,
            headers=headers,
            json=payload,
            timeout=max(0.4, float(timeout_sec)),
        )
        resp.raise_for_status()
        data = resp.json()
        unwrapped = _unwrap_openai_payload(data)
        _record_provider_usage(unwrapped)
    except httpx.TimeoutException:
        return {
            "ok": False,
            "content": "",
            "tool_calls": [],
            "model": model,
            "status_code": None,
            "error": "timeout",
        }
    except httpx.HTTPStatusError as exc:
        status = exc.response.status_code if exc.response is not None else None
        err_code = f"http_{status}" if status else "http_error"
        retry_after: float | None = None
        if exc.response is not None:
            ra_hdr = exc.response.headers.get("retry-after") or exc.response.headers.get("x-ratelimit-reset-tokens") or ""
            retry_after = _parse_retry_after_seconds(str(ra_hdr))
        if status == 429:
            err_code = "rate_limited"
        elif exc.response is not None:
            try:
                body = exc.response.json()
                err_obj = body.get("error") if isinstance(body, dict) else None
                if isinstance(err_obj, dict):
                    raw_code = str(err_obj.get("code") or "").strip().lower()
                    raw_msg = str(err_obj.get("message") or "").lower()
                    if raw_code == "tool_use_failed" or "tool_use_failed" in raw_msg or "failed to call a function" in raw_msg:
                        err_code = "tool_use_failed"
            except Exception:
                pass
        return {
            "ok": False,
            "content": "",
            "tool_calls": [],
            "model": model,
            "status_code": status,
            "error": err_code,
            "retry_after": retry_after,
        }
    except Exception:
        return {
            "ok": False,
            "content": "",
            "tool_calls": [],
            "model": model,
            "status_code": None,
            "error": "network_error",
        }

    if not isinstance(data, dict):
        return {"ok": False, "content": "", "tool_calls": [], "model": model, "status_code": 200, "error": "invalid_response"}
    choices = unwrapped.get("choices")
    first = choices[0] if isinstance(choices, list) and choices and isinstance(choices[0], dict) else {}
    msg = first.get("message") if isinstance(first.get("message"), dict) else {}
    content = str(msg.get("content") or "").strip()
    if re.search(r"<think>", content, re.IGNORECASE):
        content = re.sub(r"<think>[\s\S]*?(?:</think>|$)", "", content, flags=re.IGNORECASE).strip()
    raw_tcs = msg.get("tool_calls") or []
    parsed_tcs: list[dict[str, Any]] = []
    for idx, tc in enumerate(raw_tcs):
        if not isinstance(tc, dict):
            continue
        fn = tc.get("function") if isinstance(tc.get("function"), dict) else {}
        fn_name = str(fn.get("name") or "").strip()
        raw_args = fn.get("arguments")
        if not fn_name:
            continue
        if isinstance(raw_args, dict):
            args_dict = raw_args
            raw_args_str = json.dumps(raw_args, ensure_ascii=False)
        else:
            raw_args_str = str(raw_args or "{}").strip() or "{}"
            try:
                loaded = json.loads(raw_args_str)
                if not isinstance(loaded, dict):
                    return {
                        "ok": False,
                        "content": content,
                        "tool_calls": [],
                        "model": model,
                        "status_code": 200,
                        "error": "invalid_tool_json",
                    }
                args_dict = loaded
            except Exception:
                return {
                    "ok": False,
                    "content": content,
                    "tool_calls": [],
                    "model": model,
                    "status_code": 200,
                    "error": "invalid_tool_json",
                }
        parsed_tcs.append(
            {
                "id": str(tc.get("id") or f"call_{idx + 1}"),
                "name": fn_name,
                "arguments": args_dict,
                "raw_arguments": raw_args_str,
            }
        )

    if not content and not parsed_tcs:
        return {
            "ok": False,
            "content": "",
            "tool_calls": [],
            "model": model,
            "status_code": 200,
            "error": "empty_response",
        }

    return {
        "ok": True,
        "content": content,
        "tool_calls": parsed_tcs,
        "model": model,
        "status_code": 200,
        "error": None,
    }


async def _call_openai_chat(
    messages: list[dict[str, str]],
    *,
    base_url: str = "",
    api_key: str = "",
    model: str = "",
) -> str | None:
    eff_url = (base_url or settings.llm_base_url or "").strip().rstrip("/")
    eff_key = (api_key or settings.llm_api_key or "").strip()
    eff_model = (model or settings.llm_model or "").strip()
    if not (eff_url and eff_key and eff_model):
        return None
    endpoint = f"{eff_url}/chat/completions"
    headers = {
        "Authorization": f"Bearer {eff_key}",
        "Content-Type": "application/json",
    }
    payload = build_llm_payload(
        model=eff_model,
        messages=messages,
        max_tokens=220,
        temperature=0.1,
        base_url=eff_url,
    )
    prefix_hash = _CURRENT_PREFIX_HASH.get()
    if prefix_hash and _is_openai_official_endpoint(eff_url):
        payload["prompt_cache_key"] = f"dtfood:{prefix_hash}"
    try:
        client = _get_http_client()
        resp = await client.post(endpoint, headers=headers, json=payload)
        resp.raise_for_status()
        unwrapped = _unwrap_openai_payload(resp.json())
        _record_provider_usage(unwrapped)
        text = (
            unwrapped.get("choices", [{}])[0]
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
        client = _get_http_client()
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

    identity = load_bot_identity()
    system_prompt = load_system_prompt()
    static_prefix, prefix_hash = build_static_system_prefix(identity, system_prompt)
    _CACHE_METRICS["last_prefix_hash"] = prefix_hash
    _CACHE_METRICS["last_prefix_chars"] = len(static_prefix)

    cacheable = _is_l2_cacheable(history, context_block, session_summary, order)
    l2_key = ""
    gen_before = _L2_CACHE_GEN
    if cacheable:
        l2_key = _make_l2_cache_key(
            prefix_hash=prefix_hash,
            order=order,
            user_message=user_message,
            context_block=context_block,
            draft_answer=draft_answer,
            session_summary=session_summary,
            customer_pronoun=customer_pronoun,
            customer_region=customer_region,
            show_sku=show_sku,
        )
        now_ts = time.monotonic()
        cached_entry = _L2_CACHE.get(l2_key)
        if cached_entry is not None:
            exp_ts, cached_text, cached_mode = cached_entry
            if exp_ts > now_ts:
                _L2_CACHE.move_to_end(l2_key)
                _CACHE_METRICS["l2_hits"] += 1
                return cached_text, cached_mode
            _L2_CACHE.pop(l2_key, None)
        _CACHE_METRICS["l2_misses"] += 1

    openai_messages: list[dict[str, str]] | None = None
    if "openai" in order or "openai_backup" in order:
        dynamic_sys_parts: list[str] = []
        if session_summary:
            dynamic_sys_parts.append(f"[TÓM TẮT NGỮ CẢNH ĐÃ NÉN]\n{session_summary}")
        if context_block:
            dynamic_sys_parts.append(f"[DỮ LIỆU ĐÚNG NHÁNH — CHỈ ĐƯỢC DÙNG]\n{context_block}")
        dynamic_sys_parts.append(f"[CÂU TRẢ LỜI GỢI Ý ĐÃ KIỂM CHỨNG]\n{draft_answer}")

        openai_messages = [
            {"role": "system", "content": "\n\n".join([static_prefix, *dynamic_sys_parts])}
        ]
        # Giữ đủ lịch sử chưa nén (tránh "lỗ đen ngữ cảnh" trước khi Auto-Compact chạy)
        # và không bao giờ mở đầu bằng tin assistant mồ côi khi compact_keep_recent là số lẻ.
        keep_n = max(2, int(settings.compact_keep_recent or 6))
        threshold_n = int(getattr(settings, "compact_after_messages", 10) or 0)
        if not session_summary:
            window_n = max(keep_n, threshold_n) if threshold_n > 0 else max(keep_n, 20)
        else:
            window_n = keep_n
        sliced_hist = list(history[-window_n:])
        while sliced_hist and sliced_hist[0].get("role") == "assistant":
            sliced_hist = sliced_hist[1:]
        for msg in sliced_hist:
            role = msg.get("role") or "user"
            content = (
                _sanitize_untrusted_text(msg.get("content") or "")
                if role == "user"
                else (msg.get("content") or "")
            )
            openai_messages.append({"role": role, "content": content})

        # Ghim <reminder> gọn ở đáy prompt (chỉ giữ phần động theo lượt; quy tắc bất biến đã nằm ở static prefix)
        extra_rules: list[str] = []
        rule_idx = 4
        if not show_sku:
            extra_rules.append(
                f"{rule_idx}. Không tự đưa mã SKU nội bộ trừ khi khách hỏi mã."
            )
            rule_idx += 1
        if customer_pronoun == FORMAL_NEUTRAL_PRONOUN:
            extra_rules.append(
                f'{rule_idx}. Xưng hô: gọi khách là "quý khách" (xưng "em"), lịch sự trang trọng, không dùng "anh/chị" hay "bạn".'
            )
            rule_idx += 1
        elif customer_pronoun:
            extra_rules.append(
                f'{rule_idx}. Xưng hô: gọi khách là "{customer_pronoun}" (không dùng "anh/chị" chung chung).'
            )
            rule_idx += 1
        else:
            extra_rules.append(
                f'{rule_idx}. Xưng hô: chưa rõ giới tính khách nên xưng "em", gọi "anh/chị" (vế sau có thể đổi mềm sang "mình" cho tự nhiên), tuyệt đối không tự đoán "anh", "chị" hay "bạn".'
            )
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
            "2. Bám sát ý chính và giọng điệu tự nhiên của [CÂU TRẢ LỜI GỢI Ý ĐÃ KIỂM CHỨNG], tuân thủ [QUY TẮC CỐ ĐỊNH].\n"
            "3. Viết văn bản thuần (plain text), tuyệt đối không in đậm **...**, trả lời ngắn gọn tối đa 3 câu.\n"
            f"{extra_block}"
            "</reminder>"
        )
        safe_user_msg = _sanitize_untrusted_text(user_message)
        openai_messages.append({"role": "user", "content": f"{safe_user_msg}{reminder}"})

    # Không đưa session_summary vào allowed_source để chặn khách đầu độc số giá/SĐT qua bộ nhớ nén
    allowed = f"{context_block}\n{draft_answer}"
    saw_verifier_reject = False

    prefix_token = _CURRENT_PREFIX_HASH.set(prefix_hash)
    try:
        for idx, provider in enumerate(order):
            if provider == "openai" and openai_messages is not None:
                text = await _call_openai_chat(openai_messages)
            elif provider == "openai_backup" and openai_messages is not None:
                fb_model = settings.llm_backup_models[0] if settings.llm_backup_models else settings.llm_backup_model
                text = await _call_openai_chat(
                    openai_messages,
                    base_url=settings.llm_backup_base_url,
                    api_key=settings.llm_backup_api_key,
                    model=fb_model,
                )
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
            if not show_sku:
                text = strip_unsolicited_sku(text, user_message=user_message, draft_answer=draft_answer)
            if not text:
                continue

            ok, _ = verify_llm_output(
                text, allowed, extra_sku_source=user_message, budget_source=session_summary
            )
            if ok:
                mode_out = (
                    "live_llm_fallback"
                    if idx > 0
                    else ("live_llm_upbase" if provider == "upbase" else "live_llm")
                )
                if cacheable and l2_key and mode_out == "live_llm" and _L2_CACHE_GEN == gen_before:
                    ttl_sec = int(getattr(settings, "llm_cache_ttl_sec", 300) or 0)
                    if ttl_sec > 0:
                        _L2_CACHE[l2_key] = (time.monotonic() + ttl_sec, text, mode_out)
                        _L2_CACHE.move_to_end(l2_key)
                        while len(_L2_CACHE) > _L2_CACHE_MAX_SIZE:
                            _L2_CACHE.popitem(last=False)
                return text, mode_out
            saw_verifier_reject = True
    finally:
        _CURRENT_PREFIX_HASH.reset(prefix_token)

    if saw_verifier_reject:
        return draft_answer, "verified_fallback"
    return draft_answer, "offline_hybrid"
