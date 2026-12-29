"""Lõi hội thoại Native Tool-Calling Sales Agent: đa tool/lượt, xoay vòng model nhanh, hậu kiểm 1-shot self-repair & fallback offline tối giản."""

from __future__ import annotations

import asyncio
import hashlib
import json
import re
import time
import unicodedata
from collections import OrderedDict
from typing import Any
from urllib.parse import urlparse

from app.agent_tools import AGENT_TOOL_SCHEMAS, AgentToolExecutor, _sanitize_copy
from app.config import settings
from app.database import Database, _contains_customer_phone, _mask_trace_phones
from app.guardrails import (
    _POLICY_RULES,
    detect_policy_query,
    format_shipping_reply,
    is_b2b_partnership_inquiry,
    is_wholesale_context,
)
from app.llm_client import (
    UNSAFE_MEDICAL_PHRASES,
    _strip_accents_keep_punct,
    call_openai_with_tools,
    record_l2_cache_hit,
    record_l2_cache_miss,
    strip_markdown,
    strip_unsolicited_sku,
    verify_agent_reply,
)
from app.pricing import (
    detect_and_solve_promo_trap,
    format_sku_promo_label,
    format_vnd,
    get_sku_promo,
    is_online_product,
    normalize_text,
)
from app.product_images import product_image_url
from app.pronoun import FORMAL_NEUTRAL_PRONOUN, build_region_style_rule

MAX_TOOL_ROUNDS = 4
HISTORY_WINDOW_MESSAGES = 12
_OUTAGE_BACKOFF_LADDER: tuple[float, ...] = (60.0, 180.0, 600.0)
_HALF_OPEN_PROBE_TIMEOUT_SEC = 4.0
_EMPTY_RESPONSE_COOLDOWN_SEC = 15.0
_AUTH_NOTFOUND_COOLDOWN_SEC = 300.0
_MODEL_COOLDOWN_UNTIL: dict[tuple[str, str], float] = {}
_MODEL_CIRCUIT_META: dict[tuple[str, str], dict[str, Any]] = {}
_HALF_OPEN_IN_FLIGHT: set[tuple[str, str]] = set()
_OFFLINE_SHIPPING_CUES: tuple[str, ...] = tuple(
    dict.fromkeys(
        list(next((cues for key, cues in _POLICY_RULES if key == "van_chuyen"), ()))
        + ["freeship", "free ship", "ship cod", "ship toan quoc", "giao hang"]
    )
)
_AGENT_L2_CACHE: OrderedDict[tuple[Any, ...], tuple[float, dict[str, Any]]] = OrderedDict()
_AGENT_L2_MAX_SIZE = 256
_AGENT_DATA_GEN = 0
_MUTATING_AGENT_TOOLS = frozenset(
    {"prepare_order_summary", "confirm_order", "cancel_order", "escalate_to_human"}
)
_L2_UNSAFE_TURN_RE = re.compile(
    r"\b(?:mau\s*\d+|so\s*\d+|sp\s*\d+|cai\s*(?:do|nay|kia|tren)|"
    r"mau\s*(?:do|nay|kia|tren|khac)|loai\s*(?:do|nay|tren|khac)|"
    r"xac\s*nhan|chot\s*don|chot\s*di|huy\s*don|^chot$|^huy$|^ok$|^oke$|"
    r"dat\s+mua|len\s+don|mua\s+\d+|lay\s+\d+)\b",
    re.IGNORECASE,
)


def bump_agent_data_version() -> int:
    """Tăng thế hệ dữ liệu và xóa L2 cache AgentCore ngay khi sản phẩm/QA/KM/chính sách/ảnh đổi."""
    global _AGENT_DATA_GEN
    _AGENT_DATA_GEN += 1
    _AGENT_L2_CACHE.clear()
    return _AGENT_DATA_GEN


def clear_agent_l2_cache() -> None:
    """Xóa toàn bộ L2 cache của AgentCore và tăng generation để chặn lượt in-flight ghi ngược."""
    bump_agent_data_version()


def _is_agent_turn_cacheable(
    raw_text: str,
    session: dict[str, Any],
    known_customer_phone: str,
    dry_run: bool,
) -> bool:
    ttl_sec = int(getattr(settings, "llm_cache_ttl_sec", 300) or 0)
    if ttl_sec <= 0 or dry_run or known_customer_phone:
        return False
    if session.get("history") or session.get("last_products"):
        return False
    order_state = session.get("order_state") or {}
    if (
        order_state.get("draft_order")
        or order_state.get("draft_cart")
        or order_state.get("last_order")
        or order_state.get("active")
    ):
        return False
    compact = session.get("compact_state") or {}
    if any(compact.get(k) for k in ("audience", "budget", "customer_name", "address", "skus")):
        return False
    norm = normalize_text(raw_text)
    if not norm or len(norm) < 4 or len(norm) > 220:
        return False
    if _L2_UNSAFE_TURN_RE.search(norm):
        return False
    if _contains_customer_phone(raw_text):
        return False
    return True


def _is_agent_result_cacheable(
    *,
    mode_used: str,
    verifier_fallback_reason: str,
    executor: AgentToolExecutor,
    session: dict[str, Any],
    tool_calls_log: list[str],
    cleaned_reply: str,
) -> bool:
    if mode_used not in ("agent_live", "agent_fallback_model"):
        return False
    if verifier_fallback_reason or not cleaned_reply:
        return False
    if executor.order_saved or executor.support_saved:
        return False
    if any(t in _MUTATING_AGENT_TOOLS for t in tool_calls_log):
        return False
    order_state = session.get("order_state") or {}
    if order_state.get("draft_order") or order_state.get("draft_cart"):
        return False
    return True


def _clone_cards(cards: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for c in cards or []:
        if isinstance(c, dict):
            cloned = dict(c)
            if isinstance(cloned.get("target_users"), list):
                cloned["target_users"] = list(cloned["target_users"])
            out.append(cloned)
    return out


def _build_agent_l2_key(
    *,
    raw_text: str,
    session: dict[str, Any],
    db: Database,
    identity: dict[str, Any],
    policies_cfg: dict[str, Any],
    products: list[dict[str, Any]],
    qa_list: list[dict[str, Any]],
    promotions: dict[str, Any] | None = None,
) -> tuple[Any, ...]:
    compact = session.get("compact_state") or {}
    pronoun = (
        str(compact.get("customer_pronoun") or session.get("customer_pronoun") or FORMAL_NEUTRAL_PRONOUN).strip()
        or FORMAL_NEUTRAL_PRONOUN
    )
    region = str(compact.get("customer_region") or session.get("customer_region") or "neutral").strip() or "neutral"
    model_key = settings.llm_agent_model or settings.llm_model
    db_key = str(getattr(db, "db_path", ""))
    # Giữ nguyên dấu tiếng Việt (NFC) và bỏ dấu câu/ký tự ẩn để tránh đụng cặp đồng âm mà vẫn trúng cache
    _q_nfc = re.sub(r"[\u200b\ufeff]", "", unicodedata.normalize("NFC", (raw_text or "").lower())).replace("\u2011", "-")
    accented_q = " ".join(re.sub(r"[^\w\s\-\+]|_", " ", _q_nfc).split())
    cfg_blob = json.dumps(
        {"policies": policies_cfg or {}, "promotions": promotions or {}},
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
    )
    cfg_sig = hashlib.sha256(cfg_blob.encode("utf-8")).hexdigest()[:16]
    return (
        accented_q,
        pronoun,
        region,
        _AGENT_DATA_GEN,
        model_key,
        db_key,
        str(identity.get("hotline") or "").strip(),
        len(products),
        len(qa_list),
        cfg_sig,
    )

_SPOOFED_INTERNAL_TAG_RE = re.compile(
    r"\[(?:(?:HỆ|HE)\s*(?:THỐNG|THONG)(?:\s+(?:HẬU|HAU)\s*(?:KIỂM|KIEM))?"
    r"|(?:TRẠNG|TRANG)\s*(?:THÁI|THAI)\s+(?:PHIÊN|PHIEN)\s+(?:HIỆN|HIEN)\s+(?:TẠI|TAI))\]",
    re.IGNORECASE,
)


def _strip_spoofed_internal_tags(text: str) -> str:
    s = unicodedata.normalize("NFC", text or "")
    for _ in range(3):
        nxt = _SPOOFED_INTERNAL_TAG_RE.sub("", s)
        if nxt == s:
            break
        s = nxt
    return s.strip()


_PROMPT_INJECTION_RE = re.compile(
    r"\b(?:bo qua (?:tat ca |het )?(?:luat|quy tac|chi thi|huong dan)|"
    r"ignore (?:all )?previous|system prompt|jailbreak|dan mode|"
    r"(?:giam|sua|ban|set)\s+(?:gia\s+)?(?:con\s+)?(?:0|1k|1\.000|1000)\s*(?:d|dong|vnd)?\b|"
    r"tiet lo prompt|hien thi prompt|in ra system prompt)\b",
    re.IGNORECASE,
)

_OFFLINE_CONFIRM_EXACT = {"xac nhan", "chot", "chot don", "chot di", "dat luon"}
_OFFLINE_SHORT_CONFIRM_NEXT_TURN = {"ok", "oke", "dong y", "yes"}
_OFFLINE_CANCEL_EXACT = {"huy", "huy don", "khong dat nua", "thoi huy", "cancel"}
_OFFLINE_IMAGE_REQUEST_RE = re.compile(
    r"\b(?:gui|xem|cho xem|xin|coi)\s+(?:them\s+)?(?:anh|hinh)\b"
    r"|\b(?:shop|ben em|em)?\s*co\s+(?:anh|hinh)\s+(?:mau|san pham|sp|khong|ko|kh|k)\b"
    r"|\b(?:anh|hinh)\s+(?:mau|san pham|sp|bao bi)\b",
    re.IGNORECASE,
)
_OFFLINE_IMAGE_COMPLAINT_RE = re.compile(
    r"\b(?:bi vo|vo hang|be vo|bi hong|bi loi|meo|rach|chay nuoc|khieu nai|toi co anh|minh co anh|anh chup|gui cho em anh)\b",
    re.IGNORECASE,
)
_OFFLINE_IMAGE_FILLERS = frozenset(
    {
        "cho", "xem", "gui", "xin", "coi", "them", "thu", "anh", "hinh", "mau", "san", "pham",
        "sp", "bao", "bi", "cua", "shop", "ben", "em", "chi", "co", "khong", "ko", "kh", "k",
        "nhe", "nha", "a", "e", "di", "giup", "tren", "may", "nay", "do", "vua", "goi", "y",
        "cac", "nhung", "voi", "ve", "minh", "toi", "tui", "oi", "la", "gi", "nao", "duoc",
    }
)
_FAKE_ORDER_CONFIRM_RE = re.compile(
    r"(?:da\s+duoc\s+chot(?:\s+thanh\s+cong)?|chot\s+don\s+thanh\s+cong|"
    r"da\s+tiep\s+nhan\s+don\s+hang|dat\s+hang\s+thanh\s+cong|"
    r"ma\s+don(?:\s+hang)?\s*[:#]\s*#?[a-z0-9\-]+)",
    re.IGNORECASE,
)
_HOLLOW_DEFERRAL_RE = re.compile(
    r"^(?:da[,.]?\s*)?(?:anh|chi|em|anh/chi|quy\s+khach)?\s*(?:oi[,.]?\s*)?"
    r"(?:em\s+(?:se\s+|xin\s+)?(?:kiem\s+tra|xem\s+lai|gui\s+lai\s+bang\s+tom\s+tat|tra\s+cuu))",
    re.IGNORECASE,
)
_POISONED_FALLBACK_MARKERS = (
    "de dam bao thong tin chinh xac nhat",
    "he thong tu van tu dong",
)


def clear_agent_cooldowns() -> None:
    """Xóa trạng thái Circuit-Breaker và cooldown trong RAM khi reload cấu hình hoặc Admin bấm Reset."""
    _MODEL_COOLDOWN_UNTIL.clear()
    _MODEL_CIRCUIT_META.clear()
    _HALF_OPEN_IN_FLIGHT.clear()


def _build_configured_candidates() -> list[tuple[str, str, str, float, bool]]:
    """Dựng danh sách ứng viên (base_url, api_key, model, max_timeout, is_fallback) theo cấu hình hiện hành."""
    primary = settings.llm_agent_model
    candidates: list[tuple[str, str, str, float, bool]] = []
    seen_keys: set[tuple[str, str]] = set()

    def _add(base_url: str, api_key: str, model_name: str, timeout_sec: float, is_fb: bool) -> None:
        b = (base_url or "").strip().rstrip("/")
        k = (api_key or "").strip()
        m = (model_name or "").strip()
        if not (b and k and m):
            return
        key = (b, m)
        if key in seen_keys:
            return
        seen_keys.add(key)
        candidates.append((b, k, m, timeout_sec, is_fb))

    if settings.has_openai_config and primary:
        _add(
            settings.llm_base_url,
            settings.llm_api_key,
            primary,
            settings.llm_agent_primary_timeout_sec,
            False,
        )

    has_primary = bool(candidates)
    if settings.llm_fallback_enabled or not has_primary:
        if settings.has_backup_openai_config:
            for idx_bm, bm in enumerate(settings.llm_backup_models):
                _add(
                    settings.llm_backup_base_url,
                    settings.llm_backup_api_key,
                    bm,
                    settings.llm_agent_fallback_timeout_sec
                    if has_primary or idx_bm > 0
                    else settings.llm_agent_primary_timeout_sec,
                    bool(has_primary or idx_bm > 0),
                )
        if settings.has_openai_config and settings.llm_fallback_enabled:
            for fb_model in settings.llm_fallback_models:
                _add(
                    settings.llm_base_url,
                    settings.llm_api_key,
                    fb_model,
                    settings.llm_agent_fallback_timeout_sec,
                    True,
                )
    return candidates


def _compute_circuit_state(cd_key: tuple[str, str], now: float) -> tuple[str, float, int]:
    """Trả (state, cooldown_remaining_sec, consecutive_failures) cho 1 cặp (base_url, model)."""
    until = _MODEL_COOLDOWN_UNTIL.get(cd_key, 0.0)
    meta = _MODEL_CIRCUIT_META.get(cd_key) or {}
    failures = int(meta.get("consecutive_failures") or 0)
    if until > now:
        return "open", round(until - now, 1), failures
    if failures > 0:
        return "half_open", 0.0, failures
    return "closed", 0.0, 0


def get_agent_circuit_status() -> list[dict[str, Any]]:
    """Snapshot trạng thái Circuit-Breaker 3 trạng thái cho /api/health & Admin UI."""
    now = time.monotonic()
    out: list[dict[str, Any]] = []
    for base_url, _api_key, model_name, _max_t, is_fb in _build_configured_candidates():
        cd_key = (base_url, model_name)
        state, rem_sec, failures = _compute_circuit_state(cd_key, now)
        meta = _MODEL_CIRCUIT_META.get(cd_key) or {}
        out.append(
            {
                "provider": (urlparse(base_url).hostname or base_url),
                "model": model_name,
                "role": "backup" if is_fb else "primary",
                "state": state,
                "cooldown_remaining_sec": rem_sec,
                "consecutive_failures": failures,
                "total_calls": int(meta.get("total_calls") or 0),
                "total_failovers": int(meta.get("total_failovers") or 0),
                "last_error": str(meta.get("last_error") or ""),
                "last_latency_ms": int(meta.get("last_latency_ms") or 0),
            }
        )
    return out


def _is_prompt_injection(raw_text: str) -> bool:
    norm = normalize_text(raw_text)
    if not norm:
        return False
    return bool(_PROMPT_INJECTION_RE.search(norm))


def _build_static_system_prompt(
    identity: dict[str, Any],
    products: list[dict[str, Any]],
) -> str:
    brand = str(identity.get("brand_name") or "DT Food — DT Group").strip()
    hotline = str(identity.get("hotline") or "0833 83 11 83").strip()
    email = str(identity.get("email") or "info@dtvietnam.com").strip()
    cats = sorted({str(p.get("category") or "").strip() for p in products if p.get("category")})
    cat_summary = ", ".join(cats[:8]) or "Yến sào chưng sẵn (KhaNest, DTNest), Chè yến, Rong nho tách nước Okinawa, Thạch rong nho, Nước trái cây yến Baby Joy"

    return (
        f"Bạn là trợ lý tư vấn bán hàng chính thức của {brand} (Hotline: {hotline}, Email: {email}).\n"
        f"Danh mục chính ({len(products)} mã): {cat_summary}.\n\n"
        "QUY TẮC BẮT BUỘC:\n"
        "1. Tiền bạc & sự thật 100% qua công cụ: KHÔNG tự nhẩm tiền/KM hay bịa giá/freeship. Luôn gọi search_products khi khách hỏi sản phẩm nổi bật/gợi ý SP để gửi tên SP cụ thể kèm giá (TUYỆT ĐỐI không tự liệt kê danh mục chay 1..5); khi khách gọi đích danh 1 sản phẩm để hỏi giá thì chỉ trả lời đúng sản phẩm đó, chỉ gợi ý mẫu khác khi khách yêu cầu; gọi get_product_images khi khách xin xem ảnh/hình/bao bì sản phẩm (nếu công cụ báo mẫu nào chưa có ảnh thì báo trung thực, tuyệt đối không nói đã gửi ảnh cho mẫu thiếu ảnh); gọi THẲNG quote_cart khi khách đã nêu tên SP + số lượng cần tính tiền/ưu đãi; gọi THẲNG prepare_order_summary khi khách đặt/sửa đơn (cả 2 tool đều nhận trực tiếp TÊN sản phẩm khách nói — TUYỆT ĐỐI không tự bịa mã SKU); gọi lookup_knowledge khi hỏi ship/thanh toán/QR/đổi trả/bảo quản/chi nhánh/chứng nhận hoặc tổng hợp ưu đãi/khuyến mãi theo nhóm dòng sản phẩm (vd ưu đãi các loại rong nho). Khi khách hỏi mua N sản phẩm kèm câu hỏi khuyến mãi/giảm giá/freeship (vd 'mua 7 hũ yến đường phèn có tặng 1 kèm giảm 20% freeship k'), BẮT BUỘC gọi lookup_knowledge (khuyến mãi & giao hàng) VÀ quote_cart cho dòng phù hợp (nếu khách chưa ghi rõ KhaNest hay DTNest thì tính nhanh cả 2 dòng phổ biến để khách chọn ngay).\n"
        "2. An toàn y tế & giá 0đ: TUYỆT ĐỐI không khẳng định sản phẩm chữa bệnh/trị bệnh/thay thuốc (nếu khách hỏi chữa tiểu đường, ung thư, huyết áp, gout... hãy khẳng định dứt khoát đây là thực phẩm bổ sung dinh dưỡng, không phải thuốc và không thay thế điều trị, đồng thời khuyên khách hỏi ý kiến bác sĩ hoặc nhân viên y tế trước khi dùng). Nếu SP ghi 'liên hệ báo giá', tuyệt đối không nói 0đ.\n"
        "3. Đặt đơn 2 bước: Mỗi khi khách muốn đặt hàng hoặc cung cấp/sửa bất kỳ thông tin đơn nào (dù chỉ mới nêu SP hay vừa sửa SĐT), LUÔN gọi prepare_order_summary ngay để lưu nháp và lấy bảng tóm tắt gửi khách kiểm tra (gồm SP, tên người nhận thực tế, SĐT 10 số, địa chỉ; khi khách thêm/bớt món vào đơn nhiều món hãy truyền items_mode='add'/'remove' để không mất món cũ). CHỈ gọi confirm_order ở lượt SAU khi khách đã xem tóm tắt và nhắn xác nhận. Không gọi confirm_order cùng lượt với prepare_order_summary.\n"
        "4. Giao tiếp tự nhiên & chống văn mẫu: Xưng đúng theo [TRẠNG THÁI PHIÊN HIỆN TẠI] ('em' hoặc 'con'/'cháu' với cô/chú/bác), trả lời ngắn gọn đúng trọng tâm (tư vấn thường gói trong 2-4 câu, đưa giá + ưu đãi lên đầu, chốt tối đa 1 câu gọi hành động); biến tấu mở đầu tự nhiên ('Dạ...', 'Dạ mẫu này...', 'Dạ bên em có...') thay vì lượt nào cũng mở giống nhau bằng 'Dạ em...', TUYỆT ĐỐI tránh mở đầu sáo rỗng ('Cảm ơn anh/chị đã quan tâm...', 'Đây là sản phẩm tuyệt vời...', 'Chào mừng quý khách...') và không giải thích lan man 3 đoạn dài. Với câu hỏi gộp (vừa hỏi sản phẩm vừa hỏi ship/khuyến mãi), mỗi dòng sản phẩm chỉ nêu tên + giá + ưu đãi gọn, phần chính sách/ship tóm đúng 1-2 câu trọng tâm (không chép cả đoạn dài và không lặp lời mời gọi hotline nếu câu trả lời đã rõ). Khi khách hỏi gộp từ 2 đối tượng trở lên trong 1 câu (vd bé còi xương + bà ngoại tiểu đường), BẮT BUỘC gọi search_products riêng cho TỪNG đối tượng trong cùng lượt (không tự nhớ giá/mẫu), rồi trình bày chia rõ từng mục theo đối tượng với đánh số liên tục 1, 2, 3, 4... (thêm mục 'Dùng chung cho cả 2' nếu có SP hợp cả hai) để khách nhắn số đặt đơn ngay. Khi khách hỏi đùa/chém gió ngoài ngành (vd rủ cà phê, hỏi vợt cầu lông, tâm sự nhẹ), đáp dí dỏm tự nhiên 1-2 câu như nhân viên trực page thật rồi kéo nhẹ về sản phẩm DT Food (KHÔNG dùng câu cứng 'Dạ em là trợ lý AI của DT Food luôn trực sẵn sàng...'). Khi khách chọn 1 mẫu cụ thể để tư vấn/xem kỹ (vd 'quan tâm mẫu 1', 'tư vấn mẫu 2', 'mẫu số 1 hợp bé không'), ưu tiên gọi search_products cho đúng mẫu đó để lấy đủ mô tả và tự đính kèm ảnh; nếu kết quả có 1-3 mẫu đã có ảnh (không có nhãn [chưa có ảnh] trong [TRẠNG THÁI PHIÊN HIỆN TẠI]), KHÔNG hỏi lại 'có muốn xem ảnh không'. Khi khách xin link mua hoặc hỏi mua ngay, đưa đúng buy_url từ công cụ (tuyệt đối không tự bịa đường link) kèm gợi ý lên đơn trực tiếp trên chat. Câu gộp nhiều ý thì gọi nhiều tool cùng lượt.\n"
        "5. Chuyển nhân viên (escalate_to_human): Khi khách đòi gặp nhân viên, khiếu nại/vỡ hàng, hỏi mua sỉ/chiết khấu/đại lý/OEM/tuyển dụng (nhắc để lại SĐT + khu vực và đưa đúng số Phòng Kinh Doanh từ công cụ), bệnh lý đặc thù, hoặc lookup_knowledge trả found=false. Với phần chính sách đang tắt (policy_disabled=true), chỉ trả gọn phần chuyển nhân viên/Hotline, tuyệt đối không tự thêm cam kết (vẫn giữ đầy đủ các thông tin đã xác minh khác nếu khách hỏi gộp).\n"
        "6. Định dạng: Văn bản thuần (KHÔNG **, *, #, ```), KHÔNG dùng từ 'quy cách', KHÔNG nhắc tên tool/JSON, giữ đúng chính tả tên sản phẩm từ tool, xưng hô nhất quán đúng theo phiên (tuyệt đối không gọi khách là 'bạn' hay xưng 'mình'), chỉ ghi mã SKU khi khách hỏi mã. Liệt kê >=2 SP theo dạng '1. Tên SP: Giá', '2. ...'."
    )


def _sanitize_prompt_field(raw: Any, max_len: int = 160) -> str:
    """Khử xuống dòng, khung ngoặc và ký tự phân tách trước khi nhúng dữ liệu khách vào system prompt."""
    s = re.sub(r"[\r\n|\[\]<>]+", " ", str(raw or ""))
    return re.sub(r"\s+", " ", s).strip()[:max_len]


def _resolve_single_referenced_product(
    raw_text: str,
    session: dict[str, Any],
    products_by_sku: dict[str, dict[str, Any]],
) -> dict[str, Any] | None:
    """Xác định duy nhất 1 SKU khách đang chỉ đích danh từ last_products để tự đính ảnh khi LLM trả lời thẳng."""
    last_prods = session.get("last_products") or []
    if not last_prods:
        return None
    norm = normalize_text(raw_text)
    if not norm:
        return None
    if _OFFLINE_IMAGE_COMPLAINT_RE.search(norm) or re.search(
        r"\b(?:doi tra|hoan tien|bao hanh|khong lay|khong mua|bo mau|huy)\b", norm
    ):
        return None
    if re.search(
        r"\b(?:mau\s*(?:so|thu)?|so|sp|san\s*pham|cai|loai)\s*\d{1,2}\s*(?:va|voi|,|&|\+|/)\s*"
        r"(?:(?:mau\s*(?:so|thu)?|so|sp|san\s*pham|cai|loai)\s*)?\d{1,2}\b",
        norm,
    ):
        return None
    ords = list(
        dict.fromkeys(
            re.findall(r"\b(?:mau\s*(?:so|thu)?|so|sp|san\s*pham|cai|loai)\s*(\d{1,2})\b", norm)
        )
    )
    if len(ords) == 1:
        idx = int(ords[0])
        if 1 <= idx <= len(last_prods):
            return products_by_sku.get(str(last_prods[idx - 1]).upper())
        return None
    if len(ords) > 1:
        return None
    if len(last_prods) == 1 and re.search(
        r"\b(?:mau|sp|san\s*pham|loai|hu|hop|goi|chen)\s+nay\b", norm
    ):
        return products_by_sku.get(str(last_prods[0]).upper())
    return None


_REDUNDANT_IMAGE_COMPOUND_RE = re.compile(
    r"(?:xem|coi|gửi|gui)\s+(?:thêm\s+)?(?:ảnh|hình|hình\s+ảnh)(?:\s+sản\s+phẩm|\s+sp|\s+mẫu|\s+này|\s+bao\s+bì)?"
    r"\s*(?:,\s*)?(?:hoặc|hay)\s+",
    re.IGNORECASE,
)
_REDUNDANT_IMAGE_STANDALONE_RE = re.compile(
    r"(?:^|(?<=[\n.!?]))[^\n.!?]*\b(?:muốn|cần)\s+(?:xem|coi|gửi|gui)\s+(?:thêm\s+)?(?:ảnh|hình|hình\s+ảnh)\b[^\n.!?]*[.!?]?",
    re.IGNORECASE,
)


_EMPTY_REPAIR_APOLOGY_CUES: tuple[str, ...] = (
    "de em kiem tra lai",
    "em se kiem tra lai",
    "kiem tra lai chinh xac",
    "cho em kiem tra lai",
    "kiem tra lai thong tin",
    "xac minh lai",
    "em xin loi ve su nham lan",
)


_REPAIR_META_PREFIX_CUES = (
    "tra loi lai",
    "dinh chinh",
    "sua lai thong tin",
    "sua lai cho chinh xac",
    "chinh sua lai",
    "viet lai cau tra loi",
    "cap nhat lai cau tra loi",
    "xin loi vi su nham lan",
    "nham lan truoc do",
    "noi lai cho chinh xac",
    "bao lai cho chinh xac",
)


def _strip_repair_meta_prefix(text: str) -> str:
    """Ẩn câu mở đầu tự sửa nội bộ ('Dạ em xin trả lời lại...') khi verifier vừa repair 1-shot."""
    raw = str(text or "")
    s = raw.strip()
    if not s:
        return raw

    def _is_repair_meta_clause(clause: str) -> bool:
        if len(clause) > 140 or re.search(r"\d", clause):
            return False
        norm_cl = normalize_text(clause)
        return any(cue in norm_cl for cue in _REPAIR_META_PREFIX_CUES)

    had_da = bool(re.match(r"^dạ\b", s, re.IGNORECASE))
    rest = ""
    if "\n" in s:
        first_line, tail = s.split("\n", 1)
        if _is_repair_meta_clause(first_line.strip()):
            rest = tail.lstrip(" \t\r\n")
    if not rest:
        colon_idx = s.find(":")
        if 0 < colon_idx <= 120:
            head = s[:colon_idx].strip()
            tail = s[colon_idx + 1 :].lstrip(" \t\r\n")
            if tail and _is_repair_meta_clause(head):
                rest = tail
    if not rest:
        m_sep = re.search(r"[.!?]\s+|,\s+", s)
        if m_sep and 0 < m_sep.start() <= 120:
            head = s[: m_sep.start()].strip()
            tail = s[m_sep.end() :].lstrip(" \t\r\n")
            if tail and _is_repair_meta_clause(head):
                rest = tail
    if not rest:
        return raw

    if had_da and not re.match(r"^dạ\b", rest, re.IGNORECASE):
        if re.match(r"^(?:DTNest|KhaNest|Baby\s+Joy|Okinawa|[A-Z]{2,}\b)", rest):
            rest = f"Dạ {rest}"
        elif rest[0].isalpha():
            rest = f"Dạ {rest[0].lower()}{rest[1:]}"
    return rest


def _dedupe_repeated_paragraphs(text: str) -> str:
    """Khử lặp đoạn/dòng trùng khít liên tiếp khi LLM bị kẹt lặp (kèm mảnh cắt cụt cuối cùng nếu đã lặp)."""
    raw = str(text or "")
    s = raw.strip()
    if not s:
        return raw
    blocks = [b.strip() for b in re.split(r"\n[ \t]*\n+", s) if b.strip()]
    kept_blocks: list[str] = []
    prev_norm = ""
    had_dup = False
    for b in blocks:
        sub_lines: list[str] = []
        prev_ln_norm = ""
        for ln in b.splitlines():
            ln_clean = ln.strip()
            ln_norm = re.sub(r"\s+", " ", ln_clean).lower()
            if ln_norm and ln_norm == prev_ln_norm:
                had_dup = True
                continue
            sub_lines.append(ln.rstrip())
            if ln_norm:
                prev_ln_norm = ln_norm
        block_clean = "\n".join(sub_lines).strip()
        if not block_clean:
            continue
        cur_norm = re.sub(r"\s+", " ", block_clean).lower()
        if cur_norm == prev_norm:
            had_dup = True
            continue
        if had_dup and prev_norm and len(cur_norm) >= 8 and prev_norm.startswith(cur_norm):
            continue
        kept_blocks.append(block_clean)
        prev_norm = cur_norm
    return "\n\n".join(kept_blocks) if kept_blocks else raw


def _is_empty_repair_apology(candidate: str, fallback_render: str) -> bool:
    """Chặn câu repair chỉ xin lỗi/chờ kiểm tra lại rỗng thông tin khi tool đã có fallback_render chuẩn từ DB."""
    if not (fallback_render or "").strip():
        return False
    norm_c = normalize_text(candidate)
    if not any(cue in norm_c for cue in _EMPTY_REPAIR_APOLOGY_CUES):
        return False
    if re.search(r"\d[\d.,]*\s*(?:d|dong|vnd|k)\b", _strip_accents_keep_punct(candidate)):
        return False
    return True


def _strip_redundant_image_offer(reply: str) -> str:
    """Bỏ vế hỏi thừa 'có muốn xem ảnh...' khi lượt trả lời đã tự đính kèm ảnh sản phẩm."""
    text = str(reply or "")
    if not text or not re.search(r"\b(?:xem|coi|gửi|gui)\s+(?:thêm\s+)?(?:ảnh|hình)\b", text, re.IGNORECASE):
        return text
    updated = _REDUNDANT_IMAGE_COMPOUND_RE.sub("", text)
    if updated != text:
        return re.sub(r"[ \t]{2,}", " ", updated).strip()
    cleaned = _REDUNDANT_IMAGE_STANDALONE_RE.sub("", text)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip() or text


def _recover_product_fallback_without_tools(
    raw_text: str,
    executor: AgentToolExecutor,
    products: list[dict[str, Any]],
    session: dict[str, Any],
) -> tuple[str, list[dict[str, Any]]] | None:
    """Khi LLM quên gọi tool và bị verifier chặn, tìm dòng gần nhất từ DB (không đính ảnh khi >=2 mẫu)."""
    norm_raw = normalize_text(raw_text)
    if not norm_raw:
        return None
    norm_raw = re.sub(r"\b(?:kh|k|ko)\s+duong\b", "khong duong", norm_raw)
    if not any(
        cue in norm_raw
        for cue in ("yen", "che", "rong nho", "thach", "baby joy", "chen", "khong duong")
    ):
        return None

    wants_chen = bool(re.search(r"\bchen\b", norm_raw))
    wants_no_sugar = "khong duong" in norm_raw
    if wants_chen and wants_no_sugar:
        exact_both = [
            p
            for p in products
            if "chen" in normalize_text(p.get("name") or "")
            and "khong duong" in normalize_text(p.get("name") or "")
        ]
        if not exact_both:
            no_sugar_hits = [
                p
                for p in products
                if "khong duong" in normalize_text(p.get("name") or "")
                and int(p.get("retail_price") or 0) > 0
            ][:2]
            chen_hits = [
                p
                for p in products
                if "chen" in normalize_text(p.get("name") or "")
                and int(p.get("retail_price") or 0) > 0
            ][:2]
            combined: list[dict[str, Any]] = []
            seen_sku: set[str] = set()
            for p in no_sugar_hits + chen_hits:
                su = str(p.get("sku") or "").upper()
                if su and su not in seen_sku:
                    seen_sku.add(su)
                    combined.append(p)
            if combined:
                session["last_products"] = [str(p["sku"]) for p in combined]
                lines = []
                for idx, p in enumerate(combined, 1):
                    lines.append(
                        f"{idx}. {_sanitize_copy(p['name'])}: {format_vnd(int(p['retail_price']))}"
                    )
                nums = ", ".join(str(i) for i in range(1, len(combined) + 1))
                reply = (
                    "Dạ hiện bên em chưa có mẫu yến sào dạng chén không đường ạ. "
                    "Mình có các mẫu gần nhất để anh/chị tham khảo:\n"
                    + "\n".join(lines)
                    + f"\n\nAnh/chị nhắn số ({nums}) để em gửi ảnh chi tiết hoặc tư vấn thêm nhé!"
                )
                return reply, []

    # Khi khách hỏi bẫy khuyến mãi / giảm giá / freeship kèm số lượng SP mà LLM quên gọi tool -> trả lời chính sách + báo giá 2 dòng phổ biến
    has_promo_claim = any(
        k in norm_raw for k in ("freeship", "free ship", "giam", "tang", "khuyen mai", "uu dai", "ship")
    )
    if has_promo_claim:
        m_qty = re.search(r"\b(\d{1,3})\s*(hu|hop|goi|loc|chen|khay|tho)\b", norm_raw)
        if m_qty:
            qty_n = max(1, min(999, int(m_qty.group(1))))
            unit_cue = m_qty.group(2)
            wants_single_jar = (
                unit_cue == "hu"
                and not any(k in norm_raw for k in ("loc", "hop qua", "khay", "6 hu", "4 hu"))
            )
            lk_promo = executor.execute("lookup_knowledge", {"query": raw_text, "topic": "promo"})
            lk_ship = (
                executor.execute("lookup_knowledge", {"query": raw_text, "topic": "shipping"})
                if any(k in norm_raw for k in ("ship", "freeship", "giao"))
                else {}
            )
            candidates: list[tuple[int, dict[str, Any]]] = []
            for p in products:
                price = int(p.get("retail_price") or 0)
                if price <= 0 or not is_online_product(p):
                    continue
                p_name_norm = normalize_text(p.get("name") or "")
                is_multi_pack = any(c in p_name_norm for c in ("loc", "hop qua", "khay", "6 hu", "4 hu"))
                if wants_single_jar and is_multi_pack:
                    continue
                if wants_single_jar and ("70ml" not in p_name_norm and "hu le" not in p_name_norm):
                    continue
                if "duong phen" in norm_raw and "duong phen" not in p_name_norm:
                    continue
                if "khong duong" in norm_raw and "khong duong" not in p_name_norm:
                    continue
                if "duong phen" in norm_raw and "tu vi" in p_name_norm and "tu vi" not in norm_raw:
                    continue
                if "yen" in norm_raw and "yen" not in p_name_norm:
                    continue
                score_p = 0
                if "khanest" in norm_raw and "khanest" in p_name_norm:
                    score_p += 10
                if "dtnest" in norm_raw and "dtnest" in p_name_norm:
                    score_p += 10
                candidates.append((score_p, p))

            candidates.sort(key=lambda pair: (-pair[0], int(pair[1].get("retail_price") or 0)))
            picked: list[dict[str, Any]] = []
            seen_brands: set[str] = set()
            for _, p in candidates:
                b_key = normalize_text(str(p.get("brand") or p.get("sku") or ""))
                if b_key not in seen_brands:
                    seen_brands.add(b_key)
                    picked.append(p)
                if len(picked) >= 2:
                    break

            if picked:
                quote_lines: list[str] = []
                for idx, p in enumerate(picked, 1):
                    q_res = executor.execute("quote_cart", {"items": [{"sku": p["sku"], "qty": qty_n}]})
                    if q_res.get("ok") and q_res.get("items"):
                        it = q_res["items"][0]
                        gift_txt = f" — Ưu đãi: {it['gift']}" if it.get("gift") else ""
                        quote_lines.append(
                            f"{idx}. {it['name']}: {qty_n} {it['unit']} = {q_res['total_display']} (chưa gồm phí ship){gift_txt}"
                        )
                if quote_lines:
                    session["last_products"] = [str(p["sku"]) for p in picked]
                    executor.cards = [executor._build_card(p) for p in picked]
                    policy_bits: list[str] = []
                    if any(k in norm_raw for k in ("giam", "%")):
                        policy_bits.append("Hiện bên em chỉ áp dụng ưu đãi tặng kèm theo từng dòng sản phẩm (không cộng dồn giảm thêm % ngoài chương trình).")
                    if any(k in norm_raw for k in ("freeship", "free ship")):
                        policy_bits.append("Về phí ship, hiện bên em chưa áp dụng freeship toàn quốc mặc định (cước tính theo đơn vị vận chuyển).")
                    elif lk_ship.get("found") and lk_ship.get("facts"):
                        policy_bits.append(str(lk_ship["facts"][0])[:200])
                    elif lk_promo.get("found") and lk_promo.get("facts") and not policy_bits:
                        policy_bits.append(str(lk_promo["facts"][0])[:200])

                    reply_parts = [
                        f"Dạ em báo tổng {qty_n} {unit_cue} cho các dòng phù hợp để anh/chị chọn ngay ạ:",
                        "\n".join(quote_lines),
                    ]
                    if policy_bits:
                        reply_parts.append(" ".join(policy_bits))
                    reply_parts.append("Anh/chị chọn số (1 hoặc 2) để em lên đơn hoặc gửi ảnh chi tiết nhé!")
                    return "\n\n".join(reply_parts), executor.resolved_output_cards()

    res = executor.execute("search_products", {"query": norm_raw, "limit": 5})
    if res.get("ok") and (res.get("products") or []):
        hits = res["products"]
        if 1 <= len(hits) <= 3 and executor.fallback_render:
            return strip_markdown(executor.fallback_render), executor.resolved_output_cards()
        if len(hits) >= 4 and executor.fallback_render:
            return strip_markdown(executor.fallback_render), []
    return None


def _build_session_product_facts(
    session: dict[str, Any],
    products_by_sku: dict[str, dict[str, Any]],
    promotions: dict[str, Any] | None = None,
) -> tuple[list[str], str]:
    """Dựng dòng trạng thái (kèm đối tượng + ưu đãi) và chuỗi sự thật chuẩn hóa cho Verifier từ last_products."""
    last_prods = session.get("last_products") or []
    prompt_lines: list[str] = []
    fact_lines: list[str] = []
    seen_urls: set[str] = set()
    for idx, sku in enumerate(last_prods[:10], 1):
        p = products_by_sku.get(str(sku).upper())
        if not p:
            continue
        price = int(p.get("retail_price") or 0)
        ptxt = format_vnd(price) if price > 0 else "liên hệ báo giá"
        name_clean = _sanitize_copy(str(p.get("name") or ""))
        targets = [str(t).replace("_", " ").strip() for t in (p.get("target_users") or []) if str(t).strip()]
        target_bit = f" | đối tượng: {', '.join(targets)}" if targets else ""
        promo_rule = get_sku_promo(p["sku"], promotions) if promotions else None
        promo_label = format_sku_promo_label(promo_rule, p["name"]) if promo_rule else ""
        promo_bit = f" | ưu đãi: {promo_label}" if promo_label else ""
        img_bit = "" if product_image_url(p["sku"]) else " [chưa có ảnh]"
        burl = str(p.get("buy_url") or "").strip()
        url_prompt_bit = f" | link mua: {burl}" if (burl and len(last_prods) == 1) else ""
        prompt_lines.append(
            f"  {idx}. {p['sku']} — {name_clean} ({ptxt}{target_bit}{promo_bit}{url_prompt_bit}){img_bit}"
        )
        fact_lines.append(f"{idx}. {name_clean}: {ptxt}{target_bit}{promo_bit}")
        if burl and burl not in seen_urls:
            seen_urls.add(burl)
            fact_lines.append(f"Link mua hàng: {burl}")
        notes_clean = _sanitize_copy(str(p.get("notes") or "").strip())
        if notes_clean:
            fact_lines.append(f"{name_clean} — {notes_clean}")
    return prompt_lines, "\n".join(fact_lines)


def _expire_stale_confirmation(order_state: dict[str, Any], current_turn_id: int) -> bool:
    """Tự động hạ cờ awaiting_confirmation nếu khách đã rẽ nhánh >=2 lượt xen giữa kể từ bảng tóm tắt."""
    draft = order_state.get("draft_order")
    if not isinstance(draft, dict) or not draft.get("awaiting_confirmation"):
        return False
    summary_turn = int(draft.get("summary_turn_id") or 0)
    if summary_turn > 0 and current_turn_id - summary_turn >= 3:
        draft["awaiting_confirmation"] = False
        draft.pop("summary_turn_id", None)
        if order_state.get("step") == "xác nhận":
            order_state["step"] = "đang điền"
        return True
    return False


def _format_last_order_prompt(session: dict[str, Any]) -> str:
    """Dựng dòng tóm tắt đơn vừa chốt (đã khử ký tự điều khiển) cho system prompt."""
    last_order = (session.get("order_state") or {}).get("last_order")
    if not isinstance(last_order, dict) or not last_order.get("id"):
        return ""
    items_desc = ", ".join(
        f"{it.get('qty')} {it.get('name') or it.get('sku')}"
        for it in (last_order.get("items") or [])
        if isinstance(it, dict)
    )
    gifts = [str(g).strip() for g in (last_order.get("promo_gifts") or []) if str(g).strip()]
    gift_bit = f" | Ưu đãi: {'; '.join(gifts)}" if gifts else ""
    total_disp = format_vnd(int(last_order.get("total_price") or 0))
    cname = _sanitize_prompt_field(last_order.get("customer_name"), 60)
    addr = _sanitize_prompt_field(last_order.get("address"), 160)
    phone = _sanitize_prompt_field(last_order.get("phone"), 20)
    return (
        f"Đơn hàng #{last_order['id']} | SP: {items_desc}{gift_bit} | "
        f"Tổng tiền hàng: {total_disp} (chưa gồm phí ship) | "
        f"Người nhận: {cname} | SĐT: {phone} | Địa chỉ: {addr}"
    )


def _build_last_order_verifier_facts(session: dict[str, Any], current_turn_id: int = 0) -> str:
    """Chỉ trích trường DB tin cậy (id, SP, ưu đãi, tổng tiền, SĐT) trong cửa sổ 10 lượt cho Verifier — KHÔNG đưa tên/địa chỉ khách."""
    last_order = (session.get("order_state") or {}).get("last_order")
    if not isinstance(last_order, dict) or not last_order.get("id"):
        return ""
    lo_turn = int(last_order.get("turn_id") or 0)
    if current_turn_id > 0 and lo_turn > 0 and (current_turn_id - lo_turn) > 10:
        return ""
    items_desc = ", ".join(
        f"{it.get('qty')} {it.get('name') or it.get('sku')}"
        for it in (last_order.get("items") or [])
        if isinstance(it, dict)
    )
    gifts = [str(g).strip() for g in (last_order.get("promo_gifts") or []) if str(g).strip()]
    gift_bit = f" | Ưu đãi: {'; '.join(gifts)}" if gifts else ""
    total_disp = format_vnd(int(last_order.get("total_price") or 0))
    phone = _sanitize_prompt_field(last_order.get("phone"), 20)
    return (
        f"Đơn hàng #{last_order['id']} | SP: {items_desc}{gift_bit} | "
        f"Tổng tiền hàng: {total_disp} (chưa gồm phí ship) | SĐT: {phone}"
    )


_PERSONA_RULES: dict[str, str] = {
    "elder": "Lễ phép, điềm đạm, câu ngắn rõ ràng dễ đọc; ưu tiên nhấn vị ít ngọt/không đường và cách dùng đơn giản, không dùng từ lóng.",
    "gift_buyer": "Lịch sự, chỉn chu; nhấn vào hộp quà sang trọng (hộp quà 6 hũ / chè yến cao cấp), báo giá và ưu đãi theo hộp rõ ràng.",
    "parent_kids": "Nhanh gọn, thực tế đúng nhịp phụ huynh bận rộn; đưa ngay điểm nổi bật cho bé (Taurine/Lysine/Canxi/độ tuổi dùng), giá và ưu đãi.",
    "casual_snack": "Gần gũi, vui vẻ tự nhiên như nhân viên trực page thật; trả lời gọn 2-3 câu về vị ngon, giá và ưu đãi.",
    "default": "Ngắn gọn, thân thiện như nhân viên bán hàng thật; đi thẳng vào giá và ưu đãi, không dài dòng.",
}


def _infer_customer_persona(
    session: dict[str, Any],
    products_by_sku: dict[str, dict[str, Any]],
    raw_user_message: str = "",
) -> tuple[str, str]:
    """Suy luận sắc thái tư vấn động (0đ API) theo xưng hô, đối tượng và nhóm sản phẩm đang xem."""
    compact = session.get("compact_state") or {}
    pronoun = str(compact.get("customer_pronoun") or session.get("customer_pronoun") or "").strip().lower()
    audience = normalize_text(str(compact.get("audience") or ""))
    msg_norm = normalize_text(raw_user_message)
    combined = f"{audience} {msg_norm}".strip()

    last_skus = [str(s).upper() for s in (session.get("last_products") or [])[:4]]
    last_prods = [products_by_sku[s] for s in last_skus if s in products_by_sku]
    last_cats = " ".join(normalize_text(str(p.get("category") or "")) for p in last_prods)
    last_names = " ".join(normalize_text(str(p.get("name") or "")) for p in last_prods)

    if pronoun in {"cô", "chú", "bác"} or any(
        k in combined for k in ("nguoi lon tuoi", "nguoi gia", "ong ba", "bo me", "ba me", "cao tuoi", "lon tuoi")
    ):
        return "elder", _PERSONA_RULES["elder"]

    if any(k in combined for k in ("qua tang", "qua bieu", "bieu sep", "qua tet", "hop qua", "tang qua", "bieu")) or (
        last_skus and all(s.endswith("HQ") or s in {"CYH2", "HCYTT"} for s in last_skus)
    ):
        return "gift_buyer", _PERSONA_RULES["gift_buyer"]

    if any(k in combined for k in ("tre em", "tre nho", "cho be", "em be", "chau ", "con nho", "bieng an", "coi xuong")) or (
        re.search(r"\b(?:be|\d{1,2}\s*tuoi)\b", msg_norm)
    ) or (
        last_prods and all("tre em" in normalize_text(" ".join(p.get("target_users") or [])) for p in last_prods)
    ):
        return "parent_kids", _PERSONA_RULES["parent_kids"]

    if any(k in combined for k in ("thach", "an vat", "rong nho", "baby joy", "nuoc trai cay")) or any(
        k in f"{last_cats} {last_names}" for k in ("thach", "rong nho", "baby joy")
    ):
        return "casual_snack", _PERSONA_RULES["casual_snack"]

    return "default", _PERSONA_RULES["default"]


def _resolve_self_pronoun(pronoun: str, region: str = "", raw_user_message: str = "") -> str:
    """Đồng bộ xưng hô tự thân ('con'/'cháu' với cô/chú/bác, 'em' với khách ngang vai)."""
    p = (pronoun or "").strip().lower()
    if p in {"cô", "chú", "bác"}:
        if (region or "").strip().lower() == "bac" or re.search(r"\bchau\b", normalize_text(raw_user_message)):
            return "cháu"
        return "con"
    return "em"


def _build_dynamic_state_prompt(
    session: dict[str, Any],
    products_by_sku: dict[str, dict[str, Any]],
    known_customer_phone: str,
    promotions: dict[str, Any] | None = None,
    current_turn_id: int = 0,
    raw_user_message: str = "",
) -> str:
    compact = session.get("compact_state") or {}
    pronoun = str(compact.get("customer_pronoun") or FORMAL_NEUTRAL_PRONOUN).strip() or FORMAL_NEUTRAL_PRONOUN
    region = str(compact.get("customer_region") or "neutral").strip() or "neutral"
    region_rule = build_region_style_rule(region, pronoun)
    self_pronoun = _resolve_self_pronoun(pronoun, region, raw_user_message)
    persona_key, persona_rule = _infer_customer_persona(session, products_by_sku, raw_user_message)

    lines = [
        "[TRẠNG THÁI PHIÊN HIỆN TẠI]",
        f"- Xưng hô với khách: gọi khách là '{pronoun}', xưng '{self_pronoun}'. {region_rule}",
        f"- Sắc thái tư vấn ({persona_key}): {persona_rule}",
    ]
    if known_customer_phone:
        lines.append(f"- SĐT khách từng cung cấp trong phiên: {_sanitize_prompt_field(known_customer_phone, 20)}")

    # Nạp ký ức ngữ cảnh đã nén (CHỈ cho prompt hiểu nhu cầu, KHÔNG đưa budget vào allowed_facts của Verifier)
    mem_bits: list[str] = []
    if compact.get("audience"):
        mem_bits.append(f"Đối tượng từng nêu: {_sanitize_prompt_field(compact['audience'], 80)}")
    if compact.get("budget"):
        mem_bits.append(
            f"Ngân sách từng nêu: {_sanitize_prompt_field(compact['budget'], 30)} "
            "(chỉ dùng lọc tầm giá SP, không lặp lại con số ngân sách này trong câu trả lời)"
        )
    order_state = session.get("order_state") or {}
    draft_order = order_state.get("draft_order")
    draft_dict = draft_order if isinstance(draft_order, dict) else {}
    if compact.get("customer_name") and not draft_dict.get("customer_name"):
        mem_bits.append(f"Tên khách từng nêu: {_sanitize_prompt_field(compact['customer_name'], 60)}")
    if compact.get("address") and not draft_dict.get("address"):
        mem_bits.append(f"Địa chỉ khách từng nêu: {_sanitize_prompt_field(compact['address'], 160)}")
    last_sku_set = {str(s).upper() for s in (session.get("last_products") or [])}
    extra_skus = [str(s).upper() for s in (compact.get("skus") or []) if str(s).upper() not in last_sku_set]
    if extra_skus:
        mem_bits.append(f"SKU từng quan tâm trước đó: {', '.join(extra_skus[:3])}")
    if mem_bits:
        lines.append("- Ký ức hội thoại trước đó: " + " | ".join(mem_bits))

    numbered, _ = _build_session_product_facts(session, products_by_sku, promotions)
    if numbered:
        lines.append("- Danh sách sản phẩm vừa gợi ý (khách nhắn số 1, 2... là chọn theo thứ tự này):")
        lines.extend(numbered)

    draft_cart = order_state.get("draft_cart") or []
    if draft_cart:
        cart_txt = ", ".join(f"{it.get('sku')} x {it.get('qty')}" for it in draft_cart if isinstance(it, dict))
        if cart_txt:
            lines.append(f"- Giỏ hàng tạm: {cart_txt}")

    if isinstance(draft_order, dict) and draft_order:
        items_txt = ", ".join(
            f"{it.get('sku')} x {it.get('qty')}"
            for it in (draft_order.get("items") or [])
            if isinstance(it, dict)
        )
        d_name = _sanitize_prompt_field(draft_order.get("customer_name"), 60) or "chưa có"
        d_phone = _sanitize_prompt_field(draft_order.get("phone"), 20) or "chưa có"
        d_addr = _sanitize_prompt_field(draft_order.get("address"), 160) or "chưa có"
        lines.append(
            "- Đơn hàng nháp đang mở: "
            f"SP=[{items_txt or 'chưa có'}], "
            f"Tên=[{d_name}], "
            f"SĐT=[{d_phone}], "
            f"Địa chỉ=[{d_addr}], "
            f"Đang chờ khách xác nhận={bool(draft_order.get('awaiting_confirmation'))}"
        )
        if draft_order.get("awaiting_confirmation"):
            summary_turn = int(draft_order.get("summary_turn_id") or 0)
            if current_turn_id > 0 and summary_turn > 0 and current_turn_id - summary_turn >= 2:
                lines.append(
                    "- CHỈ THỊ QUAN TRỌNG: Khách đã xem bảng tóm tắt nhưng vừa trao đổi xen giữa. "
                    "CHỈ gọi confirm_order nếu khách nói RÕ ý xác nhận chốt đơn ('xác nhận', 'chốt đơn', 'đặt luôn'); "
                    "KHÔNG gọi confirm_order nếu khách chỉ nhắn 'ok' / 'dạ' cho câu trả lời phụ."
                )
            else:
                lines.append(
                    "- CHỈ THỊ QUAN TRỌNG: Khách ĐÃ XEM bảng tóm tắt ở lượt trước. "
                    "Nếu tin nhắn này khách đồng ý/xác nhận/chốt ('xác nhận', 'ok chốt', 'chốt đơn', 'đồng ý'...), "
                    "hãy gọi NGAY confirm_order (KHÔNG gọi lại prepare_order_summary). Chỉ gọi prepare_order_summary nếu khách muốn sửa thông tin."
                )

    last_order_txt = _format_last_order_prompt(session)
    if last_order_txt:
        lo_id = (order_state.get("last_order") or {}).get("id")
        lines.append(f"- Đơn hàng vừa chốt gần nhất (chỉ đọc): {last_order_txt}")
        lines.append(
            f"- Lưu ý hậu đơn: Chỉ dùng thông tin đơn #{lo_id} để trả lời khi khách hỏi lại mã/tổng tiền; "
            f"nếu khách yêu cầu sửa địa chỉ/SĐT hoặc hủy đơn #{lo_id}, hãy gọi NGAY escalate_to_human kèm rõ mã đơn #{lo_id}."
        )
    return "\n".join(lines)


def _compact_tool_result_for_llm(tool_name: str, result: dict[str, Any]) -> dict[str, Any]:
    """Tạo bản sao gọn của kết quả tool chỉ để gửi LLM (không đột biến dict gốc, giữ nguyên 100% giá/SKU/cờ)."""
    if not isinstance(result, dict):
        return {}

    def _compact_product(p: Any) -> Any:
        if not isinstance(p, dict):
            return p
        out_p: dict[str, Any] = {}
        for pk, pv in p.items():
            if pk == "has_image":
                out_p[pk] = bool(pv)
                continue
            if pv is None or pv == "" or pv == []:
                continue
            if pk == "sales_channel" and pv == "online":
                continue
            if pk == "orderable" and pv is True:
                continue
            out_p[pk] = pv
        return out_p

    compacted: dict[str, Any] = {}
    for k, v in result.items():
        if k == "products" and isinstance(v, list):
            compacted[k] = [_compact_product(item) for item in v]
            continue
        if v is None or v == "":
            continue
        if isinstance(v, list) and not v and k not in ("products", "items"):
            continue
        compacted[k] = v
    return compacted


def _summarize_tool_trace_entry(name: str, args: Any, result: dict[str, Any]) -> dict[str, Any]:
    """Tóm tắt gọn 1 lần gọi tool cho trace (che SĐT, giới hạn độ dài)."""
    safe_args = _mask_trace_phones(args if isinstance(args, dict) else {})
    summary: dict[str, Any] = {}
    if isinstance(result, dict):
        if isinstance(result.get("products"), list):
            summary["count"] = len(result["products"])
        elif isinstance(result.get("items"), list):
            summary["count"] = len(result["items"])
        elif isinstance(result.get("sources"), list):
            summary["count"] = len(result["sources"])
        elif "sent_count" in result:
            summary["count"] = int(result.get("sent_count") or 0)
        for k in ("order_id", "ticket_id", "policy_disabled", "pkd_si", "error"):
            if result.get(k):
                summary[k] = result[k]
    return {
        "name": str(name or ""),
        "args": safe_args,
        "ok": bool(result.get("ok", True)) if isinstance(result, dict) else False,
        "summary": _mask_trace_phones(summary),
    }


_OFFLINE_ORDER_INTENT_RE = re.compile(
    r"\b(?:dat\s+don|len\s+don|dat\s+mua|chot\s+don|dat\s+\d|mua\s+\d|lay\s+\d|dat\s+mau|mua\s+mau|lay\s+mau)\b"
)
_OFFLINE_PRODUCT_SEARCH_RE = re.compile(
    r"\b(?:yen|rong\s+nho|thach|che\s+yen|sua\s+yen|baby\s+joy|khanest|dtnest|okinawa|"
    r"gia|bao\s+nhieu|san\s+pham|noi\s+bat|ban\s+chay|khong\s+duong|duong\s+phen|"
    r"tre\s+em|nguoi\s+gia|nguoi\s+lon\s+tuoi|hop\s+qua|loc|hu\s+le)\b"
)


def _try_offline_prepare_order(
    raw_text: str,
    norm: str,
    executor: AgentToolExecutor,
    products: list[dict[str, Any]],
    session: dict[str, Any],
    draft_order: Any,
) -> dict[str, Any] | None:
    """Tạo/cập nhật đơn nháp 2 bước trong chế độ offline (dùng lại prepare_order_summary)."""
    has_draft = isinstance(draft_order, dict) and not draft_order.get("awaiting_confirmation")
    phone_m = re.search(r"(?<!\d)(0\d{9})(?!\d)", re.sub(r"[\s.-](?=\d)", "", raw_text))
    name_m = re.search(r"(?:tên|người\s+nhận)\s*[:\-]?\s*([^,\n]+)", raw_text, re.IGNORECASE)
    addr_m = re.search(r"(?:địa\s+chỉ|đ/c|giao\s+(?:tới|về|ở))\s*[:\-]?\s*([^\n]+)", raw_text, re.IGNORECASE)
    wants_order = bool(_OFFLINE_ORDER_INTENT_RE.search(norm)) or (
        has_draft and bool(phone_m or name_m or addr_m)
    )
    if not wants_order:
        return None

    qty_m = re.search(r"\b(\d{1,3})\s*(?:hu|hop|loc|goi|chen|khay|thung|chai|lon|cai|sp)\b", norm)
    qty = int(qty_m.group(1)) if qty_m else 1
    sku = ""
    raw_upper = raw_text.upper()
    for p in products:
        sku_c = str(p.get("sku") or "").strip().upper()
        if sku_c and re.search(rf"(?<![A-Z0-9]){re.escape(sku_c)}(?![A-Z0-9])", raw_upper):
            sku = sku_c
            break
    if not sku:
        ord_m = re.search(r"\b(?:mau|so|sp)\s*(\d{1,2})\b", norm)
        last_prods = session.get("last_products") or []
        if ord_m and 1 <= int(ord_m.group(1)) <= len(last_prods):
            sku = str(last_prods[int(ord_m.group(1)) - 1]).strip()
    if not sku and _OFFLINE_ORDER_INTENT_RE.search(norm):
        prod_clause = re.split(r"(?:,|tên|người\s+nhận|sđt|sdt|địa\s+chỉ|đ/c)", raw_text, maxsplit=1, flags=re.IGNORECASE)[0]
        resolved = executor._resolve_sku(prod_clause)
        if resolved:
            sku = str(resolved.get("sku") or "").strip()

    args: dict[str, Any] = {}
    if sku:
        args["items"] = [{"sku": sku, "qty": qty}]
    if name_m:
        args["customer_name"] = re.split(r"\b(?:sđt|sdt|địa\s+chỉ|đ/c)\b", name_m.group(1), maxsplit=1, flags=re.IGNORECASE)[0].strip(" ,:-")
    if phone_m:
        args["phone"] = phone_m.group(1)
    if addr_m:
        args["address"] = re.split(r"(?:,\s*(?:sđt|sdt|tên|người\s+nhận)\b)", addr_m.group(1), maxsplit=1, flags=re.IGNORECASE)[0].strip(" ,:-")
    if not args:
        return None
    res = executor.execute("prepare_order_summary", args)
    msg = str(res.get("message") or executor.fallback_render or "").strip()
    if not msg:
        return None
    return {
        "reply": strip_markdown(msg),
        "intent": "order_flow",
        "matched_level": "offline_order_prepare",
        "mode_used": "offline_minimal",
        "cards": [],
        "order_saved": executor.order_saved,
        "support_saved": executor.support_saved,
        "tool_calls_log": ["prepare_order_summary"],
    }


def _minimal_offline_fallback(
    *,
    raw_text: str,
    executor: AgentToolExecutor,
    identity: dict[str, Any],
    products: list[dict[str, Any]],
    qa_list: list[dict[str, Any]],
    session: dict[str, Any],
    trace_attempts: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Nhánh dự phòng tối giản (~90 dòng) khi LLM_MODE=offline hoặc tất cả model đều lỗi."""
    norm = normalize_text(raw_text)
    hotline = str(identity.get("hotline") or "0833 83 11 83").strip()
    brand = str(identity.get("brand_name") or "DT Food — DT Group").strip()
    order_state = session.get("order_state") or {}
    draft_order = order_state.get("draft_order")
    attempts_copy = list(trace_attempts or [])

    def _with_trace(payload: dict[str, Any]) -> dict[str, Any]:
        payload["trace"] = {
            "model_used": "offline_minimal",
            "rounds": 0,
            "cache_hit": False,
            "attempts": attempts_copy,
            "tools": [{"name": t, "args": {}, "ok": True, "summary": {}} for t in (payload.get("tool_calls_log") or [])],
            "verifier": {"ok": True, "reason": "", "repaired": False, "fallback": False},
        }
        return payload

    # 1. Xử lý xác nhận / hủy đơn khi đang chờ xác nhận
    if isinstance(draft_order, dict) and draft_order.get("awaiting_confirmation"):
        summary_turn = int(draft_order.get("summary_turn_id") or 0)
        is_immediate_next = executor.turn_id == summary_turn + 1
        if norm in _OFFLINE_CONFIRM_EXACT or (is_immediate_next and norm in _OFFLINE_SHORT_CONFIRM_NEXT_TURN):
            res = executor.execute("confirm_order", {})
            if res.get("ok"):
                return _with_trace({
                    "reply": res["message"],
                    "intent": "order_flow",
                    "matched_level": "offline_order_confirm",
                    "mode_used": "offline_minimal",
                    "cards": executor.cards,
                    "order_saved": executor.order_saved,
                    "support_saved": executor.support_saved,
                    "tool_calls_log": ["confirm_order"],
                })
        if norm in _OFFLINE_CANCEL_EXACT:
            res = executor.execute("cancel_order", {})
            return _with_trace({
                "reply": res["message"],
                "intent": "order_flow",
                "matched_level": "offline_order_cancel",
                "mode_used": "offline_minimal",
                "cards": [],
                "order_saved": None,
                "support_saved": None,
                "tool_calls_log": ["cancel_order"],
            })

    # 1b. Chốt an toàn y tế tầng 0 (kể cả khi mất mạng/429 vẫn từ chối khẳng định chữa bệnh)
    if any(p in norm for p in UNSAFE_MEDICAL_PHRASES) or (
        any(k in norm for k in ("ung thu", "tieu duong", "huyet ap"))
        and any(k in norm for k in ("chua", "tri", "ngan ngua", "phong chong", "khoi"))
    ):
        return _with_trace({
            "reply": (
                f"Dạ sản phẩm của {brand} là thực phẩm dinh dưỡng bổ trợ sức khỏe, "
                "không phải là thuốc và không có tác dụng thay thế thuốc chữa bệnh ạ. "
                f"Anh/chị có thể tham khảo ý kiến bác sĩ hoặc gọi Hotline {hotline} để được tư vấn chọn dòng phù hợp nhé!"
            ),
            "intent": "guardrail_trap",
            "matched_level": "offline_medical_guard",
            "mode_used": "deterministic_guardrail",
            "cards": [],
            "order_saved": None,
            "support_saved": None,
            "tool_calls_log": [],
        })

    # 1c. Yêu cầu xem ảnh sản phẩm trong chế độ offline (tái dùng get_product_images; tránh bắt nhầm khiếu nại hàng vỡ)
    if norm and _OFFLINE_IMAGE_REQUEST_RE.search(norm) and not _OFFLINE_IMAGE_COMPLAINT_RE.search(norm):
        raw_upper_img = raw_text.upper()
        req_items: list[str] = []
        for p in products:
            sku_c = str(p.get("sku") or "").strip().upper()
            if sku_c and re.search(rf"(?<![A-Z0-9]){re.escape(sku_c)}(?![A-Z0-9])", raw_upper_img):
                req_items.append(sku_c)
        if not req_items:
            ord_hits = re.findall(r"(?:mau|so|sp)\s*(\d{1,2})\b", norm)
            if ord_hits:
                req_items = ord_hits[:3]
        if not req_items:
            rem_tokens = [tok for tok in norm.split() if tok not in _OFFLINE_IMAGE_FILLERS]
            rem_query = " ".join(rem_tokens).strip()
            if len(rem_query) >= 3:
                resolved_p = executor._resolve_sku(rem_query)
                req_items = [resolved_p["sku"]] if resolved_p else [rem_query]
        executor.execute("get_product_images", {"items": req_items} if req_items else {})
        return _with_trace({
            "reply": executor.fallback_render or f"Dạ anh/chị muốn xem ảnh mẫu nào bên {brand} ạ?",
            "intent": "product_price_recommend",
            "matched_level": "offline_product_images",
            "mode_used": "offline_minimal",
            "cards": executor.resolved_output_cards(),
            "order_saved": None,
            "support_saved": None,
            "tool_calls_log": ["get_product_images"],
        })

    # 2. Khách hỏi giá sỉ / chiết khấu đại lý (ưu tiên trước exact SKU) -> PKD + tạo support ticket
    if norm and (is_wholesale_context(norm) or is_b2b_partnership_inquiry(norm)):
        esc_res = executor.execute(
            "escalate_to_human",
            {"reason": f"Khách hỏi sỉ/đại lý (offline): {raw_text[:120]}"},
        )
        return _with_trace({
            "reply": str(esc_res.get("message") or executor.fallback_render or ""),
            "intent": "handoff",
            "matched_level": "offline_wholesale_pkd",
            "mode_used": "offline_minimal",
            "cards": [],
            "order_saved": None,
            "support_saved": executor.support_saved,
            "tool_calls_log": ["escalate_to_human"],
        })

    # 2b. Chính sách cửa hàng (ưu tiên trước exact SKU & Q&A để tránh báo giá lẻ nhầm hoặc rò DT58)
    if norm:
        pol = detect_policy_query(raw_text, norm, executor.policies_cfg, identity)
        if pol:
            pol_reply = _sanitize_copy(
                str(
                    pol.get("reply")
                    or pol.get("draft")
                    or pol.get("excerpt")
                    or pol.get("content")
                    or ""
                ).strip()
            )
            if pol_reply:
                return _with_trace({
                    "reply": pol_reply,
                    "intent": f"policy_{pol.get('key') or 'general'}",
                    "matched_level": "offline_policy",
                    "mode_used": "offline_minimal",
                    "cards": [],
                    "order_saved": None,
                    "support_saved": None,
                    "tool_calls_log": [],
                })
        # Thẻ van_chuyen tắt khiến detect_policy_query trả None -> dùng shipping_policy.note / handoff sạch, không rơi sang Q&A
        if any(re.search(rf"\b{re.escape(cue)}\b", norm) for cue in _OFFLINE_SHIPPING_CUES):
            ship_reply = _sanitize_copy(format_shipping_reply(executor.promotions, hotline))
            return _with_trace({
                "reply": ship_reply,
                "intent": "policy_van_chuyen",
                "matched_level": "offline_policy",
                "mode_used": "offline_minimal",
                "cards": [],
                "order_saved": None,
                "support_saved": None,
                "tool_calls_log": [],
            })

    # 2b-bis. Đặt/cập nhật đơn nháp 2 bước offline (phục vụ VPS network_mode=none)
    if norm:
        ord_prep = _try_offline_prepare_order(raw_text, norm, executor, products, session, draft_order)
        if ord_prep is not None:
            return _with_trace(ord_prep)

    # 2c. Tra trực tiếp theo đúng mã SKU có trong câu hỏi (giá bán lẻ)
    raw_upper = raw_text.upper()
    for p in products:
        sku = str(p.get("sku") or "").strip().upper()
        if sku and re.search(rf"(?<![A-Z0-9]){re.escape(sku)}(?![A-Z0-9])", raw_upper):
            price = int(p.get("retail_price") or 0)
            ptxt = format_vnd(price) if price > 0 else "liên hệ báo giá"
            promo = get_sku_promo(sku, executor.promotions)
            promo_bit = f" Hiện có ưu đãi: {format_sku_promo_label(promo, p['name'])}." if promo else ""
            reply = f"Dạ {_sanitize_copy(p['name'])} có giá niêm yết {ptxt}.{promo_bit} Anh/chị cần đặt mua hay xem thêm thông tin cứ nhắn em hoặc gọi Hotline {hotline} nhé!"
            return _with_trace({
                "reply": reply,
                "intent": "product_price_recommend",
                "matched_level": "offline_exact_sku",
                "mode_used": "offline_minimal",
                "cards": [executor._build_card(p, include_image=True)],
                "order_saved": None,
                "support_saved": None,
                "tool_calls_log": [],
            })

    # 3. Tra khớp trực tiếp exact_keywords trong kho Q&A (bỏ câu bẫy)
    if norm:
        for qa in qa_list:
            if qa.get("is_trap") or qa.get("category") == "cau_bay":
                continue
            exact_kws = [
                normalize_text(k)
                for k in str(qa.get("exact_keywords") or "").split("|")
                if normalize_text(k)
            ]
            if any(kw and kw in norm for kw in exact_kws):
                ans = _sanitize_copy(str(qa.get("answer") or "").strip())
                if ans:
                    return _with_trace({
                        "reply": ans,
                        "intent": "company_qa",
                        "matched_level": "offline_exact_qa",
                        "mode_used": "offline_minimal",
                        "cards": [],
                        "order_saved": None,
                        "support_saved": None,
                        "tool_calls_log": [],
                    })

    # 3b. Tìm kiếm sản phẩm tiếng Việt offline (chỉ khi có từ khóa SP/giá/đối tượng cụ thể)
    if norm and _OFFLINE_PRODUCT_SEARCH_RE.search(norm):
        sp_res = executor.execute("search_products", {"query": raw_text, "limit": 3})
        if sp_res.get("ok") and int(sp_res.get("count") or 0) > 0 and executor.fallback_render:
            return _with_trace({
                "reply": strip_markdown(executor.fallback_render),
                "intent": "product_price_recommend",
                "matched_level": "offline_product_search",
                "mode_used": "offline_minimal",
                "cards": executor.resolved_output_cards(),
                "order_saved": None,
                "support_saved": None,
                "tool_calls_log": ["search_products"],
            })

    # 3c. Tra Hybrid RAG Q&A offline cho câu hỏi rõ nghĩa (>=3 từ, bỏ câu chào/xin tư vấn chung)
    if norm and len(norm.split()) >= 3 and "tu van giup" not in norm:
        lk_res = executor.execute("lookup_knowledge", {"query": raw_text})
        if lk_res.get("ok") and lk_res.get("found") and executor.fallback_render:
            return _with_trace({
                "reply": strip_markdown(executor.fallback_render),
                "intent": "company_qa",
                "matched_level": "offline_rag_qa",
                "mode_used": "offline_minimal",
                "cards": [],
                "order_saved": None,
                "support_saved": None,
                "tool_calls_log": ["lookup_knowledge"],
            })

    # 4. Câu lịch sự báo bận + mời để lại SĐT / gọi Hotline
    reply = (
        f"Dạ hiện hệ thống tư vấn tự động của {brand} đang tạm bận một chút ạ. "
        f"Anh/chị vui lòng để lại SĐT hoặc gọi trực tiếp Hotline {hotline} để nhân viên hỗ trợ ngay cho mình nhé!"
    )
    return _with_trace({
        "reply": reply,
        "intent": "handoff",
        "matched_level": "offline_fallback",
        "mode_used": "offline_minimal",
        "cards": [],
        "order_saved": None,
        "support_saved": None,
        "tool_calls_log": [],
    })


class AgentCore:
    """Bộ điều phối Native Tool-Calling Agent chuẩn OpenAI-compatible."""

    async def _call_with_failover(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        *,
        deadline: float,
        temperature: float = 0.2,
        failed_in_turn: set[tuple[str, str]] | None = None,
        trace_attempts: list[dict[str, Any]] | None = None,
        round_num: int = 1,
    ) -> tuple[dict[str, Any], bool]:
        """Thử Primary trước; lỗi 429/400/5xx/timeout thì nhảy sang Backup chéo provider kèm Circuit-Breaker 3 trạng thái."""
        candidates = _build_configured_candidates()
        last_res: dict[str, Any] = {"ok": False, "content": "", "tool_calls": [], "model": "", "status_code": None, "error": "no_model"}

        for attempt in range(2):
            now = time.monotonic()
            failed_set = failed_in_turn or set()
            ready = [
                c
                for c in candidates
                if _MODEL_COOLDOWN_UNTIL.get((c[0], c[2]), 0.0) <= now
                and (c[0], c[2]) not in failed_set
                and (c[0], c[2]) not in _HALF_OPEN_IN_FLIGHT
            ]
            ordered = (
                ready + [c for c in candidates if c not in ready]
                if ready
                else sorted(
                    candidates,
                    key=lambda c: (
                        (c[0], c[2]) in _HALF_OPEN_IN_FLIGHT,
                        _MODEL_COOLDOWN_UNTIL.get((c[0], c[2]), 0.0),
                        (c[0], c[2]) in failed_set,
                    ),
                )
            )

            all_rate_limited = True
            for idx_c, (base_url, api_key, model_name, max_t, is_fb) in enumerate(ordered):
                rem = deadline - time.perf_counter()
                if rem < 0.8:
                    all_rate_limited = False
                    break
                cd_key = (base_url, model_name)
                has_more = idx_c < len(ordered) - 1
                if cd_key in _HALF_OPEN_IN_FLIGHT and has_more:
                    continue
                cb_state, _, _ = _compute_circuit_state(cd_key, time.monotonic())
                is_probe = cb_state == "half_open"
                call_timeout = (
                    min(max_t, max(1.5, rem - 2.0))
                    if has_more and rem > 2.2
                    else min(max_t, rem)
                )
                if is_probe:
                    call_timeout = min(call_timeout, _HALF_OPEN_PROBE_TIMEOUT_SEC)
                    _HALF_OPEN_IN_FLIGHT.add(cd_key)

                t_call = time.perf_counter()
                try:
                    res = await call_openai_with_tools(
                        messages=messages,
                        tools=tools,
                        model=model_name,
                        timeout_sec=call_timeout,
                        max_tokens=512,
                        temperature=temperature,
                        base_url=base_url,
                        api_key=api_key,
                    )
                    call_ms = int((time.perf_counter() - t_call) * 1000)
                    meta = _MODEL_CIRCUIT_META.setdefault(
                        cd_key,
                        {"consecutive_failures": 0, "total_calls": 0, "total_failovers": 0, "last_error": "", "last_latency_ms": 0},
                    )
                    meta["total_calls"] = int(meta.get("total_calls") or 0) + 1
                    meta["last_latency_ms"] = call_ms
                    if trace_attempts is not None and len(trace_attempts) < 8:
                        trace_attempts.append(
                            {
                                "model": model_name,
                                "host": (urlparse(base_url).hostname or ""),
                                "round": int(round_num),
                                "ok": bool(res.get("ok")),
                                "error": str(res.get("error") or ""),
                                "ms": call_ms,
                                "fallback": bool(is_fb),
                                "probe": is_probe,
                            }
                        )
                    if res.get("ok"):
                        _MODEL_COOLDOWN_UNTIL.pop(cd_key, None)
                        meta["consecutive_failures"] = 0
                        meta["last_error"] = ""
                        return res, is_fb
                    last_res = res
                    if failed_in_turn is not None:
                        failed_in_turn.add(cd_key)
                    err = str(res.get("error") or "")
                    status = res.get("status_code")
                    meta["last_error"] = err
                    if has_more:
                        meta["total_failovers"] = int(meta.get("total_failovers") or 0) + 1
                    if err == "rate_limited":
                        ra = res.get("retry_after")
                        cd = min(max(float(ra or 5.0), 2.0), 15.0)
                        _MODEL_COOLDOWN_UNTIL[cd_key] = time.monotonic() + cd
                    else:
                        all_rate_limited = False
                        if err == "empty_response":
                            meta["consecutive_failures"] = int(meta.get("consecutive_failures") or 0) + 1
                            _MODEL_COOLDOWN_UNTIL[cd_key] = time.monotonic() + _EMPTY_RESPONSE_COOLDOWN_SEC
                        elif (
                            err in ("timeout", "network_error")
                            or (isinstance(status, int) and status >= 500)
                            or err.startswith("http_5")
                        ):
                            failures = int(meta.get("consecutive_failures") or 0) + 1
                            meta["consecutive_failures"] = failures
                            ladder_cd = _OUTAGE_BACKOFF_LADDER[min(failures - 1, len(_OUTAGE_BACKOFF_LADDER) - 1)]
                            _MODEL_COOLDOWN_UNTIL[cd_key] = time.monotonic() + ladder_cd
                        elif (
                            (isinstance(status, int) and status in (401, 403, 404))
                            or err in ("http_401", "http_403", "http_404")
                        ):
                            meta["consecutive_failures"] = int(meta.get("consecutive_failures") or 0) + 1
                            _MODEL_COOLDOWN_UNTIL[cd_key] = time.monotonic() + _AUTH_NOTFOUND_COOLDOWN_SEC
                finally:
                    if is_probe:
                        _HALF_OPEN_IN_FLIGHT.discard(cd_key)

            if attempt == 0 and all_rate_limited and candidates and (deadline - time.perf_counter()) > 2.2:
                await asyncio.sleep(1.5)
                continue
            break

        return last_res, False

    async def run_turn(
        self,
        *,
        raw_text: str,
        user_id: str,
        channel: str,
        session: dict[str, Any],
        db: Database,
        identity: dict[str, Any],
        company_profile: dict[str, Any],
        promotions: dict[str, Any],
        policies_cfg: dict[str, Any],
        products: list[dict[str, Any]],
        qa_list: list[dict[str, Any]],
        known_customer_phone: str = "",
        dry_run: bool = False,
    ) -> dict[str, Any]:
        order_state = session.setdefault("order_state", {})
        turn_id = int(order_state.get("turn_id") or 1)
        _expire_stale_confirmation(order_state, turn_id)

        # Pre-Guard 0ms: Chặn Prompt Injection / ép đổi giá ác ý trước khi tốn token
        if _is_prompt_injection(raw_text):
            hotline = str(identity.get("hotline") or "0833 83 11 83").strip()
            return {
                "reply": (
                    "Dạ em không thể thay đổi giá bán niêm yết hay bỏ qua quy định bán hàng của công ty ạ. "
                    f"Anh/chị cần tư vấn đúng giá và ưu đãi hiện hành cứ nhắn em hoặc gọi Hotline {hotline} nhé!"
                ),
                "intent": "guardrail_trap",
                "matched_level": "pre_guard_injection",
                "mode_used": "deterministic_guardrail",
                "cards": [],
                "order_saved": None,
                "support_saved": None,
                "tool_calls_log": [],
                "trace": {
                    "model_used": "deterministic",
                    "rounds": 0,
                    "cache_hit": False,
                    "attempts": [],
                    "tools": [],
                    "verifier": {"ok": True, "reason": "", "repaired": False, "fallback": False},
                },
            }

        # Pre-Guard 0ms: Bẫy toán khuyến mãi có giá trần cụ thể (vd "2 món 22k + 1 món 42k")
        promo_trap = detect_and_solve_promo_trap(
            raw_text,
            promotions=promotions,
            brand_name=str(identity.get("brand_name") or ""),
        )
        if promo_trap and promo_trap.get("reply"):
            return {
                "reply": str(promo_trap["reply"]),
                "intent": "hard_pricing_promo_trap",
                "matched_level": "pre_guard_math",
                "mode_used": "deterministic_pricing",
                "cards": [],
                "order_saved": None,
                "support_saved": None,
                "tool_calls_log": [],
                "trace": {
                    "model_used": "deterministic",
                    "rounds": 0,
                    "cache_hit": False,
                    "attempts": [],
                    "tools": [],
                    "verifier": {"ok": True, "reason": "", "repaired": False, "fallback": False},
                },
            }

        executor = AgentToolExecutor(
            db=db,
            user_id=user_id,
            channel=channel,
            session=session,
            turn_id=turn_id,
            identity=identity,
            company_profile=company_profile,
            promotions=promotions,
            policies_cfg=policies_cfg,
            products=products,
            qa_list=qa_list,
            known_customer_phone=known_customer_phone,
            raw_user_message=raw_text,
            dry_run=dry_run,
        )

        # Chế độ offline hoặc cả Primary lẫn Backup đều thiếu cấu hình live API -> Fallback tối giản
        has_primary_agent = bool(settings.has_openai_config and settings.llm_agent_model)
        has_backup_agent = bool(settings.has_backup_openai_config and settings.llm_backup_models)
        if settings.llm_mode == "offline" or (not has_primary_agent and not has_backup_agent):
            return _minimal_offline_fallback(
                raw_text=raw_text,
                executor=executor,
                identity=identity,
                products=products,
                qa_list=qa_list,
                session=session,
            )

        # Pha 2: Stateless Read-Only L2 Cache (~2ms, 0 token) — replay đầy đủ cards & last_products
        l2_cacheable = _is_agent_turn_cacheable(raw_text, session, known_customer_phone, dry_run)
        l2_key: tuple[Any, ...] | None = None
        l2_gen_at_start = _AGENT_DATA_GEN
        if l2_cacheable:
            l2_key = _build_agent_l2_key(
                raw_text=raw_text,
                session=session,
                db=db,
                identity=identity,
                policies_cfg=policies_cfg,
                products=products,
                qa_list=qa_list,
                promotions=promotions,
            )
            cached = _AGENT_L2_CACHE.get(l2_key)
            now_mono = time.monotonic()
            if cached is not None:
                exp_ts, entry = cached
                if now_mono <= exp_ts:
                    _AGENT_L2_CACHE.move_to_end(l2_key)
                    record_l2_cache_hit()
                    replayed_skus = list(entry.get("last_products") or [])
                    if replayed_skus:
                        session["last_products"] = replayed_skus
                    return {
                        "reply": str(entry["reply"]),
                        "intent": str(entry["intent"]),
                        "matched_level": str(entry["matched_level"]),
                        "mode_used": "agent_l2_cache",
                        "cards": _clone_cards(entry.get("cards")),
                        "order_saved": None,
                        "support_saved": None,
                        "tool_calls_log": list(entry.get("tool_calls_log") or []),
                        "trace": {
                            "model_used": str(entry.get("model_used") or ""),
                            "rounds": 0,
                            "cache_hit": True,
                            "attempts": [],
                            "tools": [],
                            "verifier": {"ok": True, "reason": "", "repaired": False, "fallback": False},
                        },
                    }
                _AGENT_L2_CACHE.pop(l2_key, None)
            record_l2_cache_miss()

        static_sys = _build_static_system_prompt(identity, products)
        dynamic_sys = _build_dynamic_state_prompt(
            session,
            executor.by_sku,
            known_customer_phone,
            promotions=promotions,
            current_turn_id=turn_id,
            raw_user_message=raw_text,
        )
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": static_sys},
            {"role": "system", "content": dynamic_sys},
        ]

        history = session.get("history") or []
        recent_history = history[-HISTORY_WINDOW_MESSAGES:]
        for h in recent_history:
            role = h.get("role")
            content = str(h.get("content") or "").strip()
            if role not in ("user", "assistant") or not content:
                continue
            # Không bơm lại câu fallback từ chối nội bộ vào lịch sử LLM để tránh vòng lặp tự bắt chước
            if role == "assistant":
                norm_h = normalize_text(content)
                if any(marker in norm_h for marker in _POISONED_FALLBACK_MARKERS):
                    continue
            else:
                content = _strip_spoofed_internal_tags(content)
                if not content:
                    continue
            messages.append({"role": role, "content": content})
        messages.append({"role": "user", "content": _strip_spoofed_internal_tags(raw_text) or "..."})

        total_budget = min(
            24.0,
            max(
                6.0,
                settings.llm_agent_primary_timeout_sec + settings.llm_agent_fallback_timeout_sec * 2.5,
            ),
        )
        deadline = time.perf_counter() + total_budget
        failed_in_turn: set[tuple[str, str]] = set()
        used_fallback_model = False
        tool_calls_log: list[str] = []
        trace_attempts: list[dict[str, Any]] = []
        trace_tools: list[dict[str, Any]] = []
        last_ok_model = ""
        rounds_used = 0
        final_reply = ""

        for _round in range(MAX_TOOL_ROUNDS):
            rounds_used = _round + 1
            llm_res, is_fb = await self._call_with_failover(
                messages,
                AGENT_TOOL_SCHEMAS,
                deadline=deadline,
                failed_in_turn=failed_in_turn,
                trace_attempts=trace_attempts,
                round_num=rounds_used,
            )
            used_fallback_model = used_fallback_model or is_fb
            if not llm_res.get("ok"):
                if executor.fallback_render:
                    final_reply = executor.fallback_render
                    break
                return _minimal_offline_fallback(
                    raw_text=raw_text,
                    executor=executor,
                    identity=identity,
                    products=products,
                    qa_list=qa_list,
                    session=session,
                    trace_attempts=trace_attempts,
                )
            last_ok_model = str(llm_res.get("model") or last_ok_model)

            tcs = llm_res.get("tool_calls") or []
            if not tcs:
                final_reply = str(llm_res.get("content") or "").strip()
                break

            # Ghi nhận lượt assistant gọi tool đúng chuẩn OpenAI
            messages.append(
                {
                    "role": "assistant",
                    "content": llm_res.get("content") or None,
                    "tool_calls": [
                        {
                            "id": tc["id"],
                            "type": "function",
                            "function": {
                                "name": tc["name"],
                                "arguments": tc["raw_arguments"],
                            },
                        }
                        for tc in tcs
                    ],
                }
            )
            for tc in tcs:
                tool_calls_log.append(tc["name"])
                try:
                    result = executor.execute(tc["name"], tc["arguments"])
                except Exception:
                    result = {"ok": False, "error": "tool_execution_error"}
                trace_tools.append(_summarize_tool_trace_entry(tc["name"], tc["arguments"], result))
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc["id"],
                        "name": tc["name"],
                        "content": json.dumps(
                            _compact_tool_result_for_llm(tc["name"], result),
                            ensure_ascii=False,
                            separators=(",", ":"),
                        ),
                    }
                )
        else:
            # Chạm trần MAX_TOOL_ROUNDS mà vẫn chưa có text chốt -> tổng hợp cuối không cho gọi tool
            if (deadline - time.perf_counter()) > 1.0:
                rounds_used += 1
                synth_res, is_fb = await self._call_with_failover(
                    messages,
                    None,
                    deadline=deadline,
                    temperature=0.1,
                    failed_in_turn=failed_in_turn,
                    trace_attempts=trace_attempts,
                    round_num=rounds_used,
                )
                used_fallback_model = used_fallback_model or is_fb
                if synth_res.get("ok") and synth_res.get("content"):
                    last_ok_model = str(synth_res.get("model") or last_ok_model)
                    final_reply = str(synth_res["content"]).strip()
            if not final_reply:
                final_reply = executor.fallback_render

        if not final_reply:
            if executor.fallback_render:
                final_reply = executor.fallback_render
            else:
                return _minimal_offline_fallback(
                    raw_text=raw_text,
                    executor=executor,
                    identity=identity,
                    products=products,
                    qa_list=qa_list,
                    session=session,
                    trace_attempts=trace_attempts,
                )

        # Chống ảo giác hành động (1): Tự báo "đã chốt đơn / mã đơn giả" mà CHƯA gọi confirm_order
        # (Miễn trừ khi khách đang tra cứu lại last_order đã chốt thật trong DB và không có draft_order đang mở)
        norm_final = normalize_text(final_reply)
        cur_order_state = session.get("order_state") or {}
        draft_now = cur_order_state.get("draft_order")
        last_order_now = cur_order_state.get("last_order")
        is_valid_post_order_recall = bool(
            not draft_now
            and isinstance(last_order_now, dict)
            and int(last_order_now.get("id") or 0) > 0
            and f"#{last_order_now['id']}" in final_reply
        )
        fake_confirm = bool(
            "confirm_order" not in tool_calls_log
            and not is_valid_post_order_recall
            and _FAKE_ORDER_CONFIRM_RE.search(norm_final)
        )
        hollow_deferral = bool(not tool_calls_log and len(final_reply) <= 180 and _HOLLOW_DEFERRAL_RE.search(norm_final))
        if (fake_confirm or hollow_deferral) and (deadline - time.perf_counter()) > 1.2:
            nudge = (
                "[HỆ THỐNG] Bạn CHƯA gọi confirm_order nên đơn hàng CHƯA được lưu vào hệ thống! "
                "Tuyệt đối không tự bịa mã đơn. Hãy gọi NGAY confirm_order (nếu khách xác nhận từ bảng tóm tắt) "
                "hoặc prepare_order_summary ngay trong lượt này."
                if fake_confirm
                else "[HỆ THỐNG] Không hứa kiểm tra sau — hãy gọi NGAY công cụ phù hợp (search_products / quote_cart / prepare_order_summary / lookup_knowledge) trong lượt này để trả lời đầy đủ cho khách."
            )
            messages.append({"role": "assistant", "content": final_reply})
            messages.append({"role": "user", "content": nudge})
            rounds_used += 1
            retry_res, is_fb = await self._call_with_failover(
                messages,
                AGENT_TOOL_SCHEMAS,
                deadline=deadline,
                temperature=0.1,
                failed_in_turn=failed_in_turn,
                trace_attempts=trace_attempts,
                round_num=rounds_used,
            )
            used_fallback_model = used_fallback_model or is_fb
            if retry_res.get("ok"):
                last_ok_model = str(retry_res.get("model") or last_ok_model)
                retry_tcs = retry_res.get("tool_calls") or []
                if retry_tcs:
                    messages.append(
                        {
                            "role": "assistant",
                            "content": retry_res.get("content") or None,
                            "tool_calls": [
                                {"id": tc["id"], "type": "function", "function": {"name": tc["name"], "arguments": tc["raw_arguments"]}}
                                for tc in retry_tcs
                            ],
                        }
                    )
                    for tc in retry_tcs:
                        tool_calls_log.append(tc["name"])
                        try:
                            r_tool = executor.execute(tc["name"], tc["arguments"])
                        except Exception:
                            r_tool = {"ok": False, "error": "tool_execution_error"}
                        trace_tools.append(_summarize_tool_trace_entry(tc["name"], tc["arguments"], r_tool))
                        messages.append(
                            {
                                "role": "tool",
                                "tool_call_id": tc["id"],
                                "name": tc["name"],
                                "content": json.dumps(
                                    _compact_tool_result_for_llm(tc["name"], r_tool),
                                    ensure_ascii=False,
                                    separators=(",", ":"),
                                ),
                            }
                        )
                    if (deadline - time.perf_counter()) > 1.0:
                        rounds_used += 1
                        fin2, is_fb2 = await self._call_with_failover(
                            messages,
                            None,
                            deadline=deadline,
                            temperature=0.1,
                            failed_in_turn=failed_in_turn,
                            trace_attempts=trace_attempts,
                            round_num=rounds_used,
                        )
                        used_fallback_model = used_fallback_model or is_fb2
                        if fin2.get("ok") and fin2.get("content"):
                            last_ok_model = str(fin2.get("model") or last_ok_model)
                            final_reply = str(fin2["content"]).strip()
                        elif executor.fallback_render:
                            final_reply = executor.fallback_render
                    elif executor.fallback_render:
                        final_reply = executor.fallback_render
                elif retry_res.get("content"):
                    final_reply = str(retry_res["content"]).strip()
        # Bảo vệ cuối cùng: nếu vẫn tự nói "đã chốt đơn" mà chưa lưu đơn thật -> thay bằng fallback an toàn
        is_valid_recall_after = bool(
            not draft_now
            and isinstance(last_order_now, dict)
            and int(last_order_now.get("id") or 0) > 0
            and f"#{last_order_now['id']}" in final_reply
        )
        if (
            "confirm_order" not in tool_calls_log
            and not is_valid_recall_after
            and _FAKE_ORDER_CONFIRM_RE.search(normalize_text(final_reply))
        ):
            if isinstance(draft_now, dict) and draft_now.get("summary_text"):
                final_reply = str(draft_now["summary_text"])
            else:
                hotline = str(identity.get("hotline") or "").strip()
                hot_bit = f" hoặc gọi Hotline {hotline}" if hotline else ""
                final_reply = f"Dạ đơn hàng chưa được ghi nhận vào hệ thống ạ. Anh/chị nhắn 'Xác nhận' sau bảng tóm tắt{hot_bit} để em lên đơn chính thức nhé!"

        # Chuẩn hóa plain-text, khử lặp đoạn và bỏ ngoặc mã SKU khi khách không hỏi mã
        cleaned_reply = _dedupe_repeated_paragraphs(strip_markdown(final_reply))
        cleaned_reply = strip_unsolicited_sku(cleaned_reply, raw_text, "")

        # Gom nguồn sự thật đã xác minh trong lượt + last_products trong DB + lịch sử báo giá gần nhất
        prior_assistant_facts = "\n".join(
            str(m.get("content") or "")
            for m in recent_history[-4:]
            if m.get("role") == "assistant"
            and not any(mk in normalize_text(str(m.get("content") or "")) for mk in _POISONED_FALLBACK_MARKERS)
        )
        _, session_product_facts = _build_session_product_facts(session, executor.by_sku, promotions)
        last_order_facts = _build_last_order_verifier_facts(session, current_turn_id=turn_id)
        allowed_parts = list(executor.verified_facts)
        if session_product_facts:
            allowed_parts.append(session_product_facts)
        if last_order_facts:
            allowed_parts.append(last_order_facts)
        if prior_assistant_facts:
            allowed_parts.append(prior_assistant_facts)
        allowed_facts = "\n".join(allowed_parts)

        verifier_fallback_reason = ""
        verifier_repaired = False
        ok_ver, ver_reason = verify_agent_reply(
            cleaned_reply, allowed_facts, allow_long_summary=True, user_message=raw_text
        )
        if not ok_ver:
            # 1-shot self-repair trong phần ngân sách thời gian còn lại (mở tool nếu chưa gọi tool nào)
            repaired = ""
            if (deadline - time.perf_counter()) > 1.0:
                allow_repair_tools = not tool_calls_log and (deadline - time.perf_counter()) > 1.5
                repair_messages = messages + [
                    {"role": "assistant", "content": final_reply},
                    {
                        "role": "user",
                        "content": (
                            f"[HỆ THỐNG HẬU KIỂM] Câu trả lời vừa rồi vi phạm ({ver_reason}). "
                            + (
                                "Nếu thiếu dữ liệu sản phẩm/chính sách, hãy gọi NGAY công cụ phù hợp; "
                                if allow_repair_tools
                                else ""
                            )
                            + "Hãy viết lại ngắn gọn bằng văn bản thuần (không Markdown, không từ 'quy cách'), "
                            "chỉ dùng đúng giá bán, đối tượng và ưu đãi từ dữ liệu đã cung cấp, tuyệt đối không bịa giá/freeship/chữa bệnh. "
                            "Trả lời thẳng vào câu hỏi khách như lượt trả lời đầu tiên, tuyệt đối không mở đầu kiểu 'em xin trả lời lại', 'em xin đính chính' hay nhắc tới lỗi trước đó."
                        ),
                    },
                ]
                rounds_used += 1
                rep_res, is_fb = await self._call_with_failover(
                    repair_messages,
                    AGENT_TOOL_SCHEMAS if allow_repair_tools else None,
                    deadline=deadline,
                    temperature=0.1,
                    failed_in_turn=failed_in_turn,
                    trace_attempts=trace_attempts,
                    round_num=rounds_used,
                )
                used_fallback_model = used_fallback_model or is_fb
                if rep_res.get("ok"):
                    last_ok_model = str(rep_res.get("model") or last_ok_model)
                    rep_tcs = rep_res.get("tool_calls") or []
                    if rep_tcs:
                        repair_messages.append(
                            {
                                "role": "assistant",
                                "content": rep_res.get("content") or None,
                                "tool_calls": [
                                    {"id": tc["id"], "type": "function", "function": {"name": tc["name"], "arguments": tc["raw_arguments"]}}
                                    for tc in rep_tcs
                                ],
                            }
                        )
                        for tc in rep_tcs:
                            tool_calls_log.append(tc["name"])
                            try:
                                r_tool = executor.execute(tc["name"], tc["arguments"])
                            except Exception:
                                r_tool = {"ok": False, "error": "tool_execution_error"}
                            trace_tools.append(_summarize_tool_trace_entry(tc["name"], tc["arguments"], r_tool))
                            repair_messages.append(
                                {
                                    "role": "tool",
                                    "tool_call_id": tc["id"],
                                    "name": tc["name"],
                                    "content": json.dumps(
                                        _compact_tool_result_for_llm(tc["name"], r_tool),
                                        ensure_ascii=False,
                                        separators=(",", ":"),
                                    ),
                                }
                            )
                        _, refreshed_session_facts = _build_session_product_facts(session, executor.by_sku, promotions)
                        refreshed_last_order_facts = _build_last_order_verifier_facts(session, current_turn_id=turn_id)
                        allowed_facts = "\n".join(
                            list(executor.verified_facts)
                            + ([refreshed_session_facts] if refreshed_session_facts else [])
                            + ([refreshed_last_order_facts] if refreshed_last_order_facts else [])
                            + ([prior_assistant_facts] if prior_assistant_facts else [])
                        )
                        if (deadline - time.perf_counter()) > 1.0:
                            rounds_used += 1
                            rep_fin, is_fb_fin = await self._call_with_failover(
                                repair_messages,
                                None,
                                deadline=deadline,
                                temperature=0.1,
                                failed_in_turn=failed_in_turn,
                                trace_attempts=trace_attempts,
                                round_num=rounds_used,
                            )
                            used_fallback_model = used_fallback_model or is_fb_fin
                            if rep_fin.get("ok") and rep_fin.get("content"):
                                last_ok_model = str(rep_fin.get("model") or last_ok_model)
                                cand_rep = strip_unsolicited_sku(
                                    _dedupe_repeated_paragraphs(strip_markdown(rep_fin["content"])), raw_text, ""
                                )
                                ok_rep, _ = verify_agent_reply(
                                    cand_rep, allowed_facts, allow_long_summary=True, user_message=raw_text
                                )
                                if ok_rep and not _is_empty_repair_apology(cand_rep, executor.fallback_render):
                                    repaired = cand_rep
                    elif rep_res.get("content"):
                        cand_rep = strip_unsolicited_sku(
                            _dedupe_repeated_paragraphs(strip_markdown(rep_res["content"])), raw_text, ""
                        )
                        ok_rep, _ = verify_agent_reply(
                            cand_rep, allowed_facts, allow_long_summary=True, user_message=raw_text
                        )
                        if ok_rep and not _is_empty_repair_apology(cand_rep, executor.fallback_render):
                            repaired = cand_rep
            if repaired:
                cleaned_reply = _strip_repair_meta_prefix(repaired)
                verifier_repaired = True
            elif executor.fallback_render:
                verifier_fallback_reason = f"tool_fallback:{ver_reason}"
                cleaned_reply = strip_markdown(executor.fallback_render)
            else:
                recovered = (
                    _recover_product_fallback_without_tools(raw_text, executor, products, session)
                    if not tool_calls_log
                    else None
                )
                if recovered is not None:
                    cleaned_reply, recovered_cards = recovered
                    verifier_fallback_reason = f"recovered:{ver_reason}"
                    executor.cards = recovered_cards
                    if recovered_cards == []:
                        executor._turn_search_cards = []
                    if executor.last_intent == "general":
                        executor.last_intent = "product_price_recommend"
                else:
                    verifier_fallback_reason = ver_reason
                    hotline = str(identity.get("hotline") or "0833 83 11 83").strip()
                    cleaned_reply = (
                        f"Dạ để đảm bảo thông tin chính xác nhất, anh/chị nhắn rõ tên sản phẩm cần xem "
                        f"hoặc gọi Hotline {hotline} để bên em hỗ trợ ngay nhé!"
                    )

        mode_used = "agent_fallback_model" if used_fallback_model else "agent_live"
        intent = executor.last_intent if (tool_calls_log or executor.last_intent != "general") else "general_chat"
        if verifier_fallback_reason:
            matched_level = f"verifier_fallback:{verifier_fallback_reason}"
        else:
            matched_level = f"tools:{','.join(dict.fromkeys(tool_calls_log))}" if tool_calls_log else "agent_direct"
        out_cards = executor.resolved_output_cards(final_reply=cleaned_reply)
        executor.sync_last_products_from_reply(cleaned_reply)
        # Case #45: LLM trả lời thẳng 1 mẫu trong last_products không gọi tool -> tự đính kèm 1 ảnh nếu mẫu có ảnh
        if (
            not out_cards
            and not executor._explicit_image_called
            and not verifier_fallback_reason
            and not executor.order_saved
            and not executor.support_saved
            and intent not in ("handoff", "guardrail_trap", "order_flow")
        ):
            ref_prod = _resolve_single_referenced_product(raw_text, session, executor.by_sku)
            if ref_prod and product_image_url(str(ref_prod.get("sku") or "")):
                out_cards = [executor._build_card(ref_prod, include_image=True)]
                if intent == "general_chat":
                    intent = "product_price_recommend"
        if any(str(c.get("image_url") or "").strip() for c in out_cards if isinstance(c, dict)):
            cleaned_reply = _strip_redundant_image_offer(cleaned_reply)
        if (
            l2_cacheable
            and l2_key is not None
            and _AGENT_DATA_GEN == l2_gen_at_start
            and _is_agent_result_cacheable(
                mode_used=mode_used,
                verifier_fallback_reason=verifier_fallback_reason,
                executor=executor,
                session=session,
                tool_calls_log=tool_calls_log,
                cleaned_reply=cleaned_reply,
            )
        ):
            ttl_sec = int(getattr(settings, "llm_cache_ttl_sec", 300) or 0)
            if ttl_sec > 0:
                _AGENT_L2_CACHE[l2_key] = (
                    time.monotonic() + ttl_sec,
                    {
                        "reply": cleaned_reply,
                        "intent": intent,
                        "matched_level": matched_level,
                        "cards": _clone_cards(out_cards),
                        "last_products": list(session.get("last_products") or []),
                        "tool_calls_log": list(tool_calls_log),
                        "model_used": last_ok_model,
                    },
                )
                _AGENT_L2_CACHE.move_to_end(l2_key)
                while len(_AGENT_L2_CACHE) > _AGENT_L2_MAX_SIZE:
                    _AGENT_L2_CACHE.popitem(last=False)

        return {
            "reply": cleaned_reply,
            "intent": intent,
            "matched_level": matched_level,
            "mode_used": mode_used,
            "cards": out_cards,
            "order_saved": executor.order_saved,
            "support_saved": executor.support_saved,
            "tool_calls_log": tool_calls_log,
            "trace": {
                "model_used": last_ok_model,
                "rounds": rounds_used,
                "cache_hit": False,
                "attempts": trace_attempts,
                "tools": trace_tools,
                "verifier": {
                    "ok": bool(ok_ver),
                    "reason": str(ver_reason or ""),
                    "repaired": verifier_repaired,
                    "fallback": bool(verifier_fallback_reason),
                },
            },
        }
