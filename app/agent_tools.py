"""6 Deterministic Commerce Tools + OpenAI Function-Calling Schemas cho Enterprise Sales Agent."""

from __future__ import annotations

import math
import re
import unicodedata
from typing import Any

from rapidfuzz import fuzz

from app.database import Database
from app.guardrails import (
    answer_cert_question,
    answer_promo_claim,
    detect_policy_query,
    format_shipping_reply,
    is_b2b_partnership_inquiry,
    is_cert_question,
    is_wholesale_context,
    lookup_company_profile_answer,
)
from app.llm_client import _strip_accents_keep_punct
from app.pricing import (
    calculate_cart,
    format_sku_promo_label,
    format_vnd,
    get_sku_promo,
    infer_product_unit,
    is_online_product,
    normalize_text,
)
from app.product_images import product_image_url
from app.qa_rag import search_qa_hybrid

VN_PHONE_RE = re.compile(r"^0[35789]\d{8}$")
_ORDINAL_SKU_RE = re.compile(r"^(?:(?:san\s+pham|sp|mau)\s+)?(?:so\s+|#)?(\d{1,2})$", re.IGNORECASE)
_DETAIL_NOTES_QUERY_RE = re.compile(
    r"\b(?:thanh phan|nguyen lieu|ham luong|phan tram|cach dung|huong dan|hdsd|"
    r"bao quan|canh bao|di ung|vi gi|may vi|co duong|ngot|isomalt|taurine|canxi|"
    r"lysine|chi tiet|mo ta|dac diem|bao nhieu gram|bao nhieu g|bao nhieu ml)\b|%",
    re.IGNORECASE,
)
_BUY_LINK_QUERY_RE = re.compile(
    r"\b(?:link|duong\s+link|website|web|mua\s+ngay|dat\s+mua|mua\s+o\s+dau|trang\s+chu)\b",
    re.IGNORECASE,
)
_QUESTION_ADDR_RE = re.compile(
    r"(?:\?|\b(?:bao nhieu|gia sao|may ngay|bao lau|duoc khong|co lau|co can|tan nha|co giao|co ship|co freeship|co giam|co khuyen mai|ship bao nhieu|thanh toan|la gi|nhu the nao)\b)",
    re.IGNORECASE,
)


def _sanitize_user_field(raw: str, max_len: int = 160) -> str:
    """Loại bỏ ký tự xuống dòng/khung ngoặc chống prompt spoofing khi lưu tên hoặc địa chỉ khách."""
    cleaned = re.sub(r"[\r\n|\[\]<>]+", " ", str(raw or ""))
    return re.sub(r"\s+", " ", cleaned).strip()[:max_len]

_AUDIENCE_SYNONYMS: dict[str, tuple[str, ...]] = {
    "tre em": ("tre em", "tre nho", "tre", "be", "em be", "chau", "con nho", "con nit", "nhi", "kid", "baby"),
    "nguoi lon tuoi": ("nguoi lon tuoi", "nguoi gia", "ong ba", "bo me", "ba me", "cao tuoi", "lon tuoi"),
    "nguoi an kieng": ("nguoi an kieng", "an kieng", "tieu duong", "khong duong", "it duong", "giam can", "eat clean"),
    "qua tang": ("qua tang", "bieu", "tang qua", "hop qua", "qua tet", "bieu tang"),
    "gia dinh": ("gia dinh", "ca nha", "moi nguoi"),
}
_CHILD_AGE_RE = re.compile(r"\b(\d{1,2})\s*tuoi\b", re.IGNORECASE)

_SEARCH_FILLER_TOKENS = {
    "anh", "chi", "em", "shop", "ben", "minh", "cho", "xem", "vai", "mot", "cac",
    "mau", "san", "pham", "sp", "loai", "dong", "hang", "nao", "tot", "hay", "gi",
    "co", "khong", "ko", "kh", "nhe", "nha", "a", "e", "di", "ve", "la", "tu", "van",
    "goi", "y", "noi", "bat", "khac", "nua", "them", "mua", "dat", "gia", "bao", "nhieu", "so",
    "tat", "ca",
}

AGENT_TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "search_products",
            "description": "Tìm sản phẩm DT Food theo từ khóa, đối tượng hoặc tầm giá. Luôn gọi trước khi giới thiệu SP/báo giá.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Từ khóa SP (vd yen chung, rong nho, thach, baby joy, khong duong, SKU)."},
                    "audience": {"type": "string", "description": "tre em | nguoi lon tuoi | nguoi an kieng | qua tang | gia dinh."},
                    "max_price": {"type": "integer", "description": "Giá tối đa VND."},
                    "min_price": {"type": "integer", "description": "Giá tối thiểu VND."},
                    "exclude_skus": {"type": "array", "items": {"type": "string"}, "description": "SKU cần loại trừ khi khách hỏi mẫu khác."},
                    "limit": {"type": "integer", "description": "Số mẫu (1-6, mặc định 5)."},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_product_images",
            "description": "Gửi ảnh thật sản phẩm (tối đa 3 ảnh) khi khách xin xem ảnh/hình/bao bì. Nhận mã SKU, tên SP hoặc số thứ tự 1..N; bỏ trống items để gửi ảnh các mẫu vừa gợi ý.",
            "parameters": {
                "type": "object",
                "properties": {
                    "items": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Danh sách mã SKU, tên SP hoặc số thứ tự 1..N (tối đa 3). Bỏ trống để lấy từ danh sách vừa gợi ý.",
                    }
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "quote_cart",
            "description": "Tính chính xác tổng tiền & quà tặng KM cho 1 hoặc nhiều SP. Nhận trực tiếp mã SKU, tên sản phẩm khách nói hoặc số thứ tự 1..N (không cần gọi search_products trước nếu khách đã nêu rõ tên SP).",
            "parameters": {
                "type": "object",
                "properties": {
                    "items": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "sku": {"type": "string", "description": "Mã SKU, tên đầy đủ sản phẩm giữ nguyên thương hiệu + đóng gói (vd 'KhaNest lốc yến chưng đường phèn 6 hũ', 'KhaNest hộp quà yến chưng đường phèn 6 hũ', 'KhaNest yến đường phèn hũ lẻ', 'Baby Joy vị dâu'), hoặc số thứ tự 1..N."},
                                "qty": {"type": "integer", "description": "Số lượng >=1."},
                            },
                            "required": ["sku", "qty"],
                        },
                    }
                },
                "required": ["items"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "lookup_knowledge",
            "description": "Tra chính sách giao hàng/ship, thanh toán (COD/QR), đổi trả, bảo quản, hạn dùng, chứng nhận, chi nhánh/địa chỉ, khuyến mãi chung.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "topic": {"type": "string", "description": "shipping | payment | promo | company | policy | usage"},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "prepare_order_summary",
            "description": "Cập nhật đơn nháp (SP, tên, SĐT 10 số, địa chỉ) và tạo bảng tóm tắt để khách kiểm tra trước khi chốt (chưa lưu DB). Nhận trực tiếp mã SKU hoặc tên SP trong items.",
            "parameters": {
                "type": "object",
                "properties": {
                    "items": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "sku": {"type": "string", "description": "Mã SKU, tên đầy đủ sản phẩm giữ nguyên thương hiệu + đóng gói (vd 'KhaNest lốc 6 hũ', 'KhaNest hộp quà 6 hũ', 'hũ lẻ'), hoặc số thứ tự 1..N."},
                                "qty": {"type": "integer"},
                            },
                            "required": ["sku", "qty"],
                        },
                    },
                    "items_mode": {
                        "type": "string",
                        "enum": ["replace", "add", "remove"],
                        "description": "Cách cập nhật giỏ trong đơn nháp: 'replace' (mặc định, thay toàn bộ), 'add' (thêm/cộng dồn món mới và giữ nguyên món cũ), 'remove' (bớt/xóa món).",
                    },
                    "customer_name": {"type": "string", "description": "Họ tên đầy đủ người nhận hàng (nếu đặt hộ thì ghi tên người nhận, không ghi đại từ anh/chị)."},
                    "phone": {"type": "string"},
                    "address": {"type": "string"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "confirm_order",
            "description": "Lưu đơn hàng chính thức. CHỈ gọi ở lượt sau khi khách đã xem bảng tóm tắt và nhắn xác nhận.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "cancel_order",
            "description": "Hủy đơn hàng nháp / giỏ hàng tạm hiện tại.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "escalate_to_human",
            "description": "Chuyển nhân viên thật (tạo phiếu hỗ trợ + Hotline) khi khách đòi gặp nhân viên, khiếu nại/vỡ hàng, hỏi sỉ/đại lý/tuyển dụng hoặc bệnh lý đặc thù.",
            "parameters": {
                "type": "object",
                "properties": {
                    "reason": {"type": "string"},
                    "customer_phone": {"type": "string"},
                },
                "required": ["reason"],
            },
        },
    },
]


def validate_vn_phone(raw: str) -> tuple[bool, str]:
    """Kiểm tra SĐT di động Việt Nam hợp lệ đúng 10 chữ số (đầu 03/05/07/08/09)."""
    cleaned = re.sub(r"[\s.\-()]", "", (raw or "").strip())
    return bool(VN_PHONE_RE.match(cleaned)), cleaned


_INVALID_PLACEHOLDERS = {
    "chua co", "chua ro", "chua cung cap", "chua nhap", "khong co", "khong ro",
    "anh", "chi", "anh chi", "quy khach", "khach hang", "khach", "ban", "em",
    "n a", "na", "none", "null", "unknown", "tbd", "ten nguoi nhan", "dia chi",
}


def _is_placeholder_value(raw: str) -> bool:
    norm = normalize_text(raw)
    return not norm or norm in _INVALID_PLACEHOLDERS


def _coerce_int(value: Any, default: int | None = None) -> int | None:
    if value is None or isinstance(value, bool):
        return default
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            return default
        try:
            return int(round(value))
        except (ValueError, OverflowError):
            return default
    s = str(value).strip()
    if not s:
        return default
    s_clean = re.sub(r"[.,_\s]", "", s)
    if re.fullmatch(r"-?\d+", s_clean):
        try:
            return int(s_clean)
        except ValueError:
            return default
    try:
        fv = float(s.replace(",", "."))
        if not math.isfinite(fv):
            return default
        return int(round(fv))
    except (ValueError, OverflowError):
        return default


def _is_question_like_address(raw: str) -> bool:
    s = (raw or "").strip()
    if len(s) < 6 or _is_placeholder_value(s):
        return True
    norm = normalize_text(s)
    if _QUESTION_ADDR_RE.search(s) or _QUESTION_ADDR_RE.search(norm):
        return True
    return False


def _canonical_audiences(raw_text: str) -> set[str]:
    norm = normalize_text(raw_text)
    if not norm:
        return set()
    found: set[str] = set()
    for m_age in _CHILD_AGE_RE.finditer(norm):
        age = int(m_age.group(1))
        if 1 <= age <= 14:
            found.add("tre em")
        elif age >= 55:
            found.add("nguoi lon tuoi")
    for canon, aliases in _AUDIENCE_SYNONYMS.items():
        for alias in aliases:
            if re.search(rf"(?<![a-z0-9]){re.escape(alias)}(?![a-z0-9])", norm):
                found.add(canon)
                break
    return found


def _product_audiences(p: dict[str, Any]) -> set[str]:
    joined = " ".join(str(x).replace("_", " ") for x in (p.get("target_users") or []))
    out = _canonical_audiences(joined)
    for raw in p.get("target_users") or []:
        n = normalize_text(str(raw).replace("_", " "))
        if n:
            out.add(n)
    return out


def _sanitize_copy(text: str) -> str:
    return re.sub(r"\bquy\s+c[aá]ch\b", "đóng gói", text or "", flags=re.IGNORECASE)


_BRAND_CUES: tuple[str, ...] = ("khanest", "dtnest", "okinawa", "baby joy")
_PACK_FORM_CUES: tuple[str, ...] = (
    "loc",
    "hop qua",
    "khay",
    "hu le",
    "hop 5 goi",
    "hop 12 goi",
    "goi zip",
)
_MULTI_JAR_PACK_CUES: tuple[str, ...] = ("loc", "hop qua", "khay", "6 hu", "4 hu")


def _normalize_search_units(norm_text: str) -> str:
    """Chuẩn hóa đơn vị đo (100gr->100g, 70 ml->70ml) để khớp đồng nhất giữa câu khách và tên SKU."""
    s = re.sub(r"\b(\d+)\s*gr\b", r"\1g", norm_text or "")
    s = re.sub(r"\b(\d+)\s*(g|ml)\b", r"\1\2", s)
    return s


def _has_cue(norm_text: str, cue: str) -> bool:
    return bool(re.search(rf"(?<![a-z0-9]){re.escape(cue)}(?![a-z0-9])", norm_text or ""))


def _detect_brands(norm_text: str) -> set[str]:
    return {b for b in _BRAND_CUES if _has_cue(norm_text, b)}


def _is_single_jar_product(p_name_norm: str, p_syn_norm: str) -> bool:
    if any(_has_cue(p_name_norm, c) for c in _MULTI_JAR_PACK_CUES):
        return False
    return _has_cue(p_name_norm, "70ml") or _has_cue(p_name_norm, "hu le") or _has_cue(p_syn_norm, "70ml")


def _strip_punct_spaces(norm_text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", norm_text or "").strip()


def _is_cue_negated_in_clause(punct_norm: str, pos: int) -> bool:
    prefix = punct_norm[max(0, pos - 36) : pos]
    clause = re.split(r"[,.;:!?\n]", prefix)[-1]
    return bool(re.search(r"\b(?:khong|ko|kh|dung|bo|thay\s+vi|tu)\b", clause))


def _detect_active_pack_forms(punct_norm: str, *, allow_generic_hop: bool = False) -> list[str]:
    """Trích các dạng đóng gói khẳng định (bỏ qua dạng bị phủ định như 'không lấy hộp quà' hay 'từ lốc')."""
    active: list[str] = []
    for cue in _PACK_FORM_CUES:
        pat = rf"(?<![a-z0-9]){re.escape(cue)}(?![a-z0-9])"
        for m in re.finditer(pat, punct_norm):
            if not _is_cue_negated_in_clause(punct_norm, m.start()):
                active.append(cue)
                break
    if (
        allow_generic_hop
        and "hop qua" not in active
        and "hop 5 goi" not in active
        and "hop 12 goi" not in active
        and not any(_has_cue(punct_norm, k) for k in ("rong nho", "thach", "baby joy", "che yen", "che"))
        and any(_has_cue(punct_norm, k) for k in ("yen", "khanest", "dtnest", "6 hu"))
    ):
        for m in re.finditer(r"(?<![a-z0-9])hop(?![a-z0-9])(?!\s*(?:qua|5\s*goi|12\s*goi|2|4|che|15\s*cay)\b)", punct_norm):
            if not _is_cue_negated_in_clause(punct_norm, m.start()):
                active.append("hop qua")
                break
    return active


def _extract_search_tokens(norm_q_no_age: str) -> list[str]:
    raw_toks = norm_q_no_age.split()
    out: list[str] = []
    for i, t in enumerate(raw_toks):
        if len(t) < 2:
            continue
        # Giữ "vai" khi đứng sau "vi" (vd "Baby Joy vị vải"), không lọc nhầm thành filler "vài"
        if t == "vai" and i > 0 and raw_toks[i - 1] == "vi":
            out.append(t)
            continue
        if t not in _SEARCH_FILLER_TOKENS:
            out.append(t)
    return out


class AgentToolExecutor:
    """Thực thi 6 Commerce Tools tất định, gom sự thật đã xác minh cho Verifier và giữ rào chắn chốt đơn 2 bước."""

    def __init__(
        self,
        db: Database,
        user_id: str,
        channel: str,
        session: dict[str, Any],
        *,
        turn_id: int,
        identity: dict[str, Any],
        company_profile: dict[str, Any],
        promotions: dict[str, Any],
        policies_cfg: dict[str, Any],
        products: list[dict[str, Any]],
        qa_list: list[dict[str, Any]],
        known_customer_phone: str = "",
        raw_user_message: str = "",
        dry_run: bool = False,
    ) -> None:
        self.db = db
        self.user_id = user_id
        self.channel = channel
        self.session = session
        self.turn_id = int(turn_id)
        self.identity = identity
        self.company_profile = company_profile
        self.promotions = promotions
        self.policies_cfg = policies_cfg
        self.products = products
        self.qa_list = qa_list
        self.known_customer_phone = known_customer_phone
        self.raw_user_message = raw_user_message
        self.dry_run = dry_run

        self.by_sku: dict[str, dict[str, Any]] = {
            str(p.get("sku") or "").strip().upper(): p for p in products if p.get("sku")
        }
        self.verified_facts: list[str] = []
        self.cards: list[dict[str, Any]] = []
        self._turn_search_skus: list[str] = []
        self._turn_search_skus_upper: list[str] = []
        self._turn_search_cards: list[dict[str, Any]] = []
        self._turn_search_lines: list[str] = []
        self._turn_search_line_skus: set[str] = set()
        self._turn_search_sections: list[tuple[str, list[str]]] = []
        self._non_search_fallback: str = ""
        self._primary_fallback: str = ""
        self._image_fallback: str = ""
        self._explicit_image_called: bool = False
        self._explicit_image_cards: list[dict[str, Any]] = []
        self._order_tool_called: bool = False
        self.order_saved: dict[str, Any] | None = None
        self.support_saved: dict[str, Any] | None = None
        self.last_intent: str = "general"
        self.fallback_render: str = ""

    def _resolve_sku(self, raw_sku: Any, *, user_hint: str = "") -> dict[str, Any] | None:
        s = str(raw_sku or "").strip()
        if not s:
            return None
        upper = s.upper()
        if upper in self.by_sku:
            return self.by_sku[upper]
        # Cho phép giải mã số thứ tự "1", "mẫu 2" dựa trên last_products gần nhất
        m_ord = _ORDINAL_SKU_RE.match(normalize_text(s))
        if m_ord:
            idx = int(m_ord.group(1)) - 1
            last = self.session.get("last_products") or []
            if 0 <= idx < len(last):
                return self.by_sku.get(str(last[idx]).upper())
        # Khớp theo tên sản phẩm tự nhiên (ưu tiên khớp tên tuyệt đối, đúng thương hiệu & đóng gói)
        norm_s = _normalize_search_units(normalize_text(re.sub(r"[_\-]+", " ", s)))
        clean_s = _strip_punct_spaces(norm_s)
        if len(clean_s) >= 6:
            for p in self.products:
                p_clean = _strip_punct_spaces(_normalize_search_units(normalize_text(p.get("name") or "")))
                if p_clean and p_clean == clean_s:
                    return p
        if user_hint and len(norm_s) >= 4:
            hint_punct = _normalize_search_units(_strip_accents_keep_punct(user_hint))
            norm_hint = _normalize_search_units(normalize_text(user_hint))
            hint_brands = _detect_brands(norm_hint)
            if not _detect_brands(norm_s) and len(hint_brands) == 1:
                norm_s = f"{norm_s} {next(iter(hint_brands))}"
            has_non6_jar_hint = bool(
                re.search(r"(?<![a-z0-9])(?:[1-5]|[7-9]|\d{2,})\s*hu(?![a-z0-9])", norm_hint)
            )
            has_swap_to_single_hint = has_non6_jar_hint and bool(
                re.search(r"\b(?:doi|chuyen|sang)\b", norm_hint)
            )
            # Chỉ kế thừa đóng gói từ user_hint khi cùng 1 thương hiệu và không có dấu hiệu đổi sang hũ lẻ (1 hũ, 2 hũ...)
            if len(hint_brands) <= 1 and not has_non6_jar_hint and not has_swap_to_single_hint:
                cur_forms = _detect_active_pack_forms(norm_s, allow_generic_hop=True)
                hint_forms = _detect_active_pack_forms(hint_punct, allow_generic_hop=True)
                if not cur_forms and len(hint_forms) == 1:
                    hf = hint_forms[0]
                    if hf in ("loc", "hop qua", "khay"):
                        norm_s = re.sub(r"(?<![a-z0-9])70ml(?![a-z0-9])", " ", norm_s)
                    norm_s = f"{norm_s} {hf}"
                if (
                    _has_cue(norm_hint, "6 hu")
                    and not any(_is_cue_negated_in_clause(hint_punct, m.start()) for m in re.finditer(r"(?<![a-z0-9])6\s*hu(?![a-z0-9])", hint_punct))
                    and not _has_cue(norm_s, "6 hu")
                    and not _has_cue(norm_s, "hu le")
                    and not _has_cue(norm_hint, "hu le")
                ):
                    norm_s = re.sub(r"(?<![a-z0-9])70ml(?![a-z0-9])", " ", norm_s)
                    norm_s = f"{norm_s} 6 hu"
                norm_s = re.sub(r"\s+", " ", norm_s).strip()
        elif len(norm_s) >= 4:
            # Ngay cả khi không có user_hint, vẫn chuẩn hóa "hộp ... 6 hũ" thành "hop qua"
            raw_forms = _detect_active_pack_forms(norm_s, allow_generic_hop=True)
            if "hop qua" in raw_forms and not _has_cue(norm_s, "hop qua"):
                norm_s = f"{norm_s} hop qua"
        if len(norm_s) >= 4:
            s_toks = [t for t in norm_s.split() if len(t) >= 2 and t not in _SEARCH_FILLER_TOKENS]
            q_brands = _detect_brands(norm_s)
            has_6_hu_only = (
                _has_cue(norm_s, "6 hu")
                and not any(_has_cue(norm_s, c) for c in ("loc", "hop qua", "khay", "hu le"))
            )
            pack_cues = (
                "loc", "hop qua", "khay", "tho", "hu le", "6 hu", "4 hu",
                "hop 5 goi", "hop 12 goi", "goi zip", "thanh", "mem", "4 vi",
                "70ml", "500g", "1000g", "100g", "240g", "15 cay",
                "khong duong", "taurine", "canxi", "dau", "xoai", "vai", "dua luoi", "viet quat",
            )
            strict_cues = {
                "loc", "hop qua", "khay", "tho", "hu le",
                "hop 5 goi", "hop 12 goi", "goi zip", "thanh", "mem", "4 vi",
                "khong duong", "taurine", "canxi", "dau", "xoai", "vai", "dua luoi", "viet quat",
            }
            best_p: dict[str, Any] | None = None
            best_sc = 0.0
            for p in self.products:
                p_name = _normalize_search_units(normalize_text(p.get("name") or ""))
                p_brand = normalize_text(str(p.get("brand") or ""))
                p_syn = _normalize_search_units(normalize_text(" ".join(str(x) for x in (p.get("synonyms") or []))))
                p_hay = _normalize_search_units(normalize_text(" ".join([p_name, p_brand, p_syn])))
                is_single_jar = _is_single_jar_product(p_name, p_syn)
                sc = 0.45 * fuzz.token_sort_ratio(norm_s, p_name) + 0.55 * fuzz.token_set_ratio(norm_s, p_hay)
                if s_toks:
                    ov = sum(1 for t in s_toks if t in p_hay) / len(s_toks)
                    sc += ov * 25.0
                if len(q_brands) == 1:
                    p_brands = _detect_brands(f"{p_brand} {p_name}")
                    if q_brands & p_brands:
                        sc += 22.0
                    else:
                        sc -= 35.0
                for cue in pack_cues:
                    in_q = _has_cue(norm_s, cue)
                    if cue == "70ml":
                        in_p = _has_cue(p_name, "70ml") or (is_single_jar and _has_cue(p_syn, "70ml"))
                    elif cue == "hu le":
                        in_p = is_single_jar
                    else:
                        in_p = _has_cue(p_name, cue)
                    if in_q and in_p:
                        sc += 20.0 if cue in ("6 hu", "4 hu") else 18.0
                    elif in_q and not in_p and cue in ("6 hu", "4 hu"):
                        sc -= 18.0
                    elif in_q != in_p and cue in strict_cues:
                        if has_6_hu_only and cue in ("loc", "hop qua", "khay"):
                            continue
                        sc -= 14.0
                if is_online_product(p) and int(p.get("retail_price") or 0) > 0:
                    sc += 5.0
                if sc > best_sc:
                    best_sc = sc
                    best_p = p
            if best_p and best_sc >= 72.0:
                return best_p
        return None

    def _build_card(self, p: dict[str, Any], *, include_image: bool = False) -> dict[str, Any]:
        price = int(p.get("retail_price") or 0)
        price_txt = format_vnd(price) if price > 0 else "Liên hệ báo giá"
        return {
            "sku": p["sku"],
            "name": p["name"],
            "brand": p.get("brand") or "",
            "retail_price": price,
            "price_display": price_txt,
            "price_formatted": price_txt,
            "buy_url": p.get("buy_url") or "",
            "target_users": list(p.get("target_users") or []),
            "image_url": product_image_url(p["sku"]) if include_image else "",
        }

    def _set_primary_fallback(self, text: str) -> None:
        self._primary_fallback = (text or "").strip()
        if self._primary_fallback and self._image_fallback:
            self.fallback_render = f"{self._primary_fallback}\n\n{self._image_fallback}"
        else:
            self.fallback_render = self._primary_fallback or self._image_fallback

    def _set_image_fallback(self, text: str) -> None:
        self._image_fallback = (text or "").strip()
        base = self._primary_fallback or self._non_search_fallback
        if base and self._image_fallback:
            self.fallback_render = f"{base}\n\n{self._image_fallback}"
        else:
            self.fallback_render = self._image_fallback or base

    def _cards_mentioned_in_reply(self, final_reply: str) -> list[dict[str, Any]]:
        """Tìm đúng các card trong self.cards thực sự được AI trình bày trong câu trả lời cuối (giữ thứ tự xuất hiện)."""
        lines = [ln.strip() for ln in str(final_reply or "").splitlines() if ln.strip()]
        if not lines or not self.cards:
            return []
        entries: list[dict[str, Any]] = []
        by_brand_price: dict[tuple[str, str], list[set[str]]] = {}
        for orig_idx, c in enumerate(self.cards):
            c_name = _strip_punct_spaces(_normalize_search_units(normalize_text(c.get("name") or "")))
            c_toks = [t for t in c_name.split() if len(t) >= 2]
            c_tok_set = set(c_toks)
            c_brand = normalize_text(str(c.get("brand") or ""))
            price_val = int(c.get("retail_price") or 0)
            price_dot = f"{price_val:,}".replace(",", ".") if price_val > 0 else ""
            if price_dot:
                by_brand_price.setdefault((c_brand, price_dot), []).append(c_tok_set)
            entries.append(
                {
                    "orig_idx": orig_idx,
                    "card": c,
                    "c_name": c_name,
                    "c_toks": c_toks,
                    "c_tok_set": c_tok_set,
                    "c_brand": c_brand,
                    "price_dot": price_dot,
                }
            )
        for ent in entries:
            siblings = by_brand_price.get((ent["c_brand"], ent["price_dot"])) or []
            if len(siblings) >= 2:
                ent["diff_toks"] = ent["c_tok_set"] - set.intersection(*siblings)
            else:
                ent["diff_toks"] = set()

        claimed: set[int] = set()
        matched: list[tuple[int, int, int, dict[str, Any]]] = []
        for li, ln in enumerate(lines):
            ln_norm = _strip_punct_spaces(_normalize_search_units(normalize_text(ln)))
            ln_tok_set = set(ln_norm.split())
            exact_hits_on_line = False
            for ent in entries:
                oi = ent["orig_idx"]
                if oi in claimed:
                    continue
                c_name = ent["c_name"]
                if c_name and c_name in ln_norm:
                    claimed.add(oi)
                    matched.append((li, ln_norm.find(c_name), oi, ent["card"]))
                    exact_hits_on_line = True
            if exact_hits_on_line:
                continue
            best_fuzzy: tuple[float, int, int, int, dict[str, Any]] | None = None
            for ent in entries:
                oi = ent["orig_idx"]
                if oi in claimed:
                    continue
                price_dot = ent["price_dot"]
                c_toks = ent["c_toks"]
                if not (price_dot and price_dot in ln and c_toks):
                    continue
                c_brand = ent["c_brand"]
                if c_brand and c_brand not in ln_norm:
                    continue
                diff_toks = ent["diff_toks"]
                if diff_toks and not any(t in ln_tok_set for t in diff_toks):
                    continue
                overlap = sum(1 for t in c_toks if t in ln_tok_set) / len(c_toks)
                min_ov = 0.60 if diff_toks else 0.70
                if overlap >= min_ov:
                    cand = (overlap, len(c_toks), -oi, ln.find(price_dot), ent["card"])
                    if best_fuzzy is None or cand[:3] > best_fuzzy[:3]:
                        best_fuzzy = cand
            if best_fuzzy is not None:
                _, _, neg_oi, hit_pos, card = best_fuzzy
                oi = -neg_oi
                claimed.add(oi)
                matched.append((li, hit_pos, oi, card))
        matched.sort(key=lambda pair: (pair[0], pair[1], pair[2]))
        return [c for _, _, _, c in matched]

    def sync_last_products_from_reply(self, final_reply: str) -> None:
        """Đồng bộ session['last_products'] theo đúng thứ tự sản phẩm trình bày trong câu trả lời cuối của lượt tìm kiếm mới."""
        if not self._turn_search_skus or not (final_reply or "").strip():
            return
        if self._order_tool_called or self.order_saved or self.support_saved:
            return
        mentioned = self._cards_mentioned_in_reply(final_reply)
        if not mentioned:
            return
        synced = [str(c.get("sku") or "").strip() for c in mentioned if str(c.get("sku") or "").strip()]
        if synced:
            self.session["last_products"] = synced

    def resolved_output_cards(self, final_reply: str = "") -> list[dict[str, Any]]:
        """Áp dụng quy tắc gửi ảnh: explicit tool -> tối đa 3 ảnh; bước đơn hàng -> không đính ảnh; 1-3 SP trình bày -> tự đính ảnh thật; >=4 SP -> không tự gửi ảnh."""
        if self._explicit_image_called:
            return list(self._explicit_image_cards[:3])
        if self._order_tool_called:
            return [{**c, "image_url": ""} for c in self.cards]
        target_cards: list[dict[str, Any]] | None = None
        if final_reply and len(self.cards) >= 2:
            mentioned = self._cards_mentioned_in_reply(final_reply)
            if 1 <= len(mentioned) <= 3:
                target_cards = mentioned
            elif len(mentioned) >= 4:
                target_cards = None
            elif 1 <= len(self.cards) <= 3:
                target_cards = self.cards
        elif 1 <= len(self.cards) <= 3:
            target_cards = self.cards
        if target_cards is not None:
            out: list[dict[str, Any]] = []
            for raw_card in target_cards:
                card = dict(raw_card)
                card["image_url"] = product_image_url(str(card.get("sku") or ""))
                out.append(card)
            return out
        return [{**c, "image_url": ""} for c in self.cards]

    def execute(self, name: str, arguments: dict[str, Any] | None) -> dict[str, Any]:
        args = arguments if isinstance(arguments, dict) else {}
        handlers = {
            "search_products": self._tool_search_products,
            "get_product_images": self._tool_get_product_images,
            "quote_cart": self._tool_quote_cart,
            "lookup_knowledge": self._tool_lookup_knowledge,
            "prepare_order_summary": self._tool_prepare_order_summary,
            "confirm_order": self._tool_confirm_order,
            "cancel_order": self._tool_cancel_order,
            "escalate_to_human": self._tool_escalate_to_human,
        }
        fn = handlers.get(name)
        if fn is None:
            return {"ok": False, "error": f"unknown_tool:{name}"}
        return fn(args)

    def _tool_get_product_images(self, args: dict[str, Any]) -> dict[str, Any]:
        self._explicit_image_called = True
        if self.last_intent == "general":
            self.last_intent = "product_price_recommend"

        raw_items = args.get("items")
        targets_raw: list[str] = []
        if isinstance(raw_items, str) and raw_items.strip():
            targets_raw = [part.strip() for part in re.split(r"[,;\n]+", raw_items) if part.strip()]
        elif isinstance(raw_items, list):
            targets_raw = [str(x).strip() for x in raw_items if str(x or "").strip()]

        resolved_products: list[dict[str, Any]] = []
        not_found: list[str] = []
        seen_skus: set[str] = set()

        if targets_raw:
            for item in targets_raw[:5]:
                p = self._resolve_sku(item)
                if not p:
                    not_found.append(item)
                    continue
                sku_u = str(p["sku"]).upper()
                if sku_u not in seen_skus:
                    seen_skus.add(sku_u)
                    resolved_products.append(p)
                if len(resolved_products) >= 3:
                    break
        else:
            for sku in (self.session.get("last_products") or [])[:3]:
                p = self.by_sku.get(str(sku).upper())
                if p and str(p["sku"]).upper() not in seen_skus:
                    seen_skus.add(str(p["sku"]).upper())
                    resolved_products.append(p)

        if not resolved_products:
            msg_empty = (
                "Dạ anh/chị muốn xem ảnh sản phẩm nào bên em ạ? "
                "Anh/chị nhắn tên mẫu hoặc nhóm hàng (ví dụ: yến chưng, rong nho, thạch, chè yến) để em gửi ngay nhé!"
            )
            if not self._non_search_fallback and not self._primary_fallback:
                self._set_image_fallback(msg_empty)
            return {
                "ok": True,
                "sent_count": 0,
                "with_images": [],
                "missing_images": [],
                "not_found": not_found,
                "message": "Chưa xác định được sản phẩm để gửi ảnh.",
            }

        with_images: list[dict[str, Any]] = []
        missing_images: list[dict[str, Any]] = []
        existing_card_skus = {str(c.get("sku") or "").upper() for c in self._explicit_image_cards}

        for p in resolved_products:
            price = int(p.get("retail_price") or 0)
            price_display = format_vnd(price) if price > 0 else "liên hệ báo giá"
            name_clean = _sanitize_copy(str(p.get("name") or ""))
            img_url = product_image_url(p["sku"])
            self.verified_facts.append(f"{name_clean}: {price_display}")
            if img_url:
                with_images.append(
                    {
                        "sku": p["sku"],
                        "name": name_clean,
                        "price_display": price_display,
                        "image_url": img_url,
                    }
                )
                if str(p["sku"]).upper() not in existing_card_skus and len(self._explicit_image_cards) < 3:
                    existing_card_skus.add(str(p["sku"]).upper())
                    self._explicit_image_cards.append(self._build_card(p, include_image=True))
            else:
                missing_images.append(
                    {
                        "sku": p["sku"],
                        "name": name_clean,
                        "price_display": price_display,
                    }
                )

        if with_images and not missing_images:
            img_render = (
                "Dạ em gửi ảnh các mẫu anh/chị quan tâm ạ. "
                "Anh/chị thích mẫu nào thì nhắn số hoặc tên mẫu để em tư vấn chi tiết / lên đơn nhé!"
            )
        elif with_images and missing_images:
            miss_names = ", ".join(m["name"] for m in missing_images)
            img_render = (
                f"Dạ em gửi trước ảnh các mẫu đã có sẵn hình ạ. "
                f"Riêng {miss_names} hiện bên em chưa cập nhật ảnh, anh/chị cần xem thêm thành phần hoặc đặt mua mẫu nào cứ nhắn em nhé!"
            )
        else:
            miss_names = ", ".join(m["name"] for m in missing_images)
            img_render = (
                f"Dạ hiện bên em chưa có ảnh sản phẩm cho {miss_names} ạ. "
                "Anh/chị có muốn em gửi thêm thông tin thành phần, giá bán hoặc hỗ trợ lên đơn mẫu này không ạ?"
            )

        self._set_image_fallback(img_render)

        return {
            "ok": True,
            "sent_count": len(with_images),
            "with_images": with_images,
            "missing_images": missing_images,
            "not_found": not_found,
        }

    def _tool_search_products(self, args: dict[str, Any]) -> dict[str, Any]:
        self.last_intent = "product_price_recommend"
        query = str(args.get("query") or "").strip()
        audience_raw = str(args.get("audience") or "").strip()
        max_price = _coerce_int(args.get("max_price"), None)
        min_price = _coerce_int(args.get("min_price"), None)
        limit = _coerce_int(args.get("limit"), 5) or 5
        limit = max(1, min(6, limit))

        excluded: set[str] = set()
        raw_excl = args.get("exclude_skus")
        if isinstance(raw_excl, list):
            for item in raw_excl:
                p_ex = self._resolve_sku(item)
                if p_ex:
                    excluded.add(p_ex["sku"].upper())
                elif str(item or "").strip():
                    excluded.add(str(item).strip().upper())

        aud_targets = _canonical_audiences(f"{audience_raw} {query}")
        norm_q_raw = _normalize_search_units(normalize_text(query))
        preserve_last_products = False

        # Nếu khách hỏi đích danh số thứ tự ("1", "mẫu 1", "sản phẩm số 1") trên danh sách vừa gợi ý
        m_ord_q = _ORDINAL_SKU_RE.match(norm_q_raw)
        ord_matched_pos: int | None = None
        if m_ord_q and not audience_raw and max_price is None and min_price is None:
            ord_idx = int(m_ord_q.group(1)) - 1
            last_list = self.session.get("last_products") or []
            if 0 <= ord_idx < len(last_list):
                p_ord = self.by_sku.get(str(last_list[ord_idx]).upper())
                if p_ord and str(p_ord["sku"]).upper() not in excluded:
                    preserve_last_products = True
                    ord_matched_pos = ord_idx + 1
                    hits = [p_ord]
                    scored: list[tuple[float, dict[str, Any]]] = [(200.0, p_ord)]
                else:
                    hits = []
                    scored = []
            else:
                hits = []
                scored = []
        else:
            hits = []
            scored = []

        if not preserve_last_products:
            # Chặn khớp nhầm các dạng hàng không bán (tổ yến thô nguyên tổ) nhưng KHÔNG chặn "yến thố" / "yến tươi thố 800g"
            _q_lower = unicodedata.normalize("NFC", query or "").lower()
            _is_raw_nest_query = any(
                k in norm_q_raw
                for k in ("nguyen to", "chua nhat long", "yen rut long", "yen tinh che")
            )
            if not _is_raw_nest_query:
                if re.search(r"(?<![a-zà-ỹ])(?:tổ\s+)?yến\s+thô(?![a-zà-ỹ])", _q_lower):
                    _is_raw_nest_query = True
                elif (
                    "thố" not in _q_lower
                    and "800" not in norm_q_raw
                    and "tuoi" not in norm_q_raw
                    and re.search(r"\b(?:to\s+)?yen\s+tho\b", norm_q_raw)
                ):
                    _is_raw_nest_query = True
            if _is_raw_nest_query:
                msg_ooc = "Dạ hiện DT Food không bán tổ yến thô nguyên tổ hay yến chưa nhặt lông ạ; bên em chuyên yến chưng sẵn hũ 70ml, chè yến và yến tươi thố 800g. Anh/chị muốn em gợi ý mẫu phù hợp không ạ?"
                self.verified_facts.append(msg_ooc)
                self.fallback_render = msg_ooc
                return {
                    "ok": True,
                    "count": 0,
                    "products": [],
                    "message": msg_ooc,
                }
            # Bỏ chữ "tuổi" (có dấu) và cụm "<số> tuổi" để không trùng không dấu với "yến tươi"
            query_no_age = re.sub(r"\b\d{1,2}\s*tuổi\b|\btuổi\b", " ", query, flags=re.IGNORECASE)
            norm_q_no_age = _normalize_search_units(_CHILD_AGE_RE.sub(" ", normalize_text(query_no_age)))
            q_tokens = _extract_search_tokens(norm_q_no_age)
            norm_q = " ".join(q_tokens)
            exact_sku_q = norm_q_raw.replace(" ", "")
            wants_no_sugar = bool(
                re.search(r"\b(?:khong|ko|kh|khg)\s*(?:duong|ngot)\b", norm_q_raw)
            ) and ("duong phen" not in norm_q_raw)
            explicit_diet_q = any(
                k in norm_q_raw for k in ("an kieng", "tieu duong", "giam can", "eat clean", "kieng duong")
            )
            if wants_no_sugar and not audience_raw and not explicit_diet_q:
                aud_targets.discard("nguoi an kieng")

            # Dòng sản phẩm nêu đích danh (vd "thạch cho bé") không để audience chung lấn át
            _family_matchers: dict[str, Any] = {
                "thach": lambda pn, pc, pb: "thach" in (pn + " " + pc),
                "che yen": lambda pn, pc, pb: "che yen" in (pn + " " + pc),
                "sua yen": lambda pn, pc, pb: "sua yen" in pn,
                "baby joy": lambda pn, pc, pb: "baby joy" in (pn + " " + pb),
            }
            explicit_families = [fk for fk in _family_matchers if _has_cue(norm_q_raw, fk)]
            if explicit_families:
                has_any_family_in_catalog = any(
                    any(
                        _family_matchers[fk](
                            _normalize_search_units(normalize_text(p.get("name") or "")),
                            normalize_text(str(p.get("category") or "")),
                            normalize_text(str(p.get("brand") or "")),
                        )
                        for fk in explicit_families
                    )
                    for p in self.products
                )
                if not has_any_family_in_catalog:
                    explicit_families = []

            # Nếu khách nêu rõ dòng SP (vd "thạch") kèm audience ("trẻ em") nhưng dòng đó chỉ gắn nhãn "gia đình" -> nới lọc sang gia đình thay vì trả 0 kết quả
            effective_aud_targets = set(aud_targets)
            if explicit_families and audience_raw and aud_targets:
                has_strict_family_aud = any(
                    any(
                        _family_matchers[fk](
                            _normalize_search_units(normalize_text(p.get("name") or "")),
                            normalize_text(str(p.get("category") or "")),
                            normalize_text(str(p.get("brand") or "")),
                        )
                        for fk in explicit_families
                    )
                    and bool(aud_targets & _product_audiences(p))
                    for p in self.products
                )
                if not has_strict_family_aud:
                    effective_aud_targets.add("gia dinh")

            _symptom_targets: list[tuple[str, ...]] = []
            if any(_has_cue(norm_q_raw, k) for k in ("bieng an", "an ngon", "taurine", "lysine")):
                _symptom_targets.append(("taurine", "taurin", "lysine", "sua yen"))
            if any(_has_cue(norm_q_raw, k) for k in ("coi xuong", "chieu cao", "canxi", "calci")):
                _symptom_targets.append(("canxi", "calci", "sua yen"))

            q_brands = _detect_brands(norm_q_raw)
            search_pack_cues = (
                "loc", "hop qua", "khay", "tho", "hu le", "6 hu", "4 hu",
                "hop 5 goi", "hop 12 goi", "goi zip",
                "70ml", "100g", "240g", "500g", "1000g", "15 cay",
            )
            search_strict_pack_cues = {
                "loc", "hop qua", "khay", "tho", "hu le",
                "hop 5 goi", "hop 12 goi", "goi zip",
            }
            requested_strict_packs = [c for c in search_strict_pack_cues if _has_cue(norm_q_raw, c)]
            has_specific_pack_cue = any(_has_cue(norm_q_raw, c) for c in search_pack_cues)
            is_rong_nho_q = ("rong nho" in norm_q_raw) and ("che" not in norm_q_raw) and ("yen" not in norm_q_raw)
            wants_detail_notes = bool(_DETAIL_NOTES_QUERY_RE.search(norm_q_raw))
            all_norm_cats = {
                normalize_text(str(p.get("category") or ""))
                for p in self.products
                if p.get("category")
            }
            combined_user_norm = normalize_text(f"{query} {self.raw_user_message}")
            is_browsing_query = bool(
                audience_raw
                or max_price is not None
                or min_price is not None
                or (norm_q in all_norm_cats)
                or re.search(
                    r"\b(?:cac loai|nhung loai|cac mau|nhung mau|uu dai|khuyen mai|goi y|noi bat|ban chay|phu hop|mau khac|them mau)\b",
                    combined_user_norm,
                )
            )

            for p in self.products:
                sku_up = str(p["sku"]).upper()
                if sku_up in excluded:
                    continue
                price = int(p.get("retail_price") or 0)
                if max_price is not None and (price <= 0 or price > max_price):
                    continue
                if min_price is not None and price < min_price:
                    continue

                norm_name = _normalize_search_units(normalize_text(p.get("name") or ""))
                norm_cat = normalize_text(str(p.get("category") or ""))
                norm_brand = normalize_text(str(p.get("brand") or ""))
                norm_syn = _normalize_search_units(
                    normalize_text(" ".join(str(x) for x in (p.get("synonyms") or [])))
                )
                p_auds = _product_audiences(p)
                if explicit_families and not any(_family_matchers[fk](norm_name, norm_cat, norm_brand) for fk in explicit_families):
                    continue
                if wants_no_sugar and "khong duong" not in norm_name:
                    continue
                if audience_raw and effective_aud_targets and not (effective_aud_targets & p_auds):
                    continue
                if len(q_brands) == 1:
                    p_brands = _detect_brands(f"{norm_brand} {norm_name}")
                    if not (q_brands & p_brands):
                        continue

                sku_compact = normalize_text(p["sku"]).replace(" ", "")
                is_exact_sku = bool(exact_sku_q and exact_sku_q == sku_compact)
                score = 0.0
                if aud_targets and (aud_targets & p_auds):
                    score += 45.0
                if len(q_brands) == 1:
                    score += 25.0
                if is_exact_sku:
                    score += 150.0
                elif norm_q:
                    hay = _normalize_search_units(
                        normalize_text(
                            " ".join(
                                [
                                    str(p.get("sku") or ""),
                                    str(p.get("name") or ""),
                                    str(p.get("brand") or ""),
                                    str(p.get("category") or ""),
                                    " ".join(str(x) for x in (p.get("synonyms") or [])),
                                    " ".join(str(x) for x in (p.get("target_users") or [])),
                                ]
                            )
                        )
                    )
                    if norm_cat and norm_q == norm_cat:
                        score += 55.0
                    if norm_q in hay:
                        score += 55.0
                    if q_tokens:
                        overlap = sum(
                            1
                            for t in q_tokens
                            if (_has_cue(hay, t) if len(t) <= 2 else (t in hay))
                        )
                        score += (overlap / len(q_tokens)) * 35.0
                    score += fuzz.token_set_ratio(norm_q, norm_name) * 0.35
                    norm_notes = _normalize_search_units(normalize_text(str(p.get("notes") or "")))
                    if wants_detail_notes and norm_notes and any(t in norm_notes for t in q_tokens):
                        score += 15.0
                    if _symptom_targets:
                        nutri_hay = f"{norm_name} {norm_notes}"
                        for target_kws in _symptom_targets:
                            if any(k in nutri_hay for k in target_kws):
                                score += 28.0
                    is_single_jar = _is_single_jar_product(norm_name, norm_syn)
                    for cue in search_pack_cues:
                        in_q = _has_cue(norm_q_raw, cue)
                        if cue == "70ml":
                            in_p = _has_cue(norm_name, "70ml") or (is_single_jar and _has_cue(norm_syn, "70ml"))
                        elif cue == "hu le":
                            in_p = is_single_jar
                        else:
                            in_p = _has_cue(norm_name, cue)
                        if in_q and in_p:
                            score += 22.0
                        elif in_q and not in_p:
                            score -= 16.0
                        elif has_specific_pack_cue and (not in_q) and in_p and cue in search_strict_pack_cues:
                            score -= 16.0
                    # Tách sạch Chè yến khỏi truy vấn "rong nho" và giữ Okinawa trên Thạch rong nho
                    if is_rong_nho_q:
                        if norm_cat == "che yen" or "che yen" in norm_name:
                            score -= 45.0
                        elif "thach" in (norm_name + " " + norm_cat) and "thach" not in norm_q_raw:
                            score -= 12.0
                    elif "thach" in (norm_name + " " + norm_cat) and "thach" not in norm_q_raw:
                        score -= 25.0
                    if not aud_targets and max_price is None and min_price is None and score < 32.0:
                        continue
                else:
                    score += 15.0

                if is_online_product(p) and price > 0:
                    score += 18.0
                elif not is_exact_sku and price <= 0:
                    score -= 20.0
                scored.append((score, p))

            scored.sort(key=lambda x: (-x[0], int(x[1].get("retail_price") or 999_999_999)))

            # Khi khách nêu rõ dạng đóng gói chặt (lốc, hộp quà, khay, hũ lẻ...) và có mẫu khớp -> ưu tiên lọc đúng dạng đó
            if requested_strict_packs and len(scored) > 1:
                def _matches_req_pack(prod: dict[str, Any]) -> bool:
                    pn = _normalize_search_units(normalize_text(prod.get("name") or ""))
                    ps = _normalize_search_units(normalize_text(" ".join(str(x) for x in (prod.get("synonyms") or []))))
                    for rc in requested_strict_packs:
                        if rc == "hu le":
                            if _is_single_jar_product(pn, ps):
                                return True
                        elif _has_cue(pn, rc):
                            return True
                    return False

                pack_matched = [pair for pair in scored if _matches_req_pack(pair[1])]
                if pack_matched:
                    scored = pack_matched

            # Khi truy vấn cụm sản phẩm đặc thù (>=2 từ, không phải tên danh mục chung), ưu tiên đúng dòng khớp cụm trong tên
            if norm_q and len(q_tokens) >= 2 and norm_q not in all_norm_cats and not aud_targets and max_price is None and min_price is None:
                clean_norm_q = _strip_punct_spaces(norm_q)
                exact_name_hits = [
                    pair
                    for pair in scored
                    if clean_norm_q
                    and clean_norm_q in _strip_punct_spaces(_normalize_search_units(normalize_text(pair[1].get("name") or "")))
                ]
                if exact_name_hits:
                    scored = exact_name_hits

            # Khi khách hỏi đích danh 1 SKU cụ thể (có dấu hiệu đóng gói/khối lượng) và top-1 bỏ xa top-2 -> trả gọn 1 SKU
            if (
                not is_browsing_query
                and has_specific_pack_cue
                and len(scored) >= 2
                and (scored[0][0] - scored[1][0]) >= 18.0
            ):
                scored = [scored[0]]

            # Khi khách hỏi sản phẩm nổi bật / không lọc cụ thể -> chọn đa dạng mỗi danh mục 1 mẫu tiêu biểu trước
            if not norm_q and not aud_targets and max_price is None and min_price is None and len(scored) > 1:
                by_cat: dict[str, list[dict[str, Any]]] = {}
                for _, p in scored:
                    cat_key = normalize_text(str(p.get("category") or "")) or "khac"
                    by_cat.setdefault(cat_key, []).append(p)
                diverse: list[dict[str, Any]] = []
                cat_lists = list(by_cat.values())
                round_idx = 0
                while len(diverse) < limit:
                    added_any = False
                    for lst in cat_lists:
                        if round_idx < len(lst):
                            diverse.append(lst[round_idx])
                            added_any = True
                            if len(diverse) >= limit:
                                break
                    if not added_any:
                        break
                    round_idx += 1
                hits = diverse
            elif (
                is_rong_nho_q
                and "thach" not in norm_q_raw
                and not q_brands
                and not has_specific_pack_cue
                and limit >= 5
                and len(scored) >= 4
            ):
                # Đảm bảo câu hỏi chung về "rong nho" gồm đủ Okinawa (#1-#3) + đại diện Thạch thanh & Thạch mềm (không lặp thừa 1 nhóm)
                picked: list[dict[str, Any]] = []
                picked_skus: set[str] = set()
                for _, p in scored:
                    if normalize_text(str(p.get("category") or "")) == "rong nho" and len(picked) < 3:
                        picked.append(p)
                        picked_skus.add(str(p["sku"]).upper())
                for _, p in scored:
                    pn = normalize_text(p.get("name") or "")
                    if "thach thanh" in pn and str(p["sku"]).upper() not in picked_skus and len(picked) < limit:
                        picked.append(p)
                        picked_skus.add(str(p["sku"]).upper())
                        break
                for _, p in scored:
                    pn = normalize_text(p.get("name") or "")
                    if "thach mem" in pn and str(p["sku"]).upper() not in picked_skus and len(picked) < limit:
                        picked.append(p)
                        picked_skus.add(str(p["sku"]).upper())
                        break
                for _, p in scored:
                    if len(picked) >= limit:
                        break
                    if str(p["sku"]).upper() not in picked_skus:
                        picked.append(p)
                        picked_skus.add(str(p["sku"]).upper())
                hits = picked[:limit]
            else:
                hits = [p for _, p in scored[:limit]]

        # Nếu lọc online + giá không ra nhưng không chỉ định audience, trả danh sách rỗng rõ ràng
        if not hits:
            return {
                "ok": True,
                "count": 0,
                "products": [],
                "message": "Không tìm thấy sản phẩm khớp trực tiếp trong danh mục hiện có.",
            }

        items_out: list[dict[str, Any]] = []
        fact_lines: list[str] = []
        render_lines: list[str] = []
        want_full_notes = (len(hits) == 1) or bool(
            _DETAIL_NOTES_QUERY_RE.search(normalize_text(f"{query} {self.raw_user_message}"))
        )
        want_buy_url = (len(hits) == 1) or bool(
            _BUY_LINK_QUERY_RE.search(normalize_text(f"{query} {self.raw_user_message}"))
        )
        seen_buy_urls: set[str] = set()
        if preserve_last_products:
            if not self._turn_search_cards:
                self.cards = []
            for idx, p in enumerate(hits, 1):
                pos_idx = ord_matched_pos if ord_matched_pos is not None else idx
                item, full_line, notes_out = self._format_search_hit(
                    p, pos_idx, want_full_notes, include_buy_url=want_buy_url
                )
                items_out.append(item)
                if not self._turn_search_cards:
                    self.cards.append(self._build_card(p))
                fact_lines.append(full_line)
                if notes_out:
                    fact_lines.append(f"{item['name']} — {notes_out}")
                burl = str(item.get("buy_url") or "").strip()
                if burl and burl not in seen_buy_urls:
                    seen_buy_urls.add(burl)
                    fact_lines.append(f"Link mua hàng: {burl}")
                render_lines.append(full_line)
            self.verified_facts.extend(fact_lines)
            prod_render = (
                "Dạ em gửi các mẫu phù hợp để anh/chị tham khảo ạ:\n"
                + "\n".join(render_lines)
                + "\n\nAnh/chị nhắn số (1, 2...) hoặc tên mẫu muốn xem kỹ/đặt hàng nhé!"
            )
            if self._non_search_fallback:
                self._set_primary_fallback(f"{prod_render}\n\n{self._non_search_fallback}")
            else:
                self._set_primary_fallback(prod_render)
        else:
            # Cộng dồn danh sách, cards & fallback_render theo đúng thứ tự xuôi 1..10 khi gọi nhiều search_products trong 1 lượt
            section_new_lines: list[str] = []
            for p in hits:
                sku_raw = str(p["sku"]).strip()
                sku_u = sku_raw.upper()
                pos_idx: int | None
                if sku_u in self._turn_search_skus_upper:
                    pos_idx = self._turn_search_skus_upper.index(sku_u) + 1
                elif len(self._turn_search_skus) < 10:
                    self._turn_search_skus.append(sku_raw)
                    self._turn_search_skus_upper.append(sku_u)
                    self._turn_search_cards.append(self._build_card(p))
                    pos_idx = len(self._turn_search_skus)
                else:
                    pos_idx = None
                item, full_line, notes_out = self._format_search_hit(
                    p, pos_idx, want_full_notes, include_buy_url=want_buy_url
                )
                items_out.append(item)
                fact_lines.append(full_line)
                if notes_out:
                    fact_lines.append(f"{item['name']} — {notes_out}")
                burl = str(item.get("buy_url") or "").strip()
                if burl and burl not in seen_buy_urls:
                    seen_buy_urls.add(burl)
                    fact_lines.append(f"Link mua hàng: {burl}")
                if sku_u not in self._turn_search_line_skus:
                    self._turn_search_line_skus.add(sku_u)
                    self._turn_search_lines.append(full_line)
                    section_new_lines.append(full_line)
            if section_new_lines:
                _aud_label_map = {
                    "tre em": "Nhóm cho trẻ em",
                    "nguoi an kieng": "Nhóm cho người ăn kiêng / tiểu đường",
                    "nguoi lon tuoi": "Nhóm cho người lớn tuổi",
                    "qua tang": "Nhóm quà tặng / biếu",
                    "gia dinh": "Nhóm cho gia đình",
                }
                sec_auds = _canonical_audiences(audience_raw) if audience_raw else set(aud_targets)
                sec_title = next((_aud_label_map[k] for k in _aud_label_map if k in sec_auds), "")
                if sec_title:
                    self._turn_search_sections.append((sec_title, section_new_lines))
            self.cards = list(self._turn_search_cards)
            self.session["last_products"] = list(self._turn_search_skus)
            self.verified_facts.extend(fact_lines)
            if len(self._turn_search_sections) >= 2:
                grouped_blocks = [
                    f"{title}:\n" + "\n".join(slines) for title, slines in self._turn_search_sections
                ]
                body_render = "\n\n".join(grouped_blocks)
            else:
                body_render = "\n".join(self._turn_search_lines)
            prod_render = (
                "Dạ em gửi các mẫu phù hợp để anh/chị tham khảo ạ:\n"
                + body_render
                + "\n\nAnh/chị nhắn số (1, 2...) hoặc tên mẫu muốn xem kỹ/đặt hàng nhé!"
            )
            if self._non_search_fallback:
                self._set_primary_fallback(f"{prod_render}\n\n{self._non_search_fallback}")
            else:
                self._set_primary_fallback(prod_render)
        return {"ok": True, "count": len(items_out), "products": items_out}

    def _format_search_hit(
        self,
        p: dict[str, Any],
        pos_idx: int | None,
        want_full_notes: bool,
        *,
        include_buy_url: bool = False,
    ) -> tuple[dict[str, Any], str, str]:
        """Chuẩn hóa 1 sản phẩm khớp thành (item_dict, full_line, notes_out) dùng chung cho 2 nhánh search."""
        price = int(p.get("retail_price") or 0)
        orderable = price > 0 and is_online_product(p)
        price_display = format_vnd(price) if price > 0 else "liên hệ báo giá"
        promo_rule = get_sku_promo(p["sku"], self.promotions)
        promo_label = format_sku_promo_label(promo_rule, p["name"]) if promo_rule else ""
        notes_full = _sanitize_copy(str(p.get("notes") or "").strip())
        notes_out = notes_full if want_full_notes else ""
        clean_name = _sanitize_copy(p["name"])
        buy_url = str(p.get("buy_url") or "").strip() if include_buy_url else ""
        item = {
            "index": pos_idx,
            "sku": p["sku"],
            "name": clean_name,
            "brand": p.get("brand") or "",
            "retail_price": price if price > 0 else None,
            "price_display": price_display,
            "orderable": orderable,
            "sales_channel": p.get("sales_channel") or "online",
            "target_users": list(p.get("target_users") or []),
            "promo": promo_label,
            "has_image": bool(product_image_url(p["sku"])),
            "notes": notes_out,
        }
        if buy_url:
            item["buy_url"] = buy_url
        prefix = f"{pos_idx}." if pos_idx is not None else "-"
        line = f"{prefix} {clean_name}: {price_display}"
        full_line = f"{line} (Ưu đãi: {promo_label})" if promo_label else line
        return item, full_line, notes_out

    def _parse_item_list(self, raw_items: Any) -> tuple[list[dict[str, Any]], list[str]]:
        if not isinstance(raw_items, list) or not raw_items:
            return [], ["Danh sách sản phẩm trống."]
        merged: dict[str, dict[str, Any]] = {}
        order_keys: list[str] = []
        errors: list[str] = []
        single_item_hint = self.raw_user_message if len(raw_items) == 1 else ""
        for entry in raw_items[:10]:
            if not isinstance(entry, dict):
                errors.append("Mục sản phẩm không hợp lệ.")
                continue
            p = self._resolve_sku(entry.get("sku"), user_hint=single_item_hint)
            if not p:
                errors.append(f"Không tìm thấy sản phẩm '{entry.get('sku')}' trong danh mục.")
                continue
            if not is_online_product(p):
                errors.append(f"Sản phẩm '{p['name']}' hiện chỉ bán trực tiếp tại cửa hàng/offline, chưa hỗ trợ đặt online.")
                continue
            price = int(p.get("retail_price") or 0)
            if price <= 0:
                errors.append(f"Sản phẩm '{p['name']}' hiện chưa có giá bán lẻ niêm yết (vui lòng liên hệ báo giá).")
                continue
            qty = _coerce_int(entry.get("qty"), None)
            if qty is None or qty < 1 or qty > 999:
                errors.append(f"Số lượng cho '{p['name']}' phải là số nguyên dương (1-999).")
                continue
            sku_key = p["sku"].upper()
            if sku_key in merged:
                if merged[sku_key]["qty"] + qty > 999:
                    errors.append(f"Tổng số lượng cho '{p['name']}' vượt quá giới hạn tối đa (999).")
                    continue
                merged[sku_key]["qty"] += qty
            else:
                merged[sku_key] = {"product": p, "qty": qty}
                order_keys.append(sku_key)
        if errors:
            return [], errors
        return [merged[k] for k in order_keys], errors

    def _tool_quote_cart(self, args: dict[str, Any]) -> dict[str, Any]:
        self.last_intent = "product_price_recommend"
        cart_items, errors = self._parse_item_list(args.get("items"))
        if errors or not cart_items:
            return {"ok": False, "error": "; ".join(errors) or "invalid_items"}

        calc = calculate_cart(cart_items, promotions=self.promotions)
        lines_out: list[dict[str, Any]] = []
        gifts_out: list[str] = list(calc.get("promo_gifts") or [])
        fact_lines: list[str] = []
        render_lines: list[str] = []
        quote_buy_urls: list[str] = []
        for item in calc["lines"]:
            unit = item.get("unit_label") or infer_product_unit(item["name"])
            prod_rec = self.by_sku.get(str(item["sku"]).upper()) or {}
            burl = str(prod_rec.get("buy_url") or "").strip()
            line_entry: dict[str, Any] = {
                "sku": item["sku"],
                "name": _sanitize_copy(item["name"]),
                "qty": item["qty"],
                "unit": unit,
                "unit_price": item["unit_price"],
                "unit_price_display": format_vnd(item["unit_price"]),
                "subtotal": item["line_total"],
                "subtotal_display": format_vnd(item["line_total"]),
            }
            if burl:
                line_entry["buy_url"] = burl
                if burl not in quote_buy_urls:
                    quote_buy_urls.append(burl)
            line_txt = (
                f"- {item['qty']} {unit} {_sanitize_copy(item['name'])} "
                f"({format_vnd(item['unit_price'])}/{unit}): {format_vnd(item['line_total'])}"
            )
            promo_gift = str(item.get("promo_gift") or "").strip()
            if promo_gift:
                line_entry["gift"] = promo_gift
                line_txt += f" | Ưu đãi: {promo_gift}"
            else:
                promo_rule = get_sku_promo(item["sku"], self.promotions)
                if promo_rule:
                    line_entry["available_promo"] = format_sku_promo_label(promo_rule, item["name"])
            if item.get("promo_hint"):
                line_entry["promo_hint"] = str(item["promo_hint"])
            lines_out.append(line_entry)
            fact_lines.append(line_txt)
            render_lines.append(line_txt)

        total_price = int(calc["subtotal"])
        total_display = format_vnd(total_price)
        fact_lines.append(f"Tổng tiền hàng: {total_display} (chưa gồm phí ship).")
        for g in gifts_out:
            fact_lines.append(g)
        for burl in quote_buy_urls:
            fact_lines.append(f"Link mua hàng: {burl}")

        order_state = self.session.setdefault("order_state", {})
        new_cart = [{"sku": it["sku"], "qty": it["qty"]} for it in calc["lines"]]
        order_state["draft_cart"] = new_cart
        existing_draft = order_state.get("draft_order")
        if isinstance(existing_draft, dict) and existing_draft.get("awaiting_confirmation"):
            if existing_draft.get("items") != new_cart:
                existing_draft["awaiting_confirmation"] = False
                existing_draft.pop("summary_turn_id", None)
        self.verified_facts.extend(fact_lines)
        self._set_primary_fallback(
            "Dạ em tính tổng tiền hàng cho anh/chị ạ:\n"
            + "\n".join(render_lines)
            + f"\nTổng tiền hàng: {total_display} (chưa gồm phí ship).\n"
            + "Anh/chị muốn em lên đơn hay điều chỉnh thêm gì không ạ?"
        )
        return {
            "ok": True,
            "items": lines_out,
            "gifts": gifts_out,
            "total_price": total_price,
            "total_display": total_display,
            "shipping_note": "chưa gồm phí ship",
        }

    def _tool_lookup_knowledge(self, args: dict[str, Any]) -> dict[str, Any]:
        self.last_intent = "company_qa"
        query = str(args.get("query") or "").strip()
        topic = normalize_text(str(args.get("topic") or ""))
        norm = normalize_text(query)
        hotline = str(self.identity.get("hotline") or "").strip()

        parts: list[str] = []
        sources: list[str] = []

        # Kiểm tra chính sách cửa hàng trước để tránh chèn trùng 2 đoạn vận chuyển khi policy van_chuyen đang bật
        policy_disabled = False
        pol = detect_policy_query(query, norm, self.policies_cfg, self.identity)
        has_enabled_shipping_policy = bool(
            pol and pol.get("key") == "van_chuyen" and pol.get("enabled")
        )

        # 1. Chính sách giao hàng / ship
        if (
            not has_enabled_shipping_policy
            and (topic == "shipping" or any(k in norm for k in ("ship", "giao hang", "van chuyen", "phi giao")))
        ):
            ship_txt = format_shipping_reply(self.promotions, hotline)
            if ship_txt:
                parts.append(ship_txt)
                sources.append("shipping_policy")

        # 2. Khuyến mãi chung
        if topic == "promo" or any(k in norm for k in ("khuyen mai", "uu dai", "giam gia", "tang kem", "mua may tang")):
            promo_txt = answer_promo_claim(
                norm, self.promotions, self.identity, raw_text=query, keep_all_categories=True
            )
            if promo_txt:
                parts.append(promo_txt)
                sources.append("promotions")
                self.last_intent = "promo_policy"

        # 3. Chính sách cửa hàng (thanh toán, đổi trả, bảo hành, giao hàng...)
        if pol:
            content = str(pol.get("draft") or pol.get("reply") or "").strip()
            if content:
                parts.append(content)
                sources.append(f"policy:{pol.get('key')}")
                self.last_intent = f"policy_{pol.get('key')}"
            if not pol.get("enabled"):
                policy_disabled = True

        # 4a. Địa chỉ công ty (tất định, an toàn cả khi khách hỏi gộp cùng chính sách đang tắt)
        if any(k in norm for k in ("dia chi", "o dau", "tru so", "nha may")):
            dia_chi = str(self.company_profile.get("dia_chi") or self.company_profile.get("headquarters") or "").strip()
            if dia_chi:
                parts.append(f"Địa chỉ công ty: {dia_chi}")
                sources.append("company_address")

        # 4b-5. Hồ sơ công ty, chứng nhận & Q&A RAG (ngắt khi thẻ chính sách đang tắt để không kéo nhầm QA đại lý như DT58)
        if not policy_disabled:
            if is_cert_question(norm):
                cert_txt = answer_cert_question(norm, self.company_profile)
                if cert_txt:
                    parts.append(cert_txt)
                    sources.append("company_cert")
            prof_txt = lookup_company_profile_answer(query, self.company_profile)
            if prof_txt:
                parts.append(prof_txt)
                sources.append("company_profile")

            seen_qids: set[str] = set()
            if norm:
                for qa in self.qa_list:
                    if qa.get("is_trap") or qa.get("category") == "cau_bay":
                        continue
                    exact_kws = [
                        normalize_text(k)
                        for k in str(qa.get("exact_keywords") or "").split("|")
                        if normalize_text(k)
                    ]
                    if any(kw and kw in norm for kw in exact_kws):
                        qid = str(qa.get("id") or "")
                        if qid not in seen_qids:
                            seen_qids.add(qid)
                            parts.append(str(qa.get("answer") or "").strip())
                            sources.append(f"qa_exact:{qid}")
                            if len(seen_qids) >= 2:
                                break

            rag_hits = search_qa_hybrid(query, self.qa_list, db_path=self.db.db_path, top_k=3)
            for qa, _sc in rag_hits:
                if qa.get("is_trap") or qa.get("category") == "cau_bay":
                    continue
                qid = str(qa.get("id") or "")
                if qid not in seen_qids:
                    seen_qids.add(qid)
                    ans = str(qa.get("answer") or "").strip()
                    if ans:
                        parts.append(ans)
                        sources.append(f"qa_rag:{qid}")

        # Khử trùng lặp nội dung
        dedup_parts: list[str] = []
        seen_norm: set[str] = set()
        for p in parts:
            cleaned = _sanitize_copy(p.strip())
            nk = normalize_text(cleaned)[:120]
            if cleaned and nk not in seen_norm:
                seen_norm.add(nk)
                dedup_parts.append(cleaned)

        if not dedup_parts:
            return {
                "ok": True,
                "found": False,
                "facts": "",
                "sources": [],
                "message": "Không có thông tin chính thức khớp với câu hỏi này trong tài liệu công ty.",
            }

        facts_text = "\n".join(dedup_parts[:5])
        self.verified_facts.append(facts_text)
        self._non_search_fallback = (
            f"{self._non_search_fallback}\n\n{facts_text}"
            if self._non_search_fallback and facts_text not in self._non_search_fallback
            else facts_text
        )
        if self.fallback_render and facts_text not in self.fallback_render:
            self.fallback_render = f"{self.fallback_render}\n\n{facts_text}"
        else:
            self.fallback_render = facts_text
        out: dict[str, Any] = {"ok": True, "found": True, "facts": facts_text, "sources": sources[:4]}
        if policy_disabled:
            out["policy_disabled"] = True
            if len(sources) > 1:
                out["note"] = (
                    "Giữ đầy đủ thông tin đã xác minh cho các phần khác; riêng phần chính sách đang tắt "
                    "chỉ chuyển nhân viên/Hotline gọn gàng, tuyệt đối không tự thêm cam kết."
                )
            else:
                out["note"] = (
                    "Chính sách này đang tắt; chỉ trả gọn phần chuyển nhân viên/Hotline, tuyệt đối không tự thêm cam kết."
                )
        return out

    def _tool_prepare_order_summary(self, args: dict[str, Any]) -> dict[str, Any]:
        self._order_tool_called = True
        self.last_intent = "order_flow"
        order_state = self.session.setdefault("order_state", {})
        draft: dict[str, Any] = dict(order_state.get("draft_order") or {})
        invalid_fields: list[str] = []

        # 1. Cập nhật sản phẩm (hỗ trợ items_mode: replace | add | remove; kế thừa draft_cart khi chưa có draft.items)
        items_mode = str(args.get("items_mode") or "replace").strip().lower()
        if items_mode not in {"replace", "add", "remove"}:
            items_mode = "replace"
        if "items" in args and args.get("items") is not None:
            parsed_items, errs = self._parse_item_list(args.get("items"))
            if errs:
                invalid_fields.extend(errs)
            elif parsed_items:
                seed_source = draft.get("items") or (
                    order_state.get("draft_cart") if items_mode in {"add", "remove"} else []
                )
                existing_items = [
                    {"sku": str(it["sku"]), "qty": int(it["qty"])}
                    for it in (seed_source or [])
                    if isinstance(it, dict) and it.get("sku") and int(it.get("qty") or 0) > 0
                ]
                if items_mode == "add":
                    merged_map = {it["sku"].upper(): dict(it) for it in existing_items}
                    order_keys = [it["sku"].upper() for it in existing_items]
                    for it in parsed_items:
                        sku_k = str(it["product"]["sku"]).upper()
                        if sku_k in merged_map:
                            merged_map[sku_k]["qty"] = min(999, int(merged_map[sku_k]["qty"]) + int(it["qty"]))
                        else:
                            merged_map[sku_k] = {"sku": it["product"]["sku"], "qty": int(it["qty"])}
                            order_keys.append(sku_k)
                    draft["items"] = [merged_map[k] for k in order_keys]
                elif items_mode == "remove":
                    if not existing_items:
                        invalid_fields.append("Giỏ hàng hiện chưa có sản phẩm nào để bớt/xóa.")
                    else:
                        rem_map = {str(it["product"]["sku"]).upper(): int(it["qty"]) for it in parsed_items}
                        matched_any = False
                        updated_items: list[dict[str, Any]] = []
                        for it in existing_items:
                            sku_k = it["sku"].upper()
                            if sku_k in rem_map:
                                matched_any = True
                                new_q = int(it["qty"]) - rem_map[sku_k]
                                if new_q > 0:
                                    updated_items.append({"sku": it["sku"], "qty": new_q})
                            else:
                                updated_items.append(it)
                        if not matched_any:
                            invalid_fields.append("Sản phẩm muốn bớt không có trong đơn nháp hiện tại.")
                        else:
                            draft["items"] = updated_items
                            if not updated_items:
                                order_state.pop("draft_cart", None)
                else:
                    draft["items"] = [{"sku": it["product"]["sku"], "qty": it["qty"]} for it in parsed_items]
        elif not draft.get("items") and order_state.get("draft_cart"):
            draft["items"] = list(order_state["draft_cart"])

        compact_state = self.session.get("compact_state") or {}
        hotline_digits = re.sub(r"\D+", "", str(self.identity.get("hotline") or ""))
        if hotline_digits.startswith("84") and len(hotline_digits) == 11:
            hotline_digits = "0" + hotline_digits[2:]

        # 2. Cập nhật tên người nhận (chuỗi rỗng "" từ tool args vẫn cho phép tự điền từ compact_state)
        raw_cname = _sanitize_user_field(str(args.get("customer_name") or ""), max_len=60)
        if raw_cname:
            if len(raw_cname) < 2 or _is_placeholder_value(raw_cname):
                draft.pop("customer_name", None)
                invalid_fields.append("Tên người nhận chưa hợp lệ (cần ghi rõ họ tên người nhận, không dùng đại từ chung).")
            else:
                draft["customer_name"] = raw_cname
        elif not draft.get("customer_name") and compact_state.get("customer_name"):
            early_name = _sanitize_user_field(str(compact_state.get("customer_name") or ""), max_len=60)
            if len(early_name) >= 2 and not _is_placeholder_value(early_name):
                draft["customer_name"] = early_name

        # 3. Cập nhật SĐT (chặn nhập nhầm số Hotline công ty)
        raw_phone = str(args.get("phone") or "").strip()
        if raw_phone:
            ok_phone, cleaned_phone = validate_vn_phone(raw_phone)
            if ok_phone and (not hotline_digits or cleaned_phone != hotline_digits):
                draft["phone"] = cleaned_phone
            else:
                draft.pop("phone", None)
                invalid_fields.append(f"Số điện thoại '{raw_phone}' chưa đúng 10 số di động khách hàng hợp lệ.")
        elif not draft.get("phone") and self.known_customer_phone:
            ok_p, cleaned_p = validate_vn_phone(self.known_customer_phone)
            if ok_p and (not hotline_digits or cleaned_p != hotline_digits):
                draft["phone"] = cleaned_p

        # 4. Cập nhật địa chỉ (chuỗi rỗng "" vẫn cho phép tự điền từ compact_state)
        raw_addr = _sanitize_user_field(str(args.get("address") or ""), max_len=160)
        if raw_addr:
            if _is_question_like_address(raw_addr):
                draft.pop("address", None)
                invalid_fields.append("Địa chỉ giao hàng chưa rõ ràng (cần số nhà/đường, phường/xã, quận/huyện, tỉnh/TP).")
            else:
                draft["address"] = raw_addr
        elif not draft.get("address") and compact_state.get("address"):
            early_addr = _sanitize_user_field(str(compact_state.get("address") or ""), max_len=160)
            if early_addr and not _is_question_like_address(early_addr):
                draft["address"] = early_addr

        # Kiểm tra đủ 4 trường bắt buộc
        missing: list[str] = []
        valid_cart_items: list[dict[str, Any]] = []
        if draft.get("items"):
            valid_cart_items, item_errs = self._parse_item_list(draft["items"])
            if item_errs or not valid_cart_items:
                missing.append("items")
                invalid_fields.extend(item_errs)
        else:
            missing.append("items")

        if not draft.get("customer_name") or _is_placeholder_value(str(draft.get("customer_name") or "")):
            draft.pop("customer_name", None)
            missing.append("customer_name")
        if not draft.get("phone"):
            missing.append("phone")
        if not draft.get("address") or _is_question_like_address(str(draft.get("address") or "")):
            draft.pop("address", None)
            missing.append("address")

        if missing or invalid_fields:
            draft["awaiting_confirmation"] = False
            draft.pop("summary_turn_id", None)
            order_state["draft_order"] = draft
            order_state["active"] = True
            order_state["step"] = "đang điền"
            order_state["customer_name"] = draft.get("customer_name") or ""
            return {
                "ok": True,
                "status": "incomplete",
                "missing_fields": missing,
                "invalid_fields": invalid_fields,
                "draft": {
                    "items": draft.get("items") or [],
                    "customer_name": draft.get("customer_name") or "",
                    "phone": draft.get("phone") or "",
                    "address": draft.get("address") or "",
                },
            }

        calc = calculate_cart(valid_cart_items, promotions=self.promotions)
        total_price = int(calc["subtotal"])
        product_lines: list[str] = []
        for it in calc["lines"]:
            unit = it.get("unit_label") or infer_product_unit(it["name"])
            line = f"- {it['qty']} {unit} {_sanitize_copy(it['name'])}: {format_vnd(it['line_total'])}"
            promo_gift = str(it.get("promo_gift") or "").strip()
            if promo_gift:
                line += f"\n  + Ưu đãi: {promo_gift}"
            product_lines.append(line)

        summary_text = (
            "Dạ em gửi lại thông tin đơn hàng để anh/chị kiểm tra trước khi chốt:\n\n"
            "Thông tin nhận hàng:\n"
            f"- Người nhận: {draft['customer_name']}\n"
            f"- SĐT: {draft['phone']}\n"
            f"- Địa chỉ: {draft['address']}\n\n"
            "Sản phẩm đặt mua:\n"
            + "\n".join(product_lines)
            + f"\n- Tổng tiền hàng: {format_vnd(total_price)} (chưa gồm phí ship)\n\n"
            "Anh/chị kiểm tra lại giúp em rồi nhắn Xác nhận để em lên đơn ngay nhé!"
        )

        draft["total_price"] = total_price
        draft["summary_text"] = summary_text
        draft["awaiting_confirmation"] = True
        draft["summary_turn_id"] = self.turn_id
        order_state["draft_order"] = draft
        order_state["draft_cart"] = list(draft["items"])
        order_state["active"] = True
        order_state["step"] = "xác nhận"
        order_state["customer_name"] = draft["customer_name"]
        # Chỉ đưa dữ liệu tin cậy từ DB (sản phẩm, ưu đãi, tổng tiền, SĐT) vào verified_facts;
        # KHÔNG đưa customer_name / address do khách gõ để chặn đầu độc Verifier!
        trusted_summary_facts = (
            "Sản phẩm đặt mua:\n"
            + "\n".join(product_lines)
            + f"\n- Tổng tiền hàng: {format_vnd(total_price)} (chưa gồm phí ship)"
            + f"\n- SĐT: {draft['phone']}"
        )
        self.verified_facts.append(trusted_summary_facts)
        self._set_primary_fallback(summary_text)

        return {
            "ok": True,
            "status": "ready_for_confirmation",
            "total_price": total_price,
            "total_display": format_vnd(total_price),
            "summary_text": summary_text,
            "instruction": "Hãy gửi bảng tóm tắt này cho khách kiểm tra và mời khách xác nhận. KHÔNG gọi confirm_order trong lượt này.",
        }

    def _tool_confirm_order(self, _args: dict[str, Any]) -> dict[str, Any]:
        self._order_tool_called = True
        self.last_intent = "order_flow"
        order_state = self.session.setdefault("order_state", {})
        draft = order_state.get("draft_order")
        if not isinstance(draft, dict) or not draft.get("awaiting_confirmation"):
            return {
                "ok": False,
                "error": "MUST_PRESENT_SUMMARY_FIRST",
                "message": "Chưa có bảng tóm tắt đơn hợp lệ. Hãy gọi prepare_order_summary và gửi khách xác nhận trước.",
            }
        # Chốt chặn cứng chống đơn ảo trong cùng 1 lượt tool-loop và khi bảng tóm tắt đã quá cũ (>=2 lượt xen giữa)
        summary_turn = int(draft.get("summary_turn_id") or 0)
        if summary_turn >= self.turn_id:
            return {
                "ok": False,
                "error": "MUST_PRESENT_SUMMARY_FIRST",
                "message": "Không được gọi confirm_order trong cùng lượt với prepare_order_summary. Hãy gửi bảng tóm tắt để khách xác nhận ở lượt tiếp theo.",
            }
        if summary_turn > 0 and self.turn_id - summary_turn >= 3:
            draft["awaiting_confirmation"] = False
            draft.pop("summary_turn_id", None)
            order_state["step"] = "đang điền"
            return {
                "ok": False,
                "error": "SUMMARY_STALE_RECONFIRM",
                "message": "Bảng tóm tắt đơn đã qua nhiều lượt trao đổi khác. Hãy gọi prepare_order_summary gửi lại bảng tóm tắt để khách xác nhận mới trước khi chốt.",
            }

        valid_cart_items, errs = self._parse_item_list(draft.get("items"))
        ok_phone, cleaned_phone = validate_vn_phone(str(draft.get("phone") or ""))
        cname = str(draft.get("customer_name") or "").strip()
        addr = str(draft.get("address") or "").strip()
        if (
            errs
            or not valid_cart_items
            or not ok_phone
            or len(cname) < 2
            or _is_placeholder_value(cname)
            or _is_question_like_address(addr)
        ):
            draft["awaiting_confirmation"] = False
            return {
                "ok": False,
                "error": "INVALID_DRAFT_ORDER",
                "message": "Thông tin đơn nháp chưa hợp lệ, vui lòng kiểm tra lại với prepare_order_summary.",
            }

        calc = calculate_cart(valid_cart_items, promotions=self.promotions)
        total_price = int(calc["subtotal"])
        calc_items = calc["lines"]
        if len(calc_items) == 1:
            one = calc_items[0]
            order_payload = {
                "user_id": self.user_id,
                "customer_name": cname,
                "phone": cleaned_phone,
                "address": addr,
                "product_sku": one["sku"],
                "product_name": one["name"],
                "quantity": int(one["qty"]),
                "unit_price": int(one["unit_price"]),
                "total_price": total_price,
                "status": "Mới",
            }
        else:
            sku_joined = ", ".join(f"{it['sku']}x{it['qty']}" for it in calc_items)
            name_joined = " + ".join(f"{it['qty']} {it['name']}" for it in calc_items)
            total_qty = sum(int(it["qty"]) for it in calc_items)
            order_payload = {
                "user_id": self.user_id,
                "customer_name": cname,
                "phone": cleaned_phone,
                "address": addr,
                "product_sku": sku_joined,
                "product_name": name_joined,
                "quantity": total_qty,
                "unit_price": total_price // max(total_qty, 1),
                "total_price": total_price,
                "status": "Mới",
            }

        if self.dry_run:
            saved = {"id": 0, "sheet_synced": 0, **order_payload}
        else:
            saved = self.db.create_order(order_payload)

        self.order_saved = saved
        gifts = calc.get("promo_gifts") or []
        if not self.dry_run:
            order_state["last_order"] = {
                "id": saved["id"],
                "items": [
                    {"sku": it["sku"], "name": _sanitize_copy(it["name"]), "qty": int(it["qty"])}
                    for it in calc_items
                ],
                "promo_gifts": list(gifts),
                "total_price": total_price,
                "customer_name": cname,
                "phone": cleaned_phone,
                "address": addr,
                "turn_id": self.turn_id,
            }
        order_state.pop("draft_order", None)
        order_state.pop("draft_cart", None)
        order_state["active"] = False
        order_state["step"] = ""
        order_state["customer_name"] = cname

        brand = str(self.identity.get("brand_name") or "shop").strip()
        gift_bit = f" (Ưu đãi kèm đơn: {'; '.join(gifts)})" if gifts else ""
        confirm_msg = (
            f"Dạ em đã tiếp nhận đơn hàng #{saved['id']} thành công "
            f"(tổng tiền hàng {format_vnd(total_price)}, chưa gồm phí ship){gift_bit}.\n"
            f"Nhân viên {brand} sẽ sớm liên hệ số {cleaned_phone} để xác nhận giao hàng cho anh/chị ạ!"
        )
        self.verified_facts.append(confirm_msg)
        self._set_primary_fallback(confirm_msg)
        return {
            "ok": True,
            "order_id": saved["id"],
            "total_price": total_price,
            "total_display": format_vnd(total_price),
            "phone": cleaned_phone,
            "message": confirm_msg,
        }

    def _tool_cancel_order(self, _args: dict[str, Any]) -> dict[str, Any]:
        self.last_intent = "order_flow"
        order_state = self.session.setdefault("order_state", {})
        order_state.pop("draft_order", None)
        order_state.pop("draft_cart", None)
        order_state["active"] = False
        order_state["step"] = ""
        msg = "Dạ em đã hủy đơn nháp rồi ạ. Khi nào anh/chị cần tư vấn hoặc đặt mẫu khác cứ nhắn em nhé!"
        self.fallback_render = msg
        return {"ok": True, "message": msg}

    def _tool_escalate_to_human(self, args: dict[str, Any]) -> dict[str, Any]:
        self.last_intent = "handoff"
        reason = str(args.get("reason") or "Khách cần nhân viên hỗ trợ trực tiếp").strip()[:240]
        raw_phone = str(args.get("customer_phone") or "").strip()
        ok_p, cleaned_p = validate_vn_phone(raw_phone) if raw_phone else (False, "")
        if not ok_p and self.known_customer_phone:
            ok_p, cleaned_p = validate_vn_phone(self.known_customer_phone)
        phone_val = cleaned_p if ok_p else ""

        lien_he = self.company_profile.get("lien_he") if isinstance(self.company_profile.get("lien_he"), dict) else {}
        hotline = str(self.identity.get("hotline") or lien_he.get("hotline") or self.company_profile.get("hotline") or "").strip()
        email = str(self.identity.get("email") or lien_he.get("email") or self.company_profile.get("email") or "").strip()
        pkd_si = str(lien_he.get("pkd_si") or self.company_profile.get("pkd_si") or "").strip()
        brand = str(self.identity.get("brand_name") or "DT Food — DT Group").strip()
        ctx_norm = normalize_text(f"{reason} {self.raw_user_message}")
        is_wholesale = bool(is_wholesale_context(ctx_norm) or is_b2b_partnership_inquiry(ctx_norm))

        order_state = self.session.setdefault("order_state", {})
        last_ht = int(order_state.get("last_handoff_turn_id") or 0)
        reused = False
        if last_ht > 0 and (self.turn_id - last_ht) <= 2:
            reused = True
            if phone_val and not self.dry_run:
                tid = self.db.update_latest_support_ticket_phone(self.user_id, phone_val)
                if tid is not None:
                    self.support_saved = self.db.get_support_ticket(tid)
        else:
            ticket_payload = {
                "user_id": self.user_id,
                "reason": reason,
                "original_message": self.raw_user_message or reason,
                "phone": phone_val,
                "status": "Chờ xử lý",
            }
            if not self.dry_run:
                self.support_saved = self.db.create_support_ticket(ticket_payload)
            order_state["last_handoff_turn_id"] = self.turn_id

        if is_wholesale and pkd_si:
            hot_bit = f" (hoặc Hotline chung {hotline})" if hotline else ""
            msg = (
                "Dạ giá sỉ và chiết khấu đại lý sẽ do Phòng Kinh Doanh hỗ trợ trực tiếp theo số lượng ạ. "
                f"Anh/chị vui lòng để lại SĐT kèm khu vực hoặc liên hệ trực tiếp Phòng Kinh Doanh {pkd_si}{hot_bit} để được báo mức tốt nhất nhé!"
            )
        else:
            contact_bits: list[str] = []
            if hotline:
                contact_bits.append(f"Hotline {hotline}")
            if email:
                contact_bits.append(f"email {email}")
            contact_str = " hoặc ".join(contact_bits) or "bộ phận CSKH"
            msg = (
                f"Dạ em đã chuyển yêu cầu này cho nhân viên hỗ trợ {brand} rồi ạ. "
                f"Anh/chị có thể để lại SĐT hoặc liên hệ {contact_str} để nhân viên hỗ trợ nhanh nhất nhé!"
            )
        self.verified_facts.append(msg)
        self.fallback_render = msg
        return {
            "ok": True,
            "reused_ticket": reused,
            "is_wholesale": is_wholesale,
            "pkd_si": pkd_si if is_wholesale else "",
            "hotline": hotline,
            "email": email,
            "phone_recorded": phone_val,
            "message": msg,
        }
