"""Phễu 3 tầng nhận diện xưng hô khách hàng đa nền tảng (0ms, 0 token AI, chống nhầm đồng âm)."""

from __future__ import annotations

import re
from typing import Any

from app.config import load_region_rules

SPECIFIC_PRONOUNS = {"anh", "chị", "cô", "chú", "bác"}
FORMAL_NEUTRAL_PRONOUN = "quý khách"
VALID_PRONOUNS = SPECIFIC_PRONOUNS | {FORMAL_NEUTRAL_PRONOUN}
VALID_REGIONS = {"bac", "trung", "nam"}

# Cụm từ ngôi thứ 3 hoặc danh từ ghép gây nhiễu cần loại bỏ trước khi bắt tự xưng
_NOISE_PHRASES_RE = re.compile(
    r"\b(?:"
    r"anh\s*/\s*chị|anh\s+chị\s+em|anh\s+chị|anh\s+em|"
    r"anh\s*/\s*chi|anh\s+chi\s+em|anh\s+chi(?=\s+(?:muon|can|hoi|xem|tim|dat|lay|mua|co|khong|oi|a)\b|$)|"
    r"chi\s+tiet|"
    r"(?:em|minh|toi)\s+chi\s+(?:muon|can|hoi|xem|tim|dat|lay|mua)|"
    r"(?:cho|gui)\s+anh\s+(?:san\s+pham|sp|mau|hinh|that|chup|xem)|"
    r"anh\s+(?:trai|ấy|ta|kia|chồng|rể|cả|hai|ba|tư|hưởng|sáng)|"
    r"chị\s+(?:gái|ấy|ta|kia|dâu|vợ|cả|hai|ba|em)|"
    r"cô\s+(?:giáo|gái|bé|dâu|ấy|ta|bác|chú|bầu|độc)|"
    r"chú\s+(?:ấy|ta|kia|bác|ý|thích|rể)|"
    r"bác\s+(?:sĩ|sy|sỹ|ấy|ta|kia|gái|trai)|"
    r"(?:tặng|biếu)\s+(?:cho\s+)?(?:anh|chị|cô|chú|bác)|"
    r"(?:người\s+nhận|tên\s+người\s+nhận)\s*(?:là|:)?\s*(?:anh|chị|cô|chú|bác)|"
    r"(?:đặt|mua|lấy|nhận|gửi|ship|giao)\s+(?:hộ|giùm|dùm)\s+(?:cho\s+)?(?:anh|chị|cô|chú|bác)|"
    r"(?:anh|chị|cô|chú|bác)\s+(?:mình|tôi|tui|em|tớ|ruột|họ|vợ|chồng|bạn|đồng\s+nghiệp)|"
    r"(?:giao|ship|gửi|tặng|biếu)\s+(?:hàng\s+|đơn\s+)?(?:cho\s+)?(?:anh|chị|cô|chú|bác)\s+"
    r"(?!(?:nhé|nha|nhá|ạ|với|xem|luôn|ngay|đi|nhỉ|hen|nghen|giùm|dùm|ở|tại|về|ra|vào|vô|"
    r"nhận|kiểm|chốt|đặt|lấy|mua|hỏi|cần|muốn|vài|mấy|một|hai|ba|bốn|năm|ít|thêm|xíu|chút|"
    r"bảng|giá|mẫu|hình|ảnh|sản|sp|thông|chi|menu|sđt|sdt|số|địa|cái|loại|hộp|gói|hũ|lốc|"
    r"chén|thố|đơn|hàng|biết|tư|nhanh|sớm|liền|trước|sau|rồi|nữa)\b)[a-zà-ỹđ]{2,}|"
    r"tiếng\s+anh|nước\s+anh"
    r")\b",
    re.IGNORECASE,
)

# Tín hiệu đặt hộ / mua biếu: đơn cho người nhận, không phải giới tính của người mua.
_PROXY_ORDER_RE = re.compile(
    r"(?:"
    r"\b(?:đặt|mua|nhận|giao|lấy|gửi|ship)\s+(?:hộ|giùm|dùm)\b"
    r"|\b(?:đặt|mua|nhận|giao|lấy|gửi|ship)\s+giúp\s+(?:cho\s+)?(?:mẹ|má|bố|ba|ông|bà|vợ|chồng|con|bạn|sếp|người\s+thân|người\s+nhà|(?:anh|chị|cô|chú|bác)\s+(?:mình|tôi|tui|em|tớ|ruột|họ|gái|trai))\b"
    r"|\b(?:mua|đặt|gửi)\s+(?:làm\s+)?(?:quà\s+)?(?:tặng|biếu)\b"
    r"|\b(?:quà\s+(?:tặng|biếu)|biếu\s+(?:tặng|mẹ|má|bố|ba|ông|bà|cô|chú|bác|sếp|người\s+thân))\b"
    r"|\b(?:tặng|biếu)\s+(?:cho\s+)?(?:mẹ|má|bố|ba|ông|bà|cô|chú|bác|vợ|chồng|con|bạn|sếp|người\s+thân|người\s+nhà)\b"
    r"|\b(?:giao|ship|gửi|đặt|mua|lấy)\s+(?:hàng\s+|đơn\s+|quà\s+)?(?:về\s+|ra\s+|vô\s+|vào\s+)?cho\s+"
    r"(?:mẹ|má|bố|ba|ông|bà|vợ|chồng|con|bạn|sếp|khách|người\s+thân|người\s+nhà|gia\s+đình|(?:anh|chị|cô|chú|bác)\s+(?:mình|tôi|tui|em|tớ|ruột|họ|gái|trai))\b"
    r"|^\s*(?:người\s+nhận\s*[:\-]?\s*)?(?:cô|chú|bác|ông|bà|mẹ|má|bố|ba)\s+[a-zà-ỹđ]{2,}"
    r")",
    re.IGNORECASE,
)


def detect_proxy_order_signal(text: str) -> bool:
    """True khi khách đặt hộ / mua tặng người khác (không dùng để suy giới tính người mua)."""
    return bool(_PROXY_ORDER_RE.search((text or "").strip().lower()))

# Ưu tiên 1: Khách chủ động đính chính cách xưng hô
_EXPLICIT_CALL_RE = re.compile(
    r"\b(?:gọi|xưng)\s+(?:em\s+|mình\s+|tôi\s+)?(?:là\s+)?(anh|chị|cô|chú|bác|quý\s+khách)\b",
    re.IGNORECASE,
)
_EXPLICIT_MALE_RE = re.compile(
    r"\b(?:mình|tôi|em|tớ)\s+(?:là|la)\s+(?:nam|con\s+trai|đàn\s+ông)\b",
    re.IGNORECASE,
)
_EXPLICIT_FEMALE_RE = re.compile(
    r"\b(?:mình|tôi|em|tớ)\s+(?:là|la)\s+(?:nữ|nu|con\s+gái|phụ\s+nữ)\b",
    re.IGNORECASE,
)

# Tự xưng trang trọng "tôi" (không phân biệt giới) -> "quý khách"
_FORMAL_TOI_SUBJ_RE = re.compile(
    r"(?:^|[\s,;.!?])tôi\s+"
    r"(?:muốn|cần|hỏi|đặt|lấy|mua|xem|tìm|chốt|nhận|ở|tên|dùng|uống|"
    r"ăn|đang|sẽ|đã|chưa|thích|nhờ|xin|không|ko\b|có|biết|thấy|nghe|gửi)",
    re.IGNORECASE,
)
_FORMAL_TOI_OBJ_RE = re.compile(
    r"\b(?:cho|giúp|lấy|đặt|bán|tính|tư\s+vấn|báo\s+giá|lên\s+đơn|chốt|ship|giao|nhắn|gọi|"
    r"gửi|của)\s+(?:giúp\s+|cho\s+)?tôi(?=$|[\s,;.!?])",
    re.IGNORECASE,
)
_UNACCENTED_TOI_RE = re.compile(
    r"(?:^|[\s,;.!?])toi\s+(?:muon|can|dat|mua|hoi|lay|xem|tim|chot)(?=$|[\s,;.!?])",
    re.IGNORECASE,
)

# Ưu tiên 2: Khớp tiếng Việt có dấu trong khung tự xưng (chống ảnh/chỉ/có/chủ/bắc)
_SUBJ_ACCENTED_RE = re.compile(
    r"(?:^|[\s,;.!?])(anh|chị|cô|chú|bác)\s+"
    r"(?:muốn|cần|hỏi|đặt|lấy|mua|xem|tìm|chốt|nhận|ở|tên|dùng|uống|ăn|"
    r"đang|sẽ|đã|chưa|thích|nhờ|xin|không|ko\b|có|quan\s+tâm|tính|định|"
    r"mới|vừa|hay|thường|từng|cũng|chỉ|chọn|đổi|sửa|hủy|gửi|nhắn|gọi|"
    r"chuyển|thanh\s+toán|cảm\s+ơn|cám\s+ơn|biết|thấy|nghe|đọc|bị|làm|"
    r"đi|về|là|ngại|sợ|lo|tiếc|hài\s+lòng|ưng|khen|chê|góp\s+ý)",
    re.IGNORECASE,
)
_OBJ_ACCENTED_RE = re.compile(
    r"\b(?:cho|giúp|lấy|đặt|bán|tính|tư\s+vấn|báo\s+giá|lên\s+đơn|chốt|ship|giao|nhắn|gọi|của)\s+"
    r"(?:giúp\s+|cho\s+)?(anh|chị|cô|chú|bác)(?=$|[\s,;.!?])",
    re.IGNORECASE,
)
_SEND_ACCENTED_RE = re.compile(
    r"\bgửi\s+(?:(?:giúp\s+|cho\s+)(chị|cô|chú|bác)|cho\s+(anh))(?=$|[\s,;.!?])",
    re.IGNORECASE,
)

# Fallback không dấu cực kỳ chặt (chỉ bắt các cụm không thể nhầm với địa chỉ / ảnh)
_UNACCENTED_CHI_RE = re.compile(
    r"(?:^|[\s,;.!?])(?:chi\s+(?:muon|can|dat|lay|hoi|mua|xem|tim|thich|chot|quan\s+tam|gui|cam\s+on)|(?:cho|giup|lay|dat|ban|tinh|tu\s+van\s+giup|bao\s+gia\s+cho|cua)\s+chi)(?=$|[\s,;.!?])",
    re.IGNORECASE,
)
_UNACCENTED_ANH_RE = re.compile(
    r"(?:^|[\s,;.!?])(?:anh\s+(?:muon|can|dat|lay|hoi|mua|xem|tim|thich|chot|quan\s+tam|gui|cam\s+on)|(?:cho|giup|lay|dat|ban|tinh|tu\s+van\s+giup|bao\s+gia\s+cho|cua)\s+anh)(?=$|[\s,;.!?])",
    re.IGNORECASE,
)

# Tầng 2: Tên đệm tiếng Việt độ chắc >= 95% (tên trung tính tuyệt đối không đoán)
_FEMALE_MIDDLE_TOKENS = {"thị", "thùy", "bích", "diễm", "tuyết", "cẩm", "kiều"}
_MALE_MIDDLE_TOKENS = {"văn", "đức", "mạnh", "hữu", "đình", "trọng", "viết", "quang", "công"}
_FEMALE_GIVEN_PAIRS = {
    "hồng nhung",
    "phương thảo",
    "thu trang",
    "kim ngân",
    "mỹ linh",
    "bích ngọc",
    "quỳnh như",
    "như quỳnh",
    "ngọc trâm",
    "thanh huyền",
    "thảo vy",
    "tuyết nhi",
}
_MALE_GIVEN_PAIRS = {
    "hoàng nam",
    "anh tuấn",
    "minh quân",
    "quốc bảo",
    "xuân trường",
    "tuấn anh",
    "đức anh",
}

_PRONOUN_PLACEHOLDER_RE = re.compile(r"\banh\s*/\s*chị\b", re.IGNORECASE)


def _detect_explicit_pronoun(raw: str) -> str:
    """Nhận diện khách chủ động gọi/xưng hoặc tự khai giới tính (ưu tiên cao nhất)."""
    if m := _EXPLICIT_CALL_RE.search(raw):
        return re.sub(r"\s+", " ", m.group(1).lower()).strip()
    if _EXPLICIT_MALE_RE.search(raw):
        return "anh"
    if _EXPLICIT_FEMALE_RE.search(raw):
        return "chị"
    return ""


def detect_pronoun_from_text(text: str) -> str:
    """Tầng 1: Nhận diện đại từ tự xưng trong tin nhắn khách (độ chắc ~99%)."""
    raw = (text or "").strip().lower()
    if not raw:
        return ""

    explicit = _detect_explicit_pronoun(raw)
    if explicit:
        return explicit

    cleaned = _NOISE_PHRASES_RE.sub(" ", raw)

    for rx in (_SUBJ_ACCENTED_RE, _OBJ_ACCENTED_RE):
        if m := rx.search(cleaned):
            val = m.group(1).lower()
            if val in SPECIFIC_PRONOUNS:
                return val

    if m := _SEND_ACCENTED_RE.search(cleaned):
        val = (m.group(1) or m.group(2) or "").lower()
        if val in SPECIFIC_PRONOUNS:
            return val

    # Chỉ chạy fallback không dấu khi chuỗi không chứa dấu tiếng Việt
    if cleaned.isascii():
        if _UNACCENTED_CHI_RE.search(cleaned):
            return "chị"
        if _UNACCENTED_ANH_RE.search(cleaned):
            return "anh"
        if _UNACCENTED_TOI_RE.search(cleaned):
            return FORMAL_NEUTRAL_PRONOUN

    # Tự xưng trang trọng "tôi" (có dấu) chỉ xét sau khi đã loại hết đại từ cụ thể.
    if _FORMAL_TOI_SUBJ_RE.search(cleaned) or _FORMAL_TOI_OBJ_RE.search(cleaned):
        return FORMAL_NEUTRAL_PRONOUN

    return ""


def detect_pronoun_from_name(full_name: str) -> str:
    """Tầng 2: Suy luận bảo thủ từ họ tên tiếng Việt thật (>= 2 từ, không đoán tên trung tính)."""
    cleaned = re.sub(r"[^a-zA-ZÀ-ỹ\s]", " ", (full_name or "").strip().lower())
    tokens = [t for t in cleaned.split() if t]
    if len(tokens) < 2:
        return ""

    # Kiểm tra tên đệm khi có >= 3 từ (Họ + Đệm + Tên)
    if len(tokens) >= 3:
        middles = set(tokens[1:-1])
        if middles & _FEMALE_MIDDLE_TOKENS:
            return "chị"
        if middles & _MALE_MIDDLE_TOKENS:
            return "anh"

    # Kiểm tra cặp 2 từ cuối (tên ghép đặc trưng rõ giới tính)
    tail_pair = f"{tokens[-2]} {tokens[-1]}"
    if tail_pair in _FEMALE_GIVEN_PAIRS:
        return "chị"
    if tail_pair in _MALE_GIVEN_PAIRS:
        return "anh"

    return ""


def resolve_pronoun(current: str, text: str, full_name: str = "") -> str:
    """Hợp nhất Phễu 3 tầng: đại từ cụ thể luôn thắng, "quý khách" không ghi đè giới tính đã biết."""
    cur = (current or "").strip().lower()
    raw = (text or "").strip().lower()

    explicit = _detect_explicit_pronoun(raw)
    if explicit:
        return explicit

    from_text = detect_pronoun_from_text(text)
    if from_text in SPECIFIC_PRONOUNS:
        return from_text

    if cur in SPECIFIC_PRONOUNS:
        return cur

    from_name = detect_pronoun_from_name(full_name)
    if from_name in SPECIFIC_PRONOUNS:
        return from_name

    if from_text == FORMAL_NEUTRAL_PRONOUN:
        return FORMAL_NEUTRAL_PRONOUN

    if cur == FORMAL_NEUTRAL_PRONOUN:
        return FORMAL_NEUTRAL_PRONOUN

    return ""


def _soften_repeated_anh_chi(reply: str, *, include_first: bool = False) -> str:
    """Giữ 'anh/chị' lần đầu, đổi các lần chủ ngữ lặp lại thành 'mình' cho tự nhiên.

    Không đụng vào tân ngữ / cụm giới từ như "cho anh/chị", "của anh/chị".
    Khi `include_first=True`, lần xuất hiện đầu tiên cũng được phép đổi nếu nó đứng
    ở vị trí chủ ngữ (dùng cho các bước đặt đơn nối tiếp khi chưa rõ giới tính).
    """
    replacements: list[tuple[int, int, str]] = []
    seen = 0
    for m in _PRONOUN_PLACEHOLDER_RE.finditer(reply):
        seen += 1
        if seen == 1 and not include_first:
            continue
        prefix = reply[: m.start()]
        suffix = reply[m.end() :]
        if re.search(
            r"(?:^|\s)(?:cho|của|với|giúp|gửi|tới|đến|thương|hẹn|bên|cùng|chào|cảm\s+ơn)\s*$",
            prefix,
            re.IGNORECASE,
        ):
            continue
        if not re.match(
            r"^\s+(?:nhắn|cho|cần|xem|chọn|muốn|đặt|ghi|nhập|kiểm\s+tra|gọi|"
            r"để\s+lại|cứ|có\s+thể|vui\s+lòng|thử|tham\s+khảo|chốt|lấy|mua|"
            r"dùng|uống|nghỉ|trả\s+lời|điền|xác\s+nhận|gửi|tiếp\s+tục|bấm|liên\s+hệ)\b",
            suffix,
            re.IGNORECASE,
        ):
            continue
        orig = m.group(0)
        replacements.append((m.start(), m.end(), "Mình" if orig[0].isupper() else "mình"))

    if not replacements:
        return reply
    out: list[str] = []
    last = 0
    for start, end, repl in replacements:
        out.append(reply[last:start])
        out.append(repl)
        last = end
    out.append(reply[last:])
    return "".join(out)


def apply_pronoun(
    reply: str,
    pronoun: str,
    region: str = "",
    *,
    soften_first_subject: bool = False,
) -> str:
    """Tầng 3: Thay 'anh/chị' sang đại từ đã chốt và đổi 'em' -> 'con'/'cháu' với khách lớn tuổi."""
    p = (pronoun or "").strip().lower()
    if not reply:
        return reply
    if p not in VALID_PRONOUNS:
        return _soften_repeated_anh_chi(reply, include_first=soften_first_subject)

    def _repl(match: re.Match[str]) -> str:
        orig = match.group(0)
        return p[0].upper() + p[1:] if orig[0].isupper() else p

    out = _PRONOUN_PLACEHOLDER_RE.sub(_repl, reply)
    if p in {"cô", "chú", "bác"}:
        self_ref = "cháu" if (region or "").strip().lower() == "bac" else "con"
        cap_ref = self_ref[0].upper() + self_ref[1:]
        out = re.sub(
            r"(^|[.!?\n]\s+)Em\b(?=\s+(?:là|chào|hỗ trợ|gửi|kiểm tra|ghi nhận|lưu|tính|gợi ý|báo|xin|chưa|không|đã|sẽ|chọn|lên|cảm ơn))",
            rf"\1{cap_ref}",
            out,
        )
        out = re.sub(
            r"\b(Dạ|Vâng)(,?\s+)em\b(?!\s+(?:bé|nhỏ|gái|trai)\b)",
            rf"\1\2{self_ref}",
            out,
        )
        out = re.sub(
            r"\b(cho|giúp|bên|của|nhắn|gọi|để|với|hỏi)\s+em\b(?!\s+(?:bé|nhỏ|gái|trai)\b)",
            rf"\1 {self_ref}",
            out,
        )
        out = re.sub(
            r"\bem\s+(chào|là|hỗ trợ|gửi|kiểm tra|ghi nhận|lưu|tính|gợi ý|báo|xin|chưa|không|đã|sẽ|chọn|lên|cảm ơn)\b",
            rf"{self_ref} \1",
            out,
        )
    return out


_COMPILED_TERMS_CACHE: dict[tuple[str, ...], tuple[tuple[str, re.Pattern[str]], ...]] = {}
_COMPILED_TERMS_MAX = 64


def _get_compiled_terms(terms: list[str] | None) -> tuple[tuple[str, re.Pattern[str]], ...]:
    cleaned: list[str] = []
    seen: set[str] = set()
    for term in terms or []:
        t = str(term or "").strip().lower()
        if t and t not in seen:
            seen.add(t)
            cleaned.append(t)
    key = tuple(cleaned)
    cached = _COMPILED_TERMS_CACHE.get(key)
    if cached is not None:
        return cached
    compiled = tuple(
        (t, re.compile(rf"(?<!\w){re.escape(t)}(?!\w)", re.IGNORECASE))
        for t in cleaned
    )
    if len(_COMPILED_TERMS_CACHE) >= _COMPILED_TERMS_MAX:
        _COMPILED_TERMS_CACHE.pop(next(iter(_COMPILED_TERMS_CACHE)))
    _COMPILED_TERMS_CACHE[key] = compiled
    return compiled


def _match_terms(text: str, terms: list[str]) -> list[str]:
    hits: list[str] = []
    for t, rx in _get_compiled_terms(terms):
        if rx.search(text):
            hits.append(t)
    return hits


def inspect_region_signals(
    text: str,
    customer_name: str = "",
    rules: dict[str, Any] | None = None,
    *,
    include_pronoun_and_style: bool = True,
) -> dict[str, Any]:
    """Phân tích tín hiệu Bắc/Trung/Nam có chấm điểm và trả về chi tiết từ khóa/địa danh đã khớp."""
    cfg = rules or load_region_rules()
    enabled = bool(cfg.get("enabled", True))
    pronoun = resolve_pronoun("", text, customer_name) if include_pronoun_and_style else ""
    raw = (text or "").strip().lower()
    region_cfgs = cfg.get("regions") or {}

    matched: dict[str, list[str]] = {code: [] for code in VALID_REGIONS}
    scores: dict[str, int] = {code: 0 for code in VALID_REGIONS}

    if not enabled or not raw:
        return {
            "region": "",
            "region_label": "Toàn quốc",
            "scores": scores,
            "matched": matched,
            "pronoun": pronoun or "anh/chị",
            "style_rule": "",
            "enabled": enabled,
        }

    # Loại các cụm từ nhiễu trước khi quét (dùng regex đã biên dịch sẵn)
    cleaned = raw
    for _n, rx in _get_compiled_terms(cfg.get("noise_phrases") or []):
        cleaned = rx.sub(" ", cleaned)

    # Bước 1: Quét địa danh trước (+2 điểm/địa danh) và xóa khỏi bản sao quét từ khóa bằng regex đã biên dịch sẵn
    kw_text = cleaned
    matched_location_pairs: list[tuple[str, re.Pattern[str]]] = []
    for code in ("bac", "trung", "nam"):
        for loc, rx in _get_compiled_terms((region_cfgs.get(code) or {}).get("locations") or []):
            if rx.search(cleaned):
                matched[code].append(f"[+2 địa danh] {loc}")
                scores[code] += 2
                matched_location_pairs.append((loc, rx))

    if matched_location_pairs:
        for _loc, rx in sorted(matched_location_pairs, key=lambda pair: len(pair[0]), reverse=True):
            kw_text = rx.sub(" ", kw_text)

    # Bước 2: Quét từ khóa/tiểu từ (+1 điểm/từ khóa)
    for code in ("bac", "trung", "nam"):
        kws = _match_terms(kw_text, (region_cfgs.get(code) or {}).get("keywords") or [])
        for kw in kws:
            matched[code].append(f"[+1 từ khóa] {kw}")
            scores[code] += 1

    # Chốt vùng thắng nếu điểm cao nhất > 0 và không bị hòa
    ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    top_code, top_score = ranked[0]
    second_score = ranked[1][1] if len(ranked) > 1 else 0
    region = top_code if (top_score > 0 and top_score > second_score) else ""
    label = (
        ((region_cfgs.get(region) or {}).get("label") or region)
        if region
        else "Toàn quốc"
    )
    style_rule = (
        build_region_style_rule(region, pronoun, cfg)
        if (include_pronoun_and_style and region)
        else ""
    )

    return {
        "region": region,
        "region_label": label,
        "scores": scores,
        "matched": matched,
        "pronoun": pronoun or "anh/chị",
        "style_rule": style_rule,
        "enabled": enabled,
    }


def resolve_region(current: str, text: str) -> str:
    """Cập nhật vùng giọng khi có tín hiệu mới rõ ràng; ngược lại giữ vùng đã nhớ."""
    cfg = load_region_rules()
    if not cfg.get("enabled", True):
        return ""
    detected = inspect_region_signals(
        text, rules=cfg, include_pronoun_and_style=False
    )["region"]
    if detected:
        return detected
    return current if current in VALID_REGIONS else ""


def build_region_style_rule(
    region: str, pronoun: str = "", rules: dict[str, Any] | None = None
) -> str:
    """Sinh 1 dòng nhắc sắc thái (~25 token) cho <reminder> theo vùng miền đã chốt."""
    reg = (region or "").strip().lower()
    if reg not in VALID_REGIONS:
        return ""
    cfg = rules or load_region_rules()
    rcfg = (cfg.get("regions") or {}).get(reg) or {}
    p = (pronoun or "").strip().lower()
    elder = p in {"cô", "chú", "bác"}
    tpl = rcfg.get("style_elder") if elder else rcfg.get("style_peer")
    if not tpl:
        return ""
    return str(tpl).replace("{pronoun}", p or "cô/chú/bác")
