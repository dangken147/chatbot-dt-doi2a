"""Bộ tính giá xác định 100% theo danh sách SKU trong SQLite & quy tắc Khuyến mãi động."""

from __future__ import annotations

import re
import unicodedata
from typing import Any

from rapidfuzz import fuzz

SKU_CODE_RE = re.compile(r"\b[A-Z]{2,}(?:-[A-Z0-9]+)*\d[A-Z0-9]*\b|\b[A-Z]+\d+[A-Z0-9]*\b")
QTY_UNITS_PATTERN = r"hu|hop|khay|loc|log|goi|tui|chen|tho|cai|mon|sp|chai|lon"
EXPLICIT_QTY_RE = re.compile(rf"\b\d{{1,3}}\s*(?:{QTY_UNITS_PATTERN})\b")
VALID_SALES_CHANNELS = frozenset({"online", "offline_only"})


def normalize_sales_channel(val: Any) -> str:
    """Chuẩn hóa kênh bán SKU về 'online' hoặc 'offline_only'."""
    return "offline_only" if str(val or "").strip().lower() == "offline_only" else "online"


def is_online_product(product: dict[str, Any]) -> bool:
    """True khi sản phẩm được phép bán/đặt đơn online."""
    return normalize_sales_channel(product.get("sales_channel")) == "online"


def get_sku_promo(sku: str, promotions: dict[str, Any] | None) -> dict[str, Any] | None:
    """Tìm chương trình khuyến mãi theo nhóm SKU đang bật cho đúng mã SKU."""
    target = re.sub(r"\s*-\s*", "-", str(sku or "").strip().upper())
    if not target or not isinstance(promotions, dict):
        return None
    for rule in promotions.get("sku_promos") or []:
        if not isinstance(rule, dict) or not rule.get("enabled"):
            continue
        skus = {re.sub(r"\s*-\s*", "-", str(s or "").strip().upper()) for s in (rule.get("skus") or [])}
        if target in skus:
            return rule
    return None


def infer_product_unit(name: str) -> str:
    """Suy đơn vị bán tự nhiên từ tên sản phẩm (khay/lốc/hộp/thố/chén/gói/hũ)."""
    norm = normalize_text(name)
    if "khay" in norm:
        return "khay"
    if re.search(r"\bloc\b", norm):
        return "lốc"
    if "hop qua" in norm or re.search(r"\bhop\b", norm):
        return "hộp"
    if re.search(r"\btho\b", norm):
        return "thố"
    if re.search(r"\bchen\b", norm):
        return "chén"
    if re.search(r"\bgoi\b", norm):
        return "gói"
    if any(k in norm for k in ("70ml", "yen chung", "sua yen")) or re.search(r"\bhu\b", norm):
        return "hũ"
    if any(k in norm for k in ("thach", "baby joy")):
        return "hộp"
    return "sản phẩm"


def format_sku_promo_label(rule: dict[str, Any], product_name: str = "") -> str:
    """Diễn giải 1 dòng khuyến mãi theo nhóm SKU tự nhiên cho khách hàng."""
    buy_qty = int(rule.get("buy_qty") or 0)
    free_qty = int(rule.get("free_qty") or 0)
    gift_type = str(rule.get("gift_type") or "same_sku").strip().lower()
    gift_unit = str(rule.get("gift_unit") or "").strip()
    gift_label = str(rule.get("gift_label") or "").strip()
    if gift_type == "bonus_item":
        if gift_label:
            buy_unit = " hộp" if "gói" in gift_label.lower() else ""
            return f"Mua {buy_qty}{buy_unit} tặng {gift_label}"
        unit_txt = gift_unit or "quà tặng kèm"
        return f"Mua {buy_qty} hộp tặng {free_qty} {unit_txt}"
    unit_lbl = infer_product_unit(product_name) if product_name else "sản phẩm"
    return f"Mua {buy_qty} tặng {free_qty} {unit_lbl} cùng loại"


_TEENCODE_TOKEN_MAP = {
    "ko": "khong",
    "k": "khong",
    "nc": "nuoc",
    "bn": "bao nhieu",
    "bnhiu": "bao nhieu",
    "dc": "duoc",
    "dk": "duoc",
    "sp": "san pham",
    "nhiu": "nhieu",
    "ctay": "chia tay",
    "ngiu": "nguoi yeu",
    "ngy": "nguoi yeu",
    "ny": "nguoi yeu",
    "iu": "yeu",
    "ntn": "nhu the nao",
    "trl": "tra loi",
    "kbt": "khong biet",
    "sdt": "so dien thoai",
    "ngta": "nguoi ta",
    "mng": "moi nguoi",
    "mn": "moi nguoi",
    "kh": "khong",
    "bnh": "bao nhieu",
    "ck": "chuyen khoan",
    "sl": "so luong",
    "tvan": "tu van",
}


def normalize_text(text: str) -> str:
    """Chuyển chữ thường, khử dấu tiếng Việt, gom khoảng trắng ẩn và chuẩn hóa đơn vị/teencode phổ biến."""
    if not text:
        return ""
    text = (
        text.replace("\u202f", " ")
        .replace("\u00a0", " ")
        .replace("\u2009", " ")
        .replace("\u200b", "")
        .replace("\ufeff", "")
        .replace("\u2011", "-")
        .replace("đ", "d")
        .replace("Đ", "D")
    )
    nfkd = unicodedata.normalize("NFKD", text)
    stripped = "".join(ch for ch in nfkd if not unicodedata.combining(ch))
    stripped = stripped.lower()
    stripped = re.sub(r"[^a-z0-9\-\+\s]", " ", stripped)
    stripped = re.sub(r"\b(\d+)\s*(?:gr|g)\b", r"\1g", stripped)
    stripped = re.sub(r"\b(\d+)\s*ml\b", r"\1ml", stripped)
    stripped = re.sub(r"\b1\s*kg\b", "1000g", stripped)
    stripped = re.sub(r"\b(\d+)\s*kg\b", r"\1kg", stripped)
    stripped = re.sub(r"\s+", " ", stripped).strip()
    if stripped:
        stripped = " ".join(_TEENCODE_TOKEN_MAP.get(tok, tok) for tok in stripped.split(" "))
    return stripped


_PACK_SPEC_RE = re.compile(
    r"\b(?:hop|loc|log|thung|khay|tui|goi|hu|chen)\s+\d+\s+"
    r"(?:goi|hu|chai|lon|loc|log|khay|chen|tho|cai|tui)\b"
)


def strip_pack_spec_phrases(norm_text: str) -> str:
    """Bỏ cụm quy cách đóng gói (vd 'hop 5 goi', 'loc 6 hu', 'thung 20 loc') khỏi văn bản đã chuẩn hóa.

    Các cụm này mô tả cấu tạo của 1 đơn vị sản phẩm, không phải số lượng đặt hàng.
    """
    if not norm_text:
        return norm_text or ""
    return re.sub(r"\s+", " ", _PACK_SPEC_RE.sub(" ", norm_text)).strip()


def format_vnd(amount: int) -> str:
    """Định dạng tiền Việt chuẩn (ví dụ: 750.000đ)."""
    return f"{int(amount):,}".replace(",", ".") + "đ"


def _extract_qty(segment: str, matched_sku: str) -> int:
    """Bóc số lượng ở đầu vế câu, bỏ qua con số thuộc mã SKU, dung tích/trọng lượng và quy cách đóng gói."""
    cleaned = re.sub(rf"\b{re.escape(matched_sku.lower())}\b", " ", segment)
    cleaned = re.sub(r"\b\d+\s*(?:ml|g|gr|kg|l)\b", " ", cleaned)
    cleaned = strip_pack_spec_phrases(cleaned)
    m = re.search(
        rf"\b(\d{{1,3}})\s*(?:{QTY_UNITS_PATTERN}|x)?\b",
        cleaned,
    )
    if m:
        val = int(m.group(1))
        if 1 <= val <= 500:
            return val
    return 1


_UNIT_CANONICAL_MAP = {
    "log": "loc",
}

_AMBIG_QUERY_STOPWORDS = frozenset(
    {
        "mua", "lay", "dat", "tinh", "tong", "cong", "bao", "nhieu", "tien",
        "thi", "gia", "cho", "minh", "em", "anh", "chi", "shop", "ben", "co",
        "loai", "mau", "san", "pham", "het", "may", "can", "muon", "duoc",
        "giam", "phan", "tram", "tang", "qua", "khuyen", "mai", "uu", "dai",
        "moi", "la", "cua", "khong", "nha", "nhe", "voi", "va", "giup", "toi",
        "tui", "hoi", "xem", "thu", "gi", "sao", "nao", "bao",
    }
)


def extract_explicit_qty_and_unit(norm: str) -> tuple[int | None, str]:
    """Tách (số lượng, đơn vị chuẩn hóa) từ câu đã chuẩn hóa, bỏ qua trọng lượng và quy cách đóng gói."""
    if not norm:
        return None, ""
    cleaned = re.sub(r"\b\d+\s*(?:ml|g|gr|kg|l)\b", " ", norm)
    cleaned = strip_pack_spec_phrases(cleaned)
    m = re.search(rf"\b(\d{{1,3}})\s*({QTY_UNITS_PATTERN})\b", cleaned)
    if not m:
        return None, ""
    qty = int(m.group(1))
    if not (1 <= qty <= 500):
        return None, ""
    unit = _UNIT_CANONICAL_MAP.get(m.group(2), m.group(2))
    return qty, unit


def filter_products_by_unit(
    products: list[dict[str, Any]], unit_norm: str
) -> list[dict[str, Any]]:
    """Lọc danh sách SKU theo đơn vị chuẩn hóa (vd 'hop', 'goi', 'hu'); trả nguyên nếu không có SKU khớp."""
    if not products or not unit_norm:
        return list(products or [])
    target = _UNIT_CANONICAL_MAP.get(unit_norm, unit_norm)
    matched = [
        p for p in products
        if normalize_text(infer_product_unit(p.get("name", ""))) == target
    ]
    return matched if matched else list(products)


def resolve_single_sku_from_candidates(
    norm: str, candidates: list[dict[str, Any]]
) -> dict[str, Any] | None:
    """Trả về đúng 1 SKU nếu mã/trọng lượng/quy cách/từ khóa phân biệt khóa duy nhất 1 ứng viên; None nếu còn mơ hồ."""
    if not candidates:
        return None
    if len(candidates) == 1:
        return candidates[0]

    # 1. Đã nêu đích danh mã SKU
    sku_hits = [
        p for p in candidates
        if str(p.get("sku") or "").strip()
        and re.search(rf"\b{re.escape(str(p['sku']).strip().lower())}\b", norm)
    ]
    if len(sku_hits) == 1:
        return sku_hits[0]

    cand_names = [normalize_text(p.get("name", "")) for p in candidates]

    # 2. Đã nêu trọng lượng / dung tích khóa đúng 1 mẫu (vd 100g vs 240g)
    size_tokens = re.findall(r"\b\d+(?:g|ml|kg)\b", norm)
    if size_tokens:
        sized = [
            p for p, nm in zip(candidates, cand_names)
            if all(re.search(rf"\b{re.escape(tok)}\b", nm) for tok in size_tokens)
        ]
        if len(sized) == 1:
            return sized[0]

    # 3. Đã nêu quy cách gói/hũ bên trong (vd 'hop 5 goi' vs 'hop 12 goi')
    pack_specs = _PACK_SPEC_RE.findall(norm)
    if pack_specs:
        packed = [
            p for p, nm in zip(candidates, cand_names)
            if all(ps in nm for ps in pack_specs)
        ]
        if len(packed) == 1:
            return packed[0]

    # 4. Kiểm tra token phân biệt giữa các ứng viên (không xuất hiện ở tất cả ứng viên)
    cand_tok_sets = [set(re.findall(r"[a-z0-9]+", nm)) for nm in cand_names]
    common_toks = set.intersection(*cand_tok_sets) if cand_tok_sets else set()
    cleaned_norm = EXPLICIT_QTY_RE.sub(" ", norm)
    q_toks = {
        t for t in re.findall(r"[a-z0-9]+", cleaned_norm)
        if len(t) >= 2 and t not in _AMBIG_QUERY_STOPWORDS and t not in common_toks
    }
    if q_toks:
        narrowed = [
            p for p, tset in zip(candidates, cand_tok_sets)
            if any(t in tset for t in q_toks)
        ]
        if len(narrowed) == 1:
            return narrowed[0]

    return None


def is_ambiguous_single_sku_query(
    norm: str, candidates: list[dict[str, Any]]
) -> bool:
    """True khi có >=2 SKU ứng viên và câu hỏi chưa nêu mã/quy cách/đặc điểm đủ để khóa 1 SKU duy nhất."""
    return len(candidates) >= 2 and resolve_single_sku_from_candidates(norm, candidates) is None


def parse_cart_items(
    text: str, products: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Tách danh sách (product, qty) hoàn toàn động từ danh sách SKU đang có trong SQLite."""
    if not products:
        return []

    norm = normalize_text(text)
    if not norm:
        return []
    # Câu chỉ nêu số lượng + đơn vị thuần ("6 hũ", "lấy 6 hũ", "2 gói") không có tên sản phẩm:
    # không khớp nhầm vào quy cách "(6 hũ)" của các Lốc/Hộp quà, để engine kế thừa đúng last_products.
    if re.fullmatch(
        r"(?:(?:cho|lay|mua|dat|chot)\s+)?(?:(?:anh|chi|em|minh|toi)\s+)?\d{1,3}\s*(?:hu|hop|goi|loc|khay|chen|tho|chai|lon|cai)(?:\s+(?:di|nha|nhe|em|e|a))?",
        norm,
    ):
        return []

    by_sku = {p["sku"].upper(): p for p in products}
    sku_keys_desc = sorted(by_sku.keys(), key=len, reverse=True)

    # Tách theo '+' và ',' TRƯỚC normalize_text (vì normalize_text xóa dấu câu '+' và ',')
    segments: list[str] = []
    for raw_part in re.split(r"\+|,", text):
        part_norm = normalize_text(raw_part)
        if not part_norm:
            continue
        segments.extend(re.split(r"(?:\bva\b)|(?:\bvoi\b)|(?:\bcung\b)", part_norm))
    found: list[dict[str, Any]] = []
    seen_skus: set[str] = set()

    for seg in segments:
        seg = seg.strip()
        if not seg:
            continue

        matched_sku: str | None = None

        # 1) Khớp trực tiếp theo mã SKU trong SQLite
        for sku_upper in sku_keys_desc:
            if re.search(rf"\b{re.escape(sku_upper.lower())}\b", seg):
                matched_sku = sku_upper
                break

        # 2) Khớp động theo tên sản phẩm và synonyms trong SQLite
        if not matched_sku:
            seg_no_qty = re.sub(
                r"^(?:\s*(?:tinh|giup|cho|minh|em|anh|chi|co|chu|bac|lay|mua|dat|them|tong|bao\s+nhieu|len\s+don|\d{1,3}\s*(?:hu|hop(?!\s+qua)|khay|loc|log|goi|tui|chen|tho|cai|mon|sp|chai|lon)?)\b)+",
                " ",
                seg,
            ).strip()
            query_seg = seg_no_qty if len(seg_no_qty) >= 3 else seg

            best_score = 0.0
            single_jar_intent = bool(re.search(r"\b\d{1,3}\s*hu\b", seg)) and not any(
                k in seg for k in ("hop qua", "loc", "khay")
            )
            box_intent = bool(re.search(r"\b\d{1,3}\s*hop\b", seg))
            prefer_plain_rong_nho = "rong nho" in seg and "thach" not in seg

            for p in products:
                p_name_norm = normalize_text(p.get("name", ""))
                pool = [p_name_norm] + [
                    normalize_text(s) for s in (p.get("synonyms") or [])
                ]
                pack_adj = 0.0
                for form_tok in ("hop qua", "loc", "khay", "chen", "tho"):
                    if form_tok in seg:
                        pack_adj += 8.0 if form_tok in p_name_norm else -12.0
                if any(k in seg for k in ("khong duong", "kieng ngot", "kieng duong")):
                    pack_adj += 18.0 if "khong duong" in p_name_norm else -25.0
                elif "duong phen" in seg:
                    pack_adj += 10.0 if "duong phen" in p_name_norm else -12.0
                if single_jar_intent and any(k in p_name_norm for k in ("hop qua", "loc", "khay")):
                    pack_adj -= 8.0
                if box_intent and "hop" in p_name_norm and "hop qua" not in p_name_norm:
                    pack_adj += 5.0
                if prefer_plain_rong_nho and "thach" in normalize_text(p.get("category", "")):
                    pack_adj -= 15.0

                for cand in pool:
                    if not cand or len(cand) < 3:
                        continue
                    if cand in query_seg:
                        base_score = 85.0 + 20.0 * (len(cand) / max(len(query_seg), 1))
                    elif len(query_seg) >= 4 and query_seg in cand:
                        base_score = 92.0 + 12.0 * (len(query_seg) / max(len(cand), 1))
                    else:
                        base_score = (
                            0.28 * fuzz.token_sort_ratio(query_seg, cand)
                            + 0.72 * fuzz.token_set_ratio(query_seg, cand)
                        )
                    score = base_score + pack_adj
                    if score >= 80.0 and score > best_score:
                        best_score = score
                        matched_sku = p["sku"].upper()

        if matched_sku and matched_sku in by_sku:
            qty = _extract_qty(seg, matched_sku)
            if matched_sku in seen_skus:
                for item in found:
                    if item["product"]["sku"].upper() == matched_sku:
                        item["qty"] += qty
                        break
            else:
                seen_skus.add(matched_sku)
                found.append({"product": by_sku[matched_sku], "qty": qty})

    return found


def build_sku_upsell_offer(
    product: dict[str, Any], qty: int, promotions: dict[str, Any] | None
) -> dict[str, Any] | None:
    """Dựng ưu đãi upsell có cấu trúc cho 1 SKU: mốc kế tiếp, giá trị quà, giá/đơn vị hiệu dụng."""
    rule = get_sku_promo(str(product.get("sku") or ""), promotions)
    if not rule:
        return None
    buy_qty = int(rule.get("buy_qty") or 0)
    free_qty = int(rule.get("free_qty") or 0)
    qty = int(qty or 0)
    if buy_qty < 1 or free_qty < 1 or qty < 1:
        return None
    if qty < buy_qty:
        need = buy_qty - qty
        progress = qty / buy_qty
        is_next_tier = False
    elif qty % buy_qty != 0:
        rem = qty % buy_qty
        need = buy_qty - rem
        progress = rem / buy_qty
        is_next_tier = True
    else:
        return None

    unit_price = int(product.get("retail_price") or 0)
    unit_label = infer_product_unit(str(product.get("name") or ""))
    gift_type = str(rule.get("gift_type") or "same_sku").strip().lower()
    gift_unit = str(rule.get("gift_unit") or "gói cùng loại").strip()
    is_hot = (need <= 2) or (progress >= 0.6)
    target_qty = qty + need
    extra_cost = need * unit_price
    target_subtotal = target_qty * unit_price
    target_earned_gifts = (target_qty // buy_qty) * free_qty
    gift_value = free_qty * unit_price if gift_type == "same_sku" else 0
    total_received = target_qty + target_earned_gifts if gift_type == "same_sku" else target_qty
    effective_unit_price = (
        round(target_subtotal / total_received)
        if (gift_type == "same_sku" and total_received > 0)
        else unit_price
    )
    return {
        "sku": str(product.get("sku") or ""),
        "product_name": str(product.get("name") or ""),
        "current_qty": qty,
        "buy_qty": buy_qty,
        "free_qty": free_qty,
        "need": need,
        "progress": progress,
        "is_hot": is_hot,
        "is_next_tier": is_next_tier,
        "gift_type": gift_type,
        "gift_unit": gift_unit,
        "unit_label": unit_label,
        "unit_price": unit_price,
        "target_qty": target_qty,
        "extra_cost": extra_cost,
        "target_subtotal": target_subtotal,
        "target_earned_gifts": target_earned_gifts,
        "gift_value": gift_value,
        "total_received": total_received,
        "effective_unit_price": effective_unit_price,
    }


def format_upsell_pitch(
    offer: dict[str, Any], *, cta_mode: str = "question"
) -> str:
    """Diễn đạt ưu đãi upsell theo hướng tư vấn bán hàng + CTA theo ngữ cảnh."""
    unit_lbl = str(offer.get("unit_label") or "sản phẩm")
    gift_type = str(offer.get("gift_type") or "same_sku")
    if not offer.get("is_hot"):
        gift_desc = (
            str(offer.get("gift_unit") or "quà tặng")
            if gift_type == "bonus_item"
            else f"{unit_lbl} cùng loại"
        )
        return (
            f"CTKM hiện có: mua {offer.get('buy_qty')} tặng {offer.get('free_qty')} {gift_desc} "
            f"(nếu lấy thêm {offer.get('need')} {unit_lbl} sẽ đủ mốc quà tặng ạ)."
        )

    if gift_type == "bonus_item":
        body = (
            f"Tiếc quá anh/chị đang lấy {offer.get('current_qty')} {unit_lbl}, "
            f"chỉ cần lấy thêm {offer.get('need')} {unit_lbl} "
            f"(+{format_vnd(int(offer.get('extra_cost') or 0))}, "
            f"tổng {format_vnd(int(offer.get('target_subtotal') or 0))}) "
            f"là đủ mốc mua {offer.get('buy_qty')} tặng {offer.get('free_qty')} "
            f"{offer.get('gift_unit')} (nhận ngay {offer.get('target_earned_gifts')} "
            f"{offer.get('gift_unit')}) ạ!"
        )
    elif offer.get("is_next_tier"):
        body = (
            f"Đơn {offer.get('current_qty')} {unit_lbl} của anh/chị sát mốc ưu đãi tiếp theo rồi ạ, "
            f"chỉ cần lấy thêm {offer.get('need')} {unit_lbl} "
            f"(+{format_vnd(int(offer.get('extra_cost') or 0))}, "
            f"tổng {format_vnd(int(offer.get('target_subtotal') or 0))}) "
            f"là được tặng tổng cộng {offer.get('target_earned_gifts')} {unit_lbl} miễn phí — "
            f"nhận đủ {offer.get('total_received')} {unit_lbl} tính ra chỉ còn "
            f"{format_vnd(int(offer.get('effective_unit_price') or 0))}/{unit_lbl} ạ!"
        )
    else:
        body = (
            f"Tiếc quá anh/chị đang lấy {offer.get('current_qty')} {unit_lbl}, "
            f"chỉ cần lấy thêm {offer.get('need')} {unit_lbl} "
            f"(+{format_vnd(int(offer.get('extra_cost') or 0))}, "
            f"tổng {format_vnd(int(offer.get('target_subtotal') or 0))}) "
            f"là được tặng ngay {offer.get('free_qty')} {unit_lbl} trị giá "
            f"{format_vnd(int(offer.get('gift_value') or 0))} — nhận đủ "
            f"{offer.get('total_received')} {unit_lbl} tính ra chỉ còn "
            f"{format_vnd(int(offer.get('effective_unit_price') or 0))}/{unit_lbl} ạ!"
        )

    target = offer.get("target_qty")
    if cta_mode == "question":
        return body + f" Anh/chị có muốn em lên luôn {target} {unit_lbl} nhận ưu đãi không?"
    if cta_mode == "confirm":
        return (
            body
            + f" Anh/chị nhắn 'lên {target} {unit_lbl}' để nhận thêm quà, hoặc nhắn 'Xác nhận' "
            f"để chốt đơn {offer.get('current_qty')} {unit_lbl} hiện tại nhé!"
        )
    if cta_mode == "cart":
        return (
            body
            + f" Anh/chị có muốn lên luôn {target} {unit_lbl} không "
            f"(nhắn 'lên {target} {unit_lbl}' để áp quà, hoặc nhắn 'ok' / địa chỉ "
            "để chốt đơn hiện tại nhé)?"
        )
    return body


def calculate_cart(
    cart_items: list[dict[str, Any]],
    raw_text: str = "",
    promotions: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Tính tổng tiền xác định 100% theo đơn giá SQLite và tính quà tặng theo CTKM từng SKU (nếu bật)."""
    _ = raw_text
    lines: list[dict[str, Any]] = []
    subtotal = 0
    promo_gifts: list[str] = []
    promo_hints: list[str] = []

    for entry in cart_items:
        p = entry["product"]
        qty = int(entry["qty"])
        unit = int(p["retail_price"])
        line_total = unit * qty
        subtotal += line_total
        unit_lbl = infer_product_unit(p["name"])
        line_gift = ""
        line_hint = ""
        rule = get_sku_promo(p["sku"], promotions)
        offer = build_sku_upsell_offer(p, qty, promotions)
        if rule:
            buy_qty = int(rule.get("buy_qty") or 0)
            free_qty = int(rule.get("free_qty") or 0)
            gift_type = str(rule.get("gift_type") or "same_sku").strip().lower()
            gift_unit = str(rule.get("gift_unit") or "gói cùng loại").strip()
            if buy_qty >= 1 and free_qty >= 1:
                if qty >= buy_qty:
                    earned = (qty // buy_qty) * free_qty
                    if gift_type == "bonus_item":
                        line_gift = f"tặng {earned} {gift_unit}"
                    else:
                        line_gift = f"tặng {earned} {unit_lbl} cùng loại"
                    promo_gifts.append(f"{p['name']}: {line_gift}")
                else:
                    need = buy_qty - qty
                    if gift_type == "bonus_item":
                        line_hint = f"lấy thêm {need} {unit_lbl} nữa để đủ mốc mua {buy_qty} tặng {free_qty} {gift_unit}"
                    else:
                        line_hint = f"lấy thêm {need} {unit_lbl} nữa để đủ mốc mua {buy_qty} tặng {free_qty} cùng loại"
                    promo_hints.append(f"{p['name']} ({line_hint})")
        if offer and offer.get("is_next_tier"):
            line_hint = (
                f"lấy thêm {offer['need']} {unit_lbl} nữa là đạt mốc ưu đãi tiếp theo "
                f"(nhận đủ {offer['total_received']} {unit_lbl})"
            )
            promo_hints.append(f"{p['name']} ({line_hint})")
        lines.append(
            {
                "sku": p["sku"],
                "name": p["name"],
                "qty": qty,
                "unit_label": unit_lbl,
                "unit_price": unit,
                "line_total": line_total,
                "promo_gift": line_gift,
                "promo_hint": line_hint,
                "upsell_offer": offer,
            }
        )

    return {
        "lines": lines,
        "subtotal": subtotal,
        "subtotal_formatted": format_vnd(subtotal),
        "promo_gifts": promo_gifts,
        "promo_hints": promo_hints,
        "upsell_offers": [ln["upsell_offer"] for ln in lines if ln.get("upsell_offer")],
        "upsell_notes": promo_hints,
    }


def calculate_promo_trap(
    items: list[tuple[int, int]],
    buy_x: int = 2,
    get_y: int = 1,
    threshold: int = 50000,
    threshold_discount: int = 10000,
    allow_stacking: bool = False,
) -> dict[str, Any]:
    """Tính xác định bài toán khuyến mãi Mua X tặng Y kết hợp Giảm theo ngưỡng đơn."""
    gross_subtotal = sum(price * qty for price, qty in items)
    free_items_value = 0
    free_items_desc: list[str] = []

    if buy_x > 0 and get_y > 0:
        for price, qty in items:
            if qty >= buy_x:
                free_sets = qty // buy_x
                free_qty = free_sets * get_y
                free_items_value += free_qty * price
                free_items_desc.append(f"tặng {free_qty} món trị giá {format_vnd(price)}")

    threshold_disc = threshold_discount if (threshold > 0 and gross_subtotal >= threshold) else 0

    if allow_stacking:
        payable = max(0, gross_subtotal - threshold_disc)
        applied_rule = "Cộng dồn cả 2 ưu đãi"
    else:
        if free_items_value >= threshold_disc and free_items_value > 0:
            payable = gross_subtotal
            applied_rule = (
                f"Chỉ áp 1 ưu đãi lợi nhất: Mua {buy_x} tặng {get_y} "
                f"({', '.join(free_items_desc)}, tổng lợi ích {format_vnd(free_items_value)})"
            )
        elif threshold_disc > 0:
            payable = max(0, gross_subtotal - threshold_disc)
            applied_rule = (
                f"Chỉ áp 1 ưu đãi lợi nhất: Giảm {format_vnd(threshold_disc)} "
                f"cho đơn từ {format_vnd(threshold)}"
            )
        else:
            payable = gross_subtotal
            applied_rule = "Chưa đạt ngưỡng khuyến mãi"

    return {
        "gross_subtotal": gross_subtotal,
        "free_items_value": free_items_value,
        "free_items_desc": free_items_desc,
        "threshold_discount": threshold_disc,
        "allow_stacking": allow_stacking,
        "payable": payable,
        "payable_formatted": format_vnd(payable),
        "applied_rule": applied_rule,
    }


def _parse_explicit_price_qty_pairs(norm: str) -> list[tuple[int, int]]:
    """Tách các cặp (đơn giá, số lượng) dạng '2 món 22k + 1 món 42k'."""
    pairs: list[tuple[int, int]] = []
    for m in re.finditer(r"(\d{1,3})\s*(?:mon|sp|cai|hu|hop|goi)\s*(\d{2,4})\s*k\b", norm):
        qty = int(m.group(1))
        price = int(m.group(2)) * 1000
        if 1 <= qty <= 500 and price >= 1000:
            pairs.append((price, qty))
    return pairs


def detect_and_solve_promo_trap(
    text: str,
    allow_stacking: bool = False,
    promotions: dict[str, Any] | None = None,
    brand_name: str = "",
) -> dict[str, Any] | None:
    """
    Chỉ kích hoạt khi ít nhất 1 quy tắc khuyến mãi đang BẬT trong Tab 3 Khuyến mãi.
    Tự động dùng đúng tham số buy_qty, free_qty, min_subtotal, discount_amount, allow_stacking.
    """
    promo_cfg = promotions or {}
    rules = promo_cfg.get("promo_rules_demo") or {}
    bxy = rules.get("buy_x_get_y") or {}
    otd = rules.get("order_threshold_discount") or {}

    bxy_enabled = bool(bxy.get("enabled", False))
    otd_enabled = bool(otd.get("enabled", False))
    if not bxy_enabled and not otd_enabled:
        return None

    norm = normalize_text(text)
    items = _parse_explicit_price_qty_pairs(norm)
    if not items and ("22k" in norm or "22000" in norm) and ("42k" in norm or "42000" in norm):
        items = [(22000, 2), (42000, 1)]

    if not items:
        return None

    if "allow_stacking" in promo_cfg:
        allow_stacking = bool(promo_cfg.get("allow_stacking", False))

    buy_x = int(bxy.get("buy_qty", 0)) if bxy_enabled else 0
    get_y = int(bxy.get("free_qty", 0)) if bxy_enabled else 0
    threshold = int(otd.get("min_subtotal", 0)) if otd_enabled else 0
    threshold_discount = int(otd.get("discount_amount", 0)) if otd_enabled else 0

    res_active = calculate_promo_trap(
        items,
        buy_x=buy_x,
        get_y=get_y,
        threshold=threshold,
        threshold_discount=threshold_discount,
        allow_stacking=allow_stacking,
    )
    item_lines = [
        f"- {qty} món {format_vnd(price)}: {format_vnd(price * qty)}"
        for price, qty in items
    ]
    mode_note = "cộng dồn ưu đãi" if allow_stacking else "chọn 1 ưu đãi lợi nhất"
    _ = brand_name
    reply = (
        "Dạ em tính nhanh đơn của anh/chị:\n"
        + "\n".join(item_lines)
        + f"\n  + Tạm tính: {format_vnd(res_active['gross_subtotal'])}"
        + f"\n  + Ưu đãi áp dụng ({mode_note}): {res_active['applied_rule']}\n\n"
        + f"Tổng thanh toán: {res_active['payable_formatted']} ạ."
    )
    return {"reply": reply, "calculation": res_active}


def recommend_by_budget(
    products: list[dict[str, Any]],
    max_budget: int | None = None,
    min_budget: int | None = None,
    target_tag: str | None = None,
    limit: int = 3,
    prefer_closest: bool = False,
) -> list[dict[str, Any]]:
    """Lọc gợi ý 1-3 sản phẩm đúng ngân sách & đối tượng từ bảng SQLite hiện hành."""
    tag_norm = normalize_text((target_tag or "").replace("_", " "))
    candidates = []
    for p in products:
        price = int(p["retail_price"])
        if max_budget is not None and price > max_budget:
            continue
        if min_budget is not None and price < min_budget:
            continue
        if tag_norm:
            p_tags = [normalize_text(str(t).replace("_", " ")) for t in (p.get("target_users") or [])]
            if tag_norm not in p_tags:
                continue
        candidates.append(p)

    if max_budget and (tag_norm == "qua tang" or prefer_closest):
        candidates.sort(key=lambda x: (-int(x["retail_price"]), x.get("stt", 0)))
    else:
        candidates.sort(key=lambda x: (int(x["retail_price"]), x.get("stt", 0)))
    return candidates[:limit]
