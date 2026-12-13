"""Các hàm thuần kiểm soát Guardrails, tra cứu hồ sơ, nén hội thoại và định dạng danh sách sản phẩm."""

from __future__ import annotations

import re
from typing import Any

from app.pricing import format_vnd, normalize_text, recommend_by_budget

_AUDIENCE_HINTS: list[tuple[str, tuple[str, ...]]] = [
    ("trẻ em", ("tre em", "cho be", "con nho", "chau", "be 4", "be 5")),
    ("kiêng đường", ("kieng duong", "khong duong", "tieu duong", "it ngot")),
    ("người lớn tuổi", ("ong ba", "nguoi gia", "lon tuoi", "bo me")),
    ("biếu tặng", ("qua tang", "bieu", "tang sep", "lam qua", "di tham")),
    ("ăn vặt", ("an vat", "thach")),
]

_PROFILE_KEY_LABELS = {
    "ten_phap_nhan": "Đơn vị",
    "mst": "Mã số thuế",
    "mst_dt_khanh_hoa": "Mã số thuế DT Khánh Hòa",
    "lanh_dao": "Lãnh đạo / Đại diện pháp luật",
    "gio_lam_viec": "Giờ làm việc",
    "dia_chi": "Địa chỉ",
    "lien_he.hotline": "Hotline",
    "lien_he.pkd_si": "PKD/Mua sỉ",
    "lien_he.email": "Email",
    "lien_he.website_ban_le": "Website bán lẻ",
    "lien_he.website_tap_doan": "Website tập đoàn",
    "lich_su_quy_mo.tien_than": "Tiền thân thành lập",
    "lich_su_quy_mo.dkkd_dt_khanh_hoa": "ĐKKD DT Khánh Hòa",
    "lich_su_quy_mo.dkkd_dt_food": "ĐKKD DT Food",
    "lich_su_quy_mo.nha_may": "Nhà máy",
    "lich_su_quy_mo.nhan_su": "Nhân sự",
    "lich_su_quy_mo.phan_phoi": "Hệ thống phân phối",
    "vung_nuoi_rong_nho.tong_dien_tich": "Tổng vùng nuôi rong nho",
    "vung_nuoi_rong_nho.huu_co_quacert": "Vùng hữu cơ QUACERT",
    "chung_nhan_con_hieu_luc": "Chứng nhận còn hiệu lực",
    "nhom_san_pham_chinh": "Nhóm sản phẩm chính",
}

_COMPANY_TOPIC_HINTS = (
    "cong ty", "dia chi", "o dau", "tru so", "hotline", "so dien thoai",
    "lien he", "email", "website", "trang web", "chung nhan", "giay phep",
    "iso", "haccp", "attp", "huu co", "quacert", "nha may", "quy mo",
    "nhan su", "nhan vien", "mst", "ma so thue", "thanh lap", "lich su",
    "vung nuoi", "phan phoi", "npp", "gioi thieu cong ty", "ve cong ty",
    "phap nhan", "lanh dao", "chu tich", "giam doc", "tong giam doc",
    "dai dien phap luat", "gio lam viec", "mo cua", "dien tich",
    "san luong", "dt group", "xuat khau", "ky luc",
)

_PROFILE_STOPWORDS = {
    "cong", "cua", "cho", "nhu", "nao", "ban", "con", "hon", "khong",
    "minh", "anh", "chi", "shop", "ben", "nay", "kia", "bao", "nhieu",
    "san", "pham", "duoc", "giup", "voi", "lam", "thi", "vay", "nha",
    "nhung", "cac", "co", "tuoi", "mua", "hang", "moi", "ngay", "dau",
}


def flatten_company_profile(profile: dict[str, Any]) -> list[tuple[str, str]]:
    """Chuyển dict Hồ sơ công ty thành danh sách (khóa, giá trị chuỗi) để tra cứu và nạp ngữ cảnh."""
    entries: list[tuple[str, str]] = []

    def walk(obj: Any, prefix: str = "") -> None:
        if isinstance(obj, dict):
            for k, v in obj.items():
                key_path = f"{prefix}.{k}" if prefix else str(k)
                walk(v, key_path)
        elif isinstance(obj, list):
            if obj and all(not isinstance(x, (dict, list)) for x in obj):
                entries.append((prefix, ", ".join(str(x) for x in obj)))
            else:
                for idx, item in enumerate(obj):
                    walk(item, f"{prefix}[{idx}]")
        elif obj is not None and str(obj).strip():
            entries.append((prefix, str(obj).strip()))

    walk(profile)
    return entries


def compact_session_history(
    history: list[dict[str, str]],
    compact_state: dict[str, Any] | None,
    products: list[dict[str, Any]],
    threshold: int,
    keep_recent: int,
) -> tuple[list[dict[str, str]], dict[str, Any], bool]:
    """Deterministic Auto-Compact (0ms, 0 token LLM): nén tin cũ thành thẻ trạng thái cố định."""
    state = dict(compact_state or {})
    if threshold <= 0 or not history:
        return history, state, False

    total_chars = sum(len(m.get("content") or "") for m in history)
    if len(history) <= threshold and total_chars <= threshold * 200:
        return history, state, False

    keep_n = max(2, min(keep_recent, threshold))
    if len(history) <= keep_n:
        return history, state, False

    evicted = history[:-keep_n]
    kept = history[-keep_n:]
    skus: list[str] = list(state.get("skus") or [])
    known_skus = [p["sku"].upper() for p in products]

    for msg in evicted:
        raw = msg.get("content") or ""
        norm = normalize_text(raw)
        for sku_u in known_skus:
            if re.search(rf"\b{re.escape(sku_u.lower())}\b", norm):
                if sku_u in skus:
                    skus.remove(sku_u)
                skus.append(sku_u)

        if msg.get("role") == "user":
            m_k = re.search(r"(?:duoi|tam|khoang|ngan sach)\s*(\d{2,4})\s*k\b", norm)
            if m_k:
                state["budget"] = format_vnd(int(m_k.group(1)) * 1000)
            else:
                m_vnd = re.search(r"(?:duoi|tam|khoang|ngan sach)\s*(\d{2,3}\.\d{3})", raw.lower())
                if m_vnd:
                    state["budget"] = m_vnd.group(1) + "đ"
            for label, hints in _AUDIENCE_HINTS:
                if any(h in norm for h in hints):
                    state["audience"] = label
                    break
            m_phone = re.search(r"0\d{9}", re.sub(r"[\s\.\-]", "", raw))
            if m_phone:
                state["phone"] = m_phone.group(0)

    if skus:
        state["skus"] = skus[-3:]
    state["compacted_count"] = int(state.get("compacted_count") or 0) + len(evicted)
    return kept, state, True


def format_compact_summary(compact_state: dict[str, Any] | None) -> str:
    """Định dạng thẻ nén thành 1 dòng gọn (~40 token) cho Model 4B và giao diện Tab 5."""
    if not compact_state or not compact_state.get("compacted_count"):
        return ""
    parts = [f"Đã nén {compact_state['compacted_count']} tin cũ"]
    if compact_state.get("skus"):
        parts.append("SKU quan tâm: " + ", ".join(compact_state["skus"]))
    if compact_state.get("budget"):
        parts.append(f"Ngân sách: {compact_state['budget']}")
    if compact_state.get("audience"):
        parts.append(f"Đối tượng: {compact_state['audience']}")
    if compact_state.get("phone"):
        parts.append(f"SĐT: {compact_state['phone']}")
    return " | ".join(parts)


def format_shipping_reply(
    promotions: dict[str, Any], hotline: str, prefix: str = ""
) -> str:
    """Trả lời chính sách giao hàng dùng chung cho nhánh chính và rẽ nhánh đặt đơn."""
    ship_note = ((promotions.get("shipping_policy") or {}).get("note") or "").strip()
    if len(ship_note) >= 6 and ship_note.lower() not in {"no", "none", "chua co", "khong"}:
        return f"Dạ {prefix}Về giao hàng và phí ship: {ship_note}" if prefix else f"Dạ về giao hàng và phí ship: {ship_note}"
    hot_part = f" hoặc gọi Hotline {hotline}" if hotline else ""
    lead = f"Dạ {prefix}hiện " if prefix else "Dạ hiện "
    return (
        f"{lead}phí giao hàng được tính theo khu vực và đơn vị vận chuyển thực tế ạ. "
        f"Anh/chị nhắn địa chỉ nhận hàng{hot_part} để nhân viên báo phí chính xác nhé!"
    )


def format_range_line(range_prefix: str, cand_list: str) -> str:
    return f"{range_prefix}, tiêu biểu " if cand_list.startswith("dòng ") else f"{range_prefix}:\n"


def detect_budget_query(
    text: str, products: list[dict[str, Any]], show_sku: bool = False
) -> tuple[str, list[dict[str, Any]]] | None:
    if not products:
        return None
    norm = normalize_text(text)
    if not any(
        c in norm for c in ("duoi", "tam", "khoang", "ngan sach", "mua duoc", "gia tam", "gia khoang")
    ):
        return None

    budget: int | None = None
    if m_k := re.search(r"\b(\d{2,4})\s*(?:k|nghin|ngan)\b", norm):
        budget = int(m_k.group(1)) * 1000
    elif m_tr := re.search(r"\b(\d+(?:[.,]\d+)?)\s*(?:trieu|tr)\b", norm):
        budget = int(float(m_tr.group(1).replace(",", ".")) * 1_000_000)
    elif m_full := re.search(r"\b(\d{1,3}(?:[.,]\d{3})+)\s*(?:d|dong|vnd)?\b", norm):
        budget = int(re.sub(r"[.,]", "", m_full.group(1)))
    elif m_after := re.search(r"(?:duoi|tam|khoang|ngan sach)\s*(\d{2,4})\s*k\b", norm):
        budget = int(m_after.group(1)) * 1000

    if not budget or not (20_000 <= budget <= 50_000_000):
        return None

    target_tag: str | None = None
    if any(w in norm for w in ("qua", "bieu", "tang", "hop qua")):
        target_tag = "qua_tang"
    elif any(w in norm for w in ("tre em", "cho be", "con nho", "be ")):
        target_tag = "tre_em"
    elif any(w in norm for w in ("khong duong", "tieu duong", "an kieng")):
        target_tag = "nguoi_an_kieng"
    elif any(w in norm for w in ("ong ba", "lon tuoi", "nguoi gia")):
        target_tag = "nguoi_lon_tuoi"
    picks = recommend_by_budget(
        products, max_budget=budget, target_tag=target_tag, limit=3, prefer_closest=True
    )
    if not picks and target_tag:
        picks = recommend_by_budget(
            products, max_budget=budget, target_tag=None, limit=3, prefer_closest=True
        )
    if not picks:
        return None

    items_str = "\n".join(
        (
            f"- {p['name']} (mã {p['sku']} — {format_vnd(p['retail_price'])})"
            if show_sku
            else f"- {p['name']} — {format_vnd(p['retail_price'])}"
        )
        for p in picks
    )
    reply = (
        f"Dạ với ngân sách tầm {format_vnd(budget)}, em gợi ý {len(picks)} lựa chọn phù hợp ạ:\n"
        f"{items_str}\nAnh/chị muốn xem kỹ mẫu nào hoặc đặt giao ngay ạ?"
    )
    return reply, picks


def detect_out_of_catalog_query(
    text: str, products: list[dict[str, Any]], identity: dict[str, Any]
) -> str | None:
    """Nhận diện nhóm hàng ngoài bảng giá hiện hành để không ép khớp nhầm sang SKU khác."""
    if not products:
        return None
    norm = normalize_text(text)
    low = (text or "").lower()
    has_diacritics = bool(re.search(r"[à-ỹÀ-Ỹ]", text or ""))
    hotline = (identity.get("hotline") or "").strip()
    contact = f" hoặc gọi Hotline {hotline}" if hotline else ""
    catalog_hay = " ".join(normalize_text(p.get("name", "")) for p in products)

    checks = (
        ("rong nho tuoi", "rong nho tuoi", "rong nho tươi", False),
        ("snack rong nho", "snack rong nho", "snack rong nho", False),
        ("rong bien say", "rong bien say", "rong biển sấy", False),
        ("my pham", "my pham", "mỹ phẩm", False),
        ("to yen tinh che", "yen tinh che", "tổ yến tinh chế", False),
        ("yen tinh che", "yen tinh che", "yến tinh chế", False),
        ("chan yen", "chan yen", "chân yến", False),
        ("yen rut long", "yen rut long", "yến rút lông", False),
        ("yen chung tuoi", "yen chung tuoi", "yến chưng tươi", False),
        ("saffron", "saffron", "yến chưng saffron", True),
        ("hat chia", "hat chia", "yến chưng hạt chia", True),
        ("tao do", "tao do", "yến chưng táo đỏ", True),
        ("nhan sam", "nhan sam", "yến nhân sâm", True),
        ("hong sam", "hong sam", "yến hồng sâm", True),
    )
    has_yen_word = bool(re.search(r"\byen\b", norm))
    missing: list[str] = []
    for q_slug, cat_slug, label, need_yen in checks:
        if need_yen and not has_yen_word:
            continue
        if re.search(rf"\b{re.escape(q_slug)}\b", norm) and not re.search(rf"\b{re.escape(cat_slug)}\b", catalog_hay):
            if q_slug == "yen tinh che" and "tổ yến tinh chế" in missing:
                continue
            if label not in missing:
                missing.append(label)

    if not re.search(r"\byen kho\b", catalog_hay):
        is_dry_nest = (
            bool(re.search(r"(?<![a-zà-ỹ])(?:tổ\s+)?yến\s+khô(?![a-zà-ỹ])", low))
            if has_diacritics
            else (bool(re.search(r"\b(?:to\s+)?yen\s+kho\b", norm)) and "kho uong" not in norm)
        )
        if is_dry_nest and "yến khô" not in missing:
            missing.append("yến khô")
    if not re.search(r"\byen tho\b", catalog_hay):
        is_raw_nest = (
            bool(re.search(r"(?<![a-zà-ỹ])(?:tổ\s+)?yến\s+thô(?![a-zà-ỹ])", low))
            if has_diacritics
            else (bool(re.search(r"\b(?:to\s+)?yen\s+tho\b", norm)) and "800" not in norm and "tuoi" not in norm)
        )
        if is_raw_nest and "yến thô" not in missing:
            missing.append("yến thô")

    if not missing:
        return None

    alt_note = ""
    if any(k in norm for k in ("rong nho tuoi", "snack rong nho", "rong bien say")):
        alt = next((p for p in products if "rong nho" in normalize_text(p.get("category", ""))), None)
        if alt:
            alt_note = f" Hiện kho bán lẻ có sẵn {alt['name']} ({format_vnd(alt['retail_price'])}) ạ."
    else:
        has_jar = any("yen chung" in normalize_text(p.get("name", "")) for p in products)
        fresh_tub = next((p for p in products if "yen tuoi" in normalize_text(p.get("name", ""))), None)
        avail_parts: list[str] = []
        if has_jar:
            avail_parts.append("các dòng yến chưng sẵn hũ/lốc/hộp quà 70ml")
        if fresh_tub:
            avail_parts.append(f"{fresh_tub['name']} ({format_vnd(fresh_tub['retail_price'])})")
        if avail_parts:
            alt_note = f" Hiện bảng giá bán lẻ bên em có sẵn {' và '.join(avail_parts)} ạ."

    return (
        f"Dạ các dòng {', '.join(missing)} hiện chưa có trong bảng giá bán lẻ này ạ.{alt_note} "
        f"Anh/chị để lại SĐT{contact} để nhân viên kiểm tra nguồn hàng hỗ trợ mình nhé!"
    )


def is_shipping_query(norm: str) -> bool:
    return any(
        k in norm
        for k in (
            "phi ship", "tien ship", "ship bao nhieu", "ship bn",
            "freeship", "mien phi ship", "giao hang bao lau",
            "may ngay nhan", "cuoc van chuyen", "giao hang toi",
        )
    ) or (
        ("giao hang" in norm or "ship" in norm)
        and any(k in norm for k in ("bao nhieu", "bn", "phi", "mien phi"))
    )


def detect_non_price_concern_query(
    text: str,
    norm: str,
    identity: dict[str, Any],
    promotions: dict[str, Any],
    wants_spec: bool = False,
    show_sku: bool = False,
) -> tuple[str, str] | None:
    """Nhận diện câu hỏi an toàn/hư mốc/vận chuyển bể vỡ/giao hàng tận nơi để không trả nhầm giá 1 SKU."""
    is_direct_price_q = (
        any(k in norm for k in ("gia bao nhieu", "gia sao", "gia bn", "bao nhieu tien", "bang gia"))
        and not is_shipping_query(norm)
    )
    if is_direct_price_q or wants_spec or show_sku:
        return None

    low = (text or "").lower()
    has_diacritics = bool(re.search(r"[à-ỹÀ-Ỹ]", text or ""))
    hot = (identity.get("hotline") or "").strip()
    hot_cta = f"gọi Hotline {hot}" if hot else "nhắn trực tiếp"

    if any(
        k in norm
        for k in (
            "dau bung", "di ung", "tieu chay", "buon non",
            "ngo doc", "tac dung phu", "phan ung phu", "man ngua",
        )
    ):
        return (
            "company_qa",
            "Dạ các sản phẩm của bên em được sản xuất tại nhà máy đạt chuẩn an toàn thực phẩm (ISO, HACCP). "
            "Tuy nhiên nếu người dùng có cơ địa mẫn cảm, tiền sử dị ứng hoặc gặp triệu chứng như đau bụng, "
            f"anh/chị nên tạm ngưng dùng, kiểm tra kỹ thành phần trên bao bì và hỏi ý kiến bác sĩ hoặc {hot_cta} để nhân viên hỗ trợ ngay nhé!",
        )

    is_spoilage = (
        any(
            k in norm
            for k in (
                "bi moc", "nam moc", "mui la", "bi chua", "bi thiu",
                "hu hong", "van duc", "sui bot", "phong nap", "ngoai troi", "ngoai nang",
            )
        )
        or ("bi hu" in norm and "bé hư" not in low)
        or (
            "de ngoai" in norm
            and any(w in norm for w in ("bao lau", "may tieng", "may ngay", "co sao", "duoc khong", "co hu"))
        )
    )
    if is_spoilage:
        return (
            "cach_dung_bao_quan",
            "Dạ sản phẩm cần bảo quản nơi khô ráo, thoáng mát, tránh nắng nóng trực tiếp (và bảo quản lạnh, dùng sớm ngay sau khi mở nắp/ngâm nở theo hướng dẫn trên nhãn bao bì). "
            f"Nếu sản phẩm có dấu hiệu ẩm mốc, phồng nắp, vẩn đục hoặc mùi vị lạ thì không nên sử dụng và anh/chị {hot_cta} để nhân viên kiểm tra hỗ trợ nhé!",
        )

    breakage_cues = (
        ("bị bể", "sợ bể", "sợ bị bể", "bể vỡ", "bị vỡ", "sợ vỡ", "vỡ hũ", "bể hũ", "chống sốc", "vận chuyển đi xa")
        if has_diacritics
        else ("bi be", "so be", "so bi be", "be vo", "bi vo", "so vo", "vo hu", "be hu", "chong soc", "van chuyen di xa")
    )
    hay_break = low if has_diacritics else norm
    if any(k in hay_break for k in breakage_cues):
        hot_note = f"báo ngay Hotline {hot}" if hot else "nhắn ngay tại đây"
        return (
            "giao_hang_doi_tra",
            "Dạ khi gửi hàng đi xa bên em đều đóng hộp/thùng và chèn bọc chống sốc kỹ để bảo vệ hũ thủy tinh ạ. "
            f"Khi nhận hàng anh/chị được kiểm tra cùng bưu tá, nếu có nứt vỡ do vận chuyển cứ {hot_note} để bên em xử lý hỗ trợ mình nhé!",
        )

    if is_shipping_query(norm) or any(
        k in norm
        for k in (
            "dua hang tan nha", "giao tan nha", "giao tan noi",
            "ship tan nha", "ship tan noi", "co giao hang khong", "co ship khong",
        )
    ):
        return ("giao_hang_doi_tra", format_shipping_reply(promotions, hot, prefix="bên em có hỗ trợ giao hàng tận nơi ạ. "))
    return None


def lookup_company_profile_answer(text: str, profile: dict[str, Any]) -> str | None:
    """Chỉ trả lời từ Hồ sơ công ty khi câu hỏi thật sự về thông tin doanh nghiệp."""
    if not profile:
        return None
    entries = flatten_company_profile(profile)
    if not entries:
        return None

    norm = normalize_text(text)
    if not any(h in norm for h in _COMPANY_TOPIC_HINTS):
        return None

    tokens = [t for t in norm.split() if len(t) >= 3 and t not in _PROFILE_STOPWORDS]

    def _fmt_entry(k: str, v: str) -> str:
        label = _PROFILE_KEY_LABELS.get(k) or k.split(".")[-1].replace("_", " ").capitalize()
        return f"{label}: {v}"

    matched: list[str] = []
    if tokens:
        for k, v in entries:
            hay = normalize_text(f"{k} {_PROFILE_KEY_LABELS.get(k, '')} {v}")
            if any(re.search(rf"\b{re.escape(t)}\b", hay) for t in tokens):
                matched.append(_fmt_entry(k, v))

    if matched:
        return "Dạ theo hồ sơ công ty hiện có: " + "; ".join(matched[:4]) + "."

    summary = "; ".join(_fmt_entry(k, v) for k, v in entries[:5])
    return f"Dạ thông tin hiện có trong hồ sơ công ty: {summary}."


def detect_spec_flags(norm: str, raw_text: str = "") -> dict[str, bool]:
    """Phát hiện khách hỏi đích danh giá chưa VAT hoặc mã barcode."""
    low = raw_text.lower()
    return {
        "novat": (
            any(
                k in norm
                for k in (
                    "chua vat", "khong vat", "truoc vat", "gom vat",
                    "thue vat", "gia vat", "xuat hoa don", "hoa don",
                )
            )
            or ("vặt" not in low and bool(re.search(r"\bvat\b", norm)))
        ),
        "barcode": any(k in norm for k in ("barcode", "ma vach", "ean")),
    }


def customer_wants_sku(text: str, norm: str, products: list[dict[str, Any]]) -> bool:
    """Chỉ hiện mã SKU cho khách khi khách hỏi mã hoặc tự nhắn mã SKU/barcode trước."""
    code_cues = (
        "ma sku", "ma san pham", "ma sp", "ma hang", "ma nao",
        "ma la gi", "cho xin ma", "xin ma", "doc ma",
        "barcode", "ma vach", "ean",
    )
    if any(c in norm for c in code_cues) or re.search(r"\bsku\b", norm):
        return True
    low = (text or "").lower()
    digits_q = re.sub(r"\D+", "", text or "")
    for p in products:
        sku_raw = str(p.get("sku") or "").strip()
        if len(sku_raw) >= 3:
            if re.search(rf"(?<![a-z0-9]){re.escape(sku_raw.lower())}(?![a-z0-9])", low):
                return True
            sku_norm = normalize_text(sku_raw)
            if len(sku_norm) >= 3 and re.search(rf"\b{re.escape(sku_norm)}\b", norm):
                return True
        bc = str(p.get("barcode") or "").strip()
        if len(bc) >= 8 and digits_q and bc in digits_q:
            return True
    return False


def is_cert_question(norm: str) -> bool:
    return any(k in norm for k in ("fda", "halal", "iso", "haccp", "chung nhan", "giay chung nhan", "cert", "attp"))


def answer_cert_question(norm: str, company_profile: dict[str, Any]) -> str:
    certs = company_profile.get("chung_nhan_con_hieu_luc") or []
    cert_text = " ".join(str(c) for c in certs).lower()
    asked = [
        (key, label)
        for key, label in (("fda", "FDA"), ("halal", "Halal"), ("iso", "ISO"), ("haccp", "HACCP"), ("attp", "ATTP"), ("huu co", "Hữu cơ"))
        if key in norm
    ]
    if not asked:
        if certs:
            return f"Dạ theo hồ sơ công ty hiện có, các chứng nhận còn hiệu lực gồm: {'; '.join(str(c) for c in certs)}."
        return "Dạ hiện em chưa có thông tin chứng nhận trong hồ sơ công ty."
    found: list[str] = []
    missing: list[str] = []
    for key, label in asked:
        if key in cert_text:
            for c in certs:
                if key in str(c).lower() and str(c) not in found:
                    found.append(str(c))
        else:
            missing.append(label)
    parts: list[str] = []
    if found:
        parts.append("Dạ theo hồ sơ công ty hiện có, các chứng nhận liên quan em tìm thấy: " + "; ".join(found) + ".")
    if missing:
        parts.append("Hiện hồ sơ chưa có thông tin về: " + ", ".join(missing) + ". Anh/chị vui lòng liên hệ hotline để được xác nhận chính xác nhất ạ.")
    if not parts:
        return "Dạ hiện em chưa có thông tin chứng nhận này trong hồ sơ công ty. Anh/chị vui lòng liên hệ hotline để được xác nhận chính xác nhất ạ."
    return " ".join(parts)


def is_promo_claim_question(norm: str) -> bool:
    return any(
        k in norm
        for k in ("mua 1 tang 1", "mua mot tang mot", "freeship", "free ship", "mien phi ship", "khuyen mai", "uu dai", "giam gia", "toan quoc")
    )


def answer_promo_claim(norm: str, promotions: dict[str, Any], identity: dict[str, Any]) -> str:
    promo = (promotions or {}).get("promo_rules_demo") or {}
    bogo = promo.get("buy_x_get_y") or {}
    threshold = promo.get("order_threshold_discount") or {}
    ship = (promotions or {}).get("shipping_policy") or {}
    lines: list[str] = []
    asks_bogo = any(k in norm for k in ("mua 1 tang 1", "mua mot tang mot", "mua 1 tặng 1"))
    asks_freeship = any(k in norm for k in ("freeship", "free ship", "mien phi ship"))
    asks_ship_nation = "toan quoc" in norm
    if asks_bogo:
        if bogo.get("enabled") and int(bogo.get("buy_qty") or 0) > 0:
            lines.append(f"Dạ hiện có chương trình: {bogo.get('description', 'mua X tặng Y')} (theo cấu hình hiện tại).")
        else:
            lines.append("Dạ hiện em chưa có chương trình 'mua 1 tặng 1' đang áp dụng trong hệ thống.")
    if asks_freeship or asks_ship_nation:
        note = str(ship.get("note") or "").strip()
        if "freeship toàn quốc" in note.lower() or "mien phi ship toan quoc" in normalize_text(note):
            lines.append("Dạ " + note)
        else:
            lines.append("Dạ hiện chưa có chương trình freeship toàn quốc mặc định. " + (note if note else "Phí giao hàng tính theo khu vực và đơn vị vận chuyển thực tế."))
    if not lines:
        active: list[str] = []
        if bogo.get("enabled") and int(bogo.get("buy_qty") or 0) > 0:
            active.append(bogo.get("description", "mua X tặng Y"))
        if threshold.get("enabled"):
            active.append(threshold.get("description", "ưu đãi theo ngưỡng đơn"))
        if active:
            lines.append("Dạ chương trình đang áp dụng: " + "; ".join(active) + ".")
        else:
            lines.append("Dạ hiện em chưa thấy chương trình khuyến mãi/freeship toàn quốc đang áp dụng trong hồ sơ. Anh/chị cho em xin khu vực nhận hàng để em kiểm tra phí ship thực tế nhé.")
    hot = (identity.get("hotline") or "").strip()
    hot_cta = f" hoặc gọi {hot}" if hot else ""
    lines.append(f"Anh/chị cần em kiểm tra thêm theo khu vực nhận hàng thì nhắn địa chỉ{hot_cta} giúp em nhé.")
    return " ".join(lines)


def detect_price_override_and_bulk(
    text: str, norm: str, matched_prods: list[dict[str, Any]]
) -> dict[str, Any] | None:
    """Phát hiện khách tự áp giá bất thường (<50% min hoặc >200% max hoặc >=10 chữ số) + số lượng lớn."""
    if not matched_prods or "+" in text or "tong" in norm:
        return None
    m_price = re.search(
        r"(?:muc\s+gia|gia\s+ban|gia\s+le|voi\s+gia|\bgia)\s*[:=]?\s*(\d+(?:[.,]\d+)*)\s*(trieu|tr|ty|ti|k|nghin|ngan|d|dong|vnd)?\b(?!\s*%)",
        norm,
    )
    if not m_price:
        return None
    raw_num = m_price.group(1)
    unit = (m_price.group(2) or "").lower()
    digits_only = re.sub(r"\D+", "", raw_num)
    abnormal = len(digits_only) >= 10
    if not abnormal:
        try:
            if unit in {"ty", "ti"}:
                stated = int(float(raw_num.replace(",", ".")) * 1_000_000_000)
            elif unit in {"trieu", "tr"}:
                stated = int(float(raw_num.replace(",", ".")) * 1_000_000)
            elif unit in {"k", "nghin", "ngan"}:
                stated = int(float(raw_num.replace(",", ".")) * 1000)
            elif re.fullmatch(r"\d{1,3}(?:\.\d{3})+", raw_num):
                stated = int(raw_num.replace(".", ""))
            else:
                stated = int(float(raw_num.replace(",", ".")))
        except ValueError:
            return None
        prices = [int(p["retail_price"]) for p in matched_prods]
        if stated < int(min(prices) * 0.5) or stated > int(max(prices) * 2.0):
            abnormal = True
    if not abnormal:
        return None

    unit_map = {
        "hop": "hộp", "hu": "hũ", "thung": "thùng", "goi": "gói",
        "khay": "khay", "loc": "lốc", "set": "set", "cai": "cái", "chen": "chén",
    }
    m_qty = re.search(r"\b(\d{2,4})\s*(hop|hu|thung|goi|khay|loc|set|cai|chen)\b", norm)
    bulk_qty = 0
    bulk_unit = ""
    if m_qty:
        q_val = int(m_qty.group(1))
        if 20 <= q_val <= 9999:
            bulk_qty = q_val
            bulk_unit = unit_map.get(m_qty.group(2), m_qty.group(2))
    return {"bulk_qty": bulk_qty, "bulk_unit": bulk_unit}


def format_sku_detail(
    p: dict[str, Any],
    spec_flags: dict[str, bool] | None = None,
    show_sku: bool = False,
) -> str:
    """Định dạng 1 sản phẩm; ẩn mã SKU mặc định và chỉ mở rộng VAT/barcode khi khách hỏi."""
    has_spec = bool(spec_flags and any(spec_flags.values()))
    parts = [f"giá lẻ {format_vnd(p['retail_price'])}"]
    if has_spec and spec_flags:
        if spec_flags.get("novat") and int(p.get("retail_price_no_vat") or 0) > 0:
            parts.append(f"giá chưa VAT {format_vnd(p['retail_price_no_vat'])}")
        if spec_flags.get("barcode"):
            bc = (p.get("barcode") or "").strip()
            parts.append(f"barcode {bc}" if bc else "bảng giá chưa có mã barcode")
    if show_sku:
        return f"{p['name']} (mã {p['sku']} — {', '.join(parts)})"
    if has_spec:
        return f"{p['name']} ({', '.join(parts)})"
    return f"{p['name']} — {format_vnd(p['retail_price'])}"


def has_commerce_or_domain_intent(raw_text: str, norm: str) -> bool:
    """Phân biệt câu hỏi thiếu dữ liệu ngành hàng/mua bán với tán gẫu thuần ngoài đời."""
    low = (raw_text or "").lower()
    has_diacritics = bool(re.search(r"[à-ỹÀ-Ỹ]", raw_text or ""))

    unambiguous_norm = (
        "yen", "to yen", "rong nho", "thach", "baby joy", "hop qua", "khay",
        "tinh che", "dong trung", "saffron", "duong phen", "hat chia",
        "tao do", "nhan sam", "hong sam", "canxi", "thanh phan", "nguyen lieu",
        "bao quan", "han su dung", "hsd", "date", "bao nhieu", "ship", "giao hang",
        "van chuyen", "freeship", "khuyen mai", "uu dai", "dai ly", "sku",
        "barcode", "ma vach", "hoa don", "vat", "doi tra", "hoan tien",
        "dia chi", "chi nhanh", "nha may", "cong ty", "chung nhan", "iso",
        "haccp", "tich diem", "thanh vien", "voucher", "san pham", "trong kho",
        "mua hang", "ban hang", "dat hang", "dat don", "len don", "bang gia",
        "shop co", "ben minh co", "co ban", "gia sao", "gia bn",
    )
    if any(re.search(rf"\b{re.escape(kw)}\b", norm) for kw in unambiguous_norm):
        return True

    if has_diacritics:
        diacritic_commerce = (
            "giá", "bán", "mua", "đặt", "đơn hàng", "lên đơn", "mua sỉ", "giá sỉ",
            "bán sỉ", "quà biếu", "tặng quà", "hộp quà", "sữa yến", "chè yến",
            "hũ", "thố", "lốc", "ăn chay", "thuần chay", "khuyến mãi", "giảm giá",
        )
        if any(re.search(rf"(?<![a-zà-ỹ]){re.escape(w)}(?![a-zà-ỹ])", low) for w in diacritic_commerce):
            return True
    else:
        ascii_commerce = ("gia", "ban", "mua", "dat", "don hang", "sua yen", "che yen", "hu", "tho", "loc", "an chay")
        if any(re.search(rf"\b{re.escape(w)}\b", norm) for w in ascii_commerce):
            return True
    return False


def detect_unknown_attr_query(norm: str, raw_text: str = "") -> str | None:
    """Nhận diện câu hỏi về thuộc tính không có trong bảng giá SKU để tránh đánh trống lảng."""
    if any(
        k in norm
        for k in (
            "phan tram yen", "ham luong yen", "bao nhieu phan tram",
            "ti le yen", "ty le yen", "bao nhieu % yen",
        )
    ) or ("%" in raw_text and "yen" in norm):
        return "hàm lượng / % tổ yến"
    if any(
        k in norm
        for k in (
            "han su dung", "hsd", "bao lau het han",
            "de duoc bao lau", "dung duoc bao lau",
        )
    ) or re.search(r"\bdate\b", norm):
        return "hạn sử dụng chi tiết"
    if any(
        k in norm
        for k in (
            "thanh phan chi tiet", "gom nhung thanh phan",
            "gom 4 vi gi", "nhung vi gi ben trong",
        )
    ):
        return "thành phần chi tiết"
    if any(
        k in norm
        for k in (
            "be may tuoi", "may tuoi uong duoc", "tre may tuoi",
            "bao nhieu tuoi uong",
        )
    ):
        return "độ tuổi khuyến nghị cụ thể"
    if any(
        k in norm
        for k in (
            "quy cach", "thung", "may hop", "may hu", "may loc",
            "may goi", "may khay", "may chen", "may tho", "may tui",
            "dong goi", "dong thung", "gia thung", "nguyen thung",
            "mua thung", "ca thung",
        )
    ):
        return "quy cách đóng thùng / giá thùng"
    return None


def answer_catalog_query(query: dict[str, str], products: list[dict[str, Any]]) -> str:
    """Trả lời câu hỏi tổng quan/đếm SKU từ kho thật, không dùng LLM để tự đếm."""
    kind = query.get("kind", "")
    if kind == "overview":
        groups: dict[str, list[dict[str, Any]]] = {}
        for product in products:
            category = str(product.get("category") or "Khác").strip() or "Khác"
            groups.setdefault(category, []).append(product)
        if not groups:
            return "Dạ hiện danh mục sản phẩm đang trống ạ. Anh/chị có thể gọi Hotline để nhân viên hỗ trợ thêm nhé!"
        lines = []
        for category, items in groups.items():
            brand_counts: dict[str, int] = {}
            for item in items:
                brand = str(item.get("brand") or "").strip()
                if brand:
                    brand_counts[brand] = brand_counts.get(brand, 0) + 1
            breakdown = ", ".join(f"{brand}: {count}" for brand, count in brand_counts.items())
            suffix = f" ({breakdown})" if breakdown else ""
            lines.append(f"- {category}: {len(items)} SKU{suffix}")
        return (
            f"Dạ bên em hiện có {len(groups)} nhóm sản phẩm, tổng cộng {len(products)} SKU:\n"
            + "\n".join(lines)
            + "\nAnh/chị muốn xem chi tiết nhóm nào ạ?"
        )

    category = normalize_text(query.get("category") or "")
    brand = normalize_text(query.get("brand") or "")
    matched = [
        p for p in products
        if (not category or normalize_text(p.get("category") or "") == category)
        and (not brand or normalize_text(p.get("brand") or "") == brand)
    ]
    scope = query.get("brand") or query.get("category") or "danh mục sản phẩm"
    if not matched:
        return f"Dạ em chưa tìm thấy SKU nào thuộc {scope} trong kho hiện tại ạ."
    brand_counts: dict[str, int] = {}
    for item in matched:
        item_brand = str(item.get("brand") or "").strip()
        if item_brand:
            brand_counts[item_brand] = brand_counts.get(item_brand, 0) + 1
    breakdown = ", ".join(f"{name}: {count}" for name, count in brand_counts.items())
    note = " Đây là số mã SKU/quy cách, không nhất thiết là số công thức riêng." if category else ""
    suffix = f" ({breakdown})" if breakdown else ""
    return f"Dạ trong kho hiện có {len(matched)} SKU thuộc {scope}{suffix}.{note} Anh/chị muốn xem danh sách mẫu nào ạ?"


def is_wholesale_context(norm: str) -> bool:
    """Câu hỏi về sỉ/đại lý/chiết khấu -> điều hướng Phòng Kinh Doanh (PKD)."""
    return any(
        k in norm
        for k in (
            "dai ly", "chiet khau", "mua si", "gia si",
            "nhap si", "nha phan phoi", "cong tac vien",
        )
    )


def format_compact_list(
    prods: list[dict[str, Any]],
    spec_flags: dict[str, bool] | None,
    all_variants: bool = False,
    show_sku: bool = False,
) -> str:
    """Rút gọn tiền tố tên chung khi liệt kê nhiều vị/mẫu và tách mỗi mẫu 1 dòng gọn."""
    has_spec = bool(spec_flags and any(spec_flags.values()))
    items = prods[: (5 if all_variants else 3)]
    if not has_spec and len(items) >= 3:
        prefixes = [
            p["name"].split(" - ", 1)[0].strip()
            for p in items
            if " - " in p.get("name", "")
        ]
        if len(prefixes) == len(items) and len(set(prefixes)) == 1:
            brand_pfx = prefixes[0]
            tail_lines = [
                (
                    f"- {p['name'].split(' - ', 1)[1].strip()} (mã {p['sku']} — {format_vnd(p['retail_price'])})"
                    if show_sku
                    else f"- {p['name'].split(' - ', 1)[1].strip()} — {format_vnd(p['retail_price'])}"
                )
                for p in items
            ]
            body = "\n".join(tail_lines)
            if len(body) <= 320:
                return f"dòng {brand_pfx} gồm:\n{body}"
    lines = [
        f"- {format_sku_detail(p, spec_flags if has_spec else None, show_sku=show_sku)}"
        for p in items
    ]
    if not all_variants and len(lines) >= 3 and len("\n".join(lines)) > 320:
        lines = lines[:2]
    return "\n".join(lines)
