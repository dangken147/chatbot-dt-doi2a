"""Các hàm thuần kiểm soát Guardrails, tra cứu hồ sơ, nén hội thoại và định dạng danh sách sản phẩm."""

from __future__ import annotations

import re
import unicodedata
from typing import Any

from app.pricing import (
    filter_products_by_unit,
    format_sku_promo_label,
    format_vnd,
    get_sku_promo,
    infer_product_unit,
    normalize_text,
)

_AUDIENCE_HINTS: list[tuple[str, tuple[str, ...]]] = [
    ("trẻ em", ("tre em", "cho be", "con nho", "cho chau", "cua chau", "chau nha", "be 4", "be 5")),
    ("kiêng đường", ("kieng duong", "khong duong", "tieu duong", "it ngot")),
    ("người lớn tuổi", ("ong ba", "nguoi gia", "lon tuoi", "bo me")),
    ("biếu tặng", ("qua tang", "bieu tang", "di bieu", "mua bieu", "qua bieu", "tang sep", "lam qua", "di tham")),
    ("ăn vặt", ("an vat", "thach rong nho", "thach mem", "thach thanh", "an thach")),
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
    "dai dien phap luat", "gio lam viec", "thoi gian lam viec", "mo cua", "dien tich",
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


COMPACT_CHARS_PER_MSG = 450


def compact_session_history(
    history: list[dict[str, str]],
    compact_state: dict[str, Any] | None,
    products: list[dict[str, Any]] | None = None,
    threshold: int = 10,
    keep_recent: int = 6,
    known_skus: list[str] | None = None,
    hotline: str = "",
) -> tuple[list[dict[str, str]], dict[str, Any], bool]:
    """Deterministic Auto-Compact (0ms, 0 token LLM): nén tin cũ thành thẻ trạng thái cố định."""
    state = dict(compact_state or {})
    if threshold <= 0 or not history:
        return history, state, False

    char_budget = threshold * COMPACT_CHARS_PER_MSG
    total_chars = sum(len(m.get("content") or "") for m in history)
    if len(history) <= threshold and total_chars <= char_budget:
        return history, state, False

    keep_n = max(2, min(keep_recent, threshold))
    if len(history) <= keep_n:
        if total_chars > char_budget and len(history) > 2:
            # Char-limit vẫn phải nén được kể cả khi keep_recent >= len(history).
            keep_n = max(2, len(history) - 2)
        else:
            return history, state, False

    evicted = list(history[:-keep_n])
    kept = list(history[-keep_n:])
    if len(kept) > 1 and kept[0].get("role") == "assistant":
        # Không để hội thoại giữ lại mở đầu bằng lượt assistant mồ côi.
        evicted.append(kept.pop(0))
    skus: list[str] = list(state.get("skus") or [])
    catalog_skus = [p["sku"].upper() for p in (products or []) if isinstance(p, dict) and p.get("sku")]

    # Giữ lại SKU đã thảo luận từ session.last_products ngay cả khi show_sku=False
    for k_sku in (known_skus or []):
        sku_u = str(k_sku or "").strip().upper()
        if sku_u:
            if sku_u in skus:
                skus.remove(sku_u)
            skus.append(sku_u)

    audiences: list[str] = [
        a.strip() for a in str(state.get("audience") or "").split(",") if a.strip()
    ]

    for msg in evicted:
        raw = msg.get("content") or ""
        norm = normalize_text(raw)
        for sku_u in catalog_skus:
            if re.search(rf"\b{re.escape(sku_u.lower())}\b", norm):
                if sku_u in skus:
                    skus.remove(sku_u)
                skus.append(sku_u)

        if msg.get("role") == "user":
            # Giữ dấu chấm/phẩy khi bỏ dấu để đọc đúng 300.000 / 1,5tr.
            budget_norm = unicodedata.normalize("NFD", raw.lower())
            budget_norm = "".join(
                ch for ch in budget_norm if unicodedata.category(ch) != "Mn"
            ).replace("đ", "d")
            # Loại bỏ đoạn nói về phí ship để tránh "phí ship tầm 30k" ghi đè ngân sách mua hàng
            budget_clean = re.sub(
                r"(?:phi\s+ship|tien\s+ship|cuoc\s+ship|giao\s+hang)\s*(?:tam|khoang|duoi)?\s*\d+(?:[.,]\d+)?\s*(?:k|nghin|ngan|d|dong|vnd)?",
                " ",
                budget_norm,
            )
            budget_prefix = r"(?:duoi|tam\s+gia|tam|khoang|ngan\s+sach|tai\s+chinh)"
            parsed_budget: int | None = None
            m_k = re.search(rf"{budget_prefix}\s*(\d{{2,4}})\s*(?:k|nghin|ngan)\b", budget_clean)
            if m_k:
                parsed_budget = int(m_k.group(1)) * 1000
            else:
                m_tr = re.search(
                    rf"{budget_prefix}\s*(\d+(?:[.,]\d{{1,2}})?)\s*(?:tr|trieu)\b",
                    budget_clean,
                )
                if m_tr:
                    parsed_budget = int(round(float(m_tr.group(1).replace(",", ".")) * 1_000_000))
                else:
                    m_vnd = re.search(
                        rf"{budget_prefix}\s*(\d{{1,3}}(?:[.,]\d{{3}})+|\d{{5,9}})\s*(?:d|dong|vnd)?\b",
                        budget_clean,
                    )
                    if m_vnd:
                        parsed_budget = int(re.sub(r"[.,]", "", m_vnd.group(1)))
            if parsed_budget is not None and parsed_budget >= 20_000:
                state["budget"] = format_vnd(parsed_budget)

            for label, hints in _AUDIENCE_HINTS:
                matched_aud = any(re.search(rf"(?<!\w){re.escape(h)}(?!\w)", norm) for h in hints)
                if not matched_aud and label == "trẻ em":
                    matched_aud = bool(re.search(r"\bbe\s+\d{1,2}\s+tuoi\b", norm))
                if matched_aud and label not in audiences:
                    audiences.append(label)

            # Loại bỏ cụm MST / mã số thuế (trên chuỗi đã bỏ dấu giữ dấu câu) trước khi quét SĐT di động Việt Nam
            hotline_digits = re.sub(r"\D+", "", hotline or "")
            if hotline_digits.startswith("84") and len(hotline_digits) == 11:
                hotline_digits = "0" + hotline_digits[2:]
            phone_src = re.sub(
                r"(?:mst|ma\s+so\s+thue|ma\s+thue|vat)\s*[:#\-]?\s*\d(?:[\s.\-]?\d){8,12}",
                " ",
                budget_norm,
                flags=re.IGNORECASE,
            )
            for m_phone in re.finditer(r"(?<!\d)((?:\+?84|0)(?:[\s.\-]?\d){9})(?!\d)", phone_src):
                digits = re.sub(r"[\s.\-+]", "", m_phone.group(1))
                if digits.startswith("84") and len(digits) == 11:
                    digits = "0" + digits[2:]
                if (
                    len(digits) == 10
                    and digits[1] in {"3", "5", "7", "8", "9"}
                    and (not hotline_digits or digits != hotline_digits)
                ):
                    state["phone"] = digits

            # Trích tên người nhận nếu khách chủ động giới thiệu rõ ràng trước khi vào luồng đặt đơn
            m_name = re.search(
                r"(?<!\w)(?:tên\s+(?:anh|chị|mình|tôi)\s+là|người\s+nhận\s+là|người\s+nhận\s*[:\-]|(?:anh|chị|mình|tôi)\s+tên(?:\s+là)?)\s*[:\-]?\s*([A-Za-zÀ-ỹ][A-Za-zÀ-ỹ\s]{1,42})",
                raw,
                flags=re.IGNORECASE,
            )
            if m_name and "?" not in raw[m_name.start() : m_name.end() + 2]:
                cand_name = re.split(
                    r"[,.;!?\n|\[\]<>]|\b(?:sđt|sdt|điện\s*thoại|địa\s*chỉ|ở|nhà|giao|muốn|cần|hỏi|đặt|mua|cho|có|nhé|nha|ạ)\b",
                    m_name.group(1),
                    maxsplit=1,
                    flags=re.IGNORECASE,
                )[0].strip()
                cand_name = re.sub(r"\s+", " ", cand_name)
                cand_norm = normalize_text(cand_name)
                cand_words = cand_norm.split()
                if (
                    2 <= len(cand_name) <= 40
                    and 1 <= len(cand_words) <= 5
                    and not re.search(r"\d", cand_name)
                    and cand_norm not in {"anh", "chi", "em", "minh", "toi", "khach", "ban", "la", "quy khach"}
                    and not re.search(
                        r"\b(?:gi|nao|sao|khong|ko|kh|duoc|kiem|hang|san\s+pham|shop|gia|the)\b",
                        cand_norm,
                    )
                ):
                    state["customer_name"] = cand_name

            # Trích địa chỉ giao hàng nếu khách nêu rõ (dừng ở dấu chấm câu để không hỏng khi kèm câu hỏi phía sau)
            m_addr = re.search(
                r"(?<!\w)(?:địa\s*chỉ(?:\s+giao(?:\s+hàng)?)?|giao\s+(?:về|tới|đến)|nhà\s+(?:anh|chị|em|mình|tôi)\s+ở)\s*[:\-]?\s*([^\n.!?]{8,160})",
                raw,
                flags=re.IGNORECASE,
            )
            if m_addr:
                tail_char = raw[m_addr.end() : m_addr.end() + 1]
                cand_addr = re.split(
                    r"[!?\n|\[\]<>]|\b(?:sđt|sdt|điện\s*thoại|nhé|ạ)\b|\bnha\s*$",
                    m_addr.group(1),
                    maxsplit=1,
                    flags=re.IGNORECASE,
                )[0].strip(" ,.;:-")
                cand_addr = re.sub(r"\s+", " ", cand_addr)[:160]
                addr_norm = normalize_text(cand_addr)
                if (
                    tail_char != "?"
                    and len(cand_addr) >= 8
                    and not re.search(
                        r"\b(?:shop|ben\s+em|cong\s+ty|o\s+dau|bao\s+nhieu|gia\s+sao|phi\s+ship|khong|ko|kh|may\s+ngay|bao\s+lau|duoc\s+khong|co\s+lau|co\s+can|tan\s+nha|co\s+giao|co\s+ship)\b",
                        addr_norm,
                    )
                ):
                    state["address"] = cand_addr

    if audiences:
        state["audience"] = ", ".join(audiences)
    if skus:
        state["skus"] = skus[-3:]
    state["compacted_count"] = int(state.get("compacted_count") or 0) + len(evicted)
    return kept, state, True


def format_compact_summary(
    compact_state: dict[str, Any] | None, *, include_phone: bool = True
) -> str:
    """Định dạng thẻ nén thành 1 dòng gọn (~40 token) cho Model 4B và giao diện Tab 5.

    `include_phone=False` dùng khi nhúng vào prompt LLM: SĐT chỉ hiển thị ở UI quản trị,
    tránh verifier coi số điện thoại trong summary là số bịa.
    """
    if not compact_state or not compact_state.get("compacted_count"):
        return ""
    parts = [f"Đã nén {compact_state['compacted_count']} tin cũ"]
    if compact_state.get("skus"):
        parts.append("SKU quan tâm: " + ", ".join(compact_state["skus"]))
    if compact_state.get("budget"):
        parts.append(f"Ngân sách: {compact_state['budget']}")
    if compact_state.get("audience"):
        parts.append(f"Đối tượng: {compact_state['audience']}")
    if include_phone and compact_state.get("phone"):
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


def is_shipping_query(norm: str) -> bool:
    return any(
        k in norm
        for k in (
            "phi ship", "tien ship", "ship bao nhieu", "ship bn",
            "ship ve", "freeship", "mien phi ship", "giao hang bao lau",
            "may ngay nhan", "may ngay toi", "cuoc van chuyen", "cuoc gui",
            "cuoc ship", "phi van chuyen", "gui di tinh", "giao hang toi",
        )
    ) or (
        ("giao hang" in norm or "ship" in norm or "gui tinh" in norm)
        and any(k in norm for k in ("bao nhieu", "bn", "phi", "cuoc", "mien phi", "may ngay", "bao lau"))
    )


def detect_non_price_concern_query(
    text: str,
    norm: str,
    identity: dict[str, Any],
    promotions: dict[str, Any],
    wants_spec: bool = False,
    show_sku: bool = False,
    kiem_hang_enabled: bool = False,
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
            "dau bung", "dau dau", "nhuc dau", "chong mat", "di ung",
            "tieu chay", "buon non", "ngo doc", "tac dung phu", "phan ung phu", "man ngua",
        )
    ):
        return (
            "company_qa",
            "Dạ các sản phẩm bên em đều sản xuất tại nhà máy đạt chuẩn an toàn thực phẩm (ISO, HACCP).\n"
            "Nếu người dùng có cơ địa mẫn cảm, tiền sử dị ứng hoặc gặp triệu chứng như đau bụng, "
            f"anh/chị tạm ngưng dùng, xem kỹ thành phần trên bao bì và hỏi ý kiến bác sĩ hoặc {hot_cta} để nhân viên hỗ trợ ngay nhé!",
        )

    is_spoilage = (
        (
            any(
                k in norm
                for k in (
                    "bi moc", "nam moc", "mui la", "bi chua", "bi thiu",
                    "van duc", "sui bot", "phong nap", "ngoai troi", "ngoai nang",
                )
            )
            or (
                "hu hong" in norm
                and not any(s in norm for s in ("van chuyen", "giao hang", "ship", "buu ta", "don vi van chuyen"))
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
            "Dạ sản phẩm cần bảo quản nơi khô ráo, thoáng mát, tránh nắng trực tiếp (và giữ lạnh, dùng sớm sau khi mở nắp/ngâm nở theo hướng dẫn trên bao bì).\n"
            f"Nếu thấy dấu hiệu ẩm mốc, phồng nắp, vẩn đục hoặc mùi vị lạ thì không nên sử dụng và anh/chị {hot_cta} để nhân viên kiểm tra hỗ trợ ngay nhé!",
        )

    is_active_breakage_complaint = bool(
        re.search(
            r"\b(?:hang\s+giao|giao\s+(?:den|toi|hang)|nhan\s+(?:hang|duoc)|mo\s+(?:ra|hop))\b"
            r".*\b(?:bi\s+(?:vo|be|hong|hu|mop)|nut)\b"
            r"|\b(?:bi\s+(?:vo|be|hong|hu)\s+roi)\b",
            norm,
        )
    )
    breakage_cues = (
        ("bị bể", "sợ bể", "sợ bị bể", "bể vỡ", "bị vỡ", "sợ vỡ", "vỡ hũ", "bể hũ", "chống sốc", "vận chuyển đi xa")
        if has_diacritics
        else ("bi be", "so be", "so bi be", "be vo", "bi vo", "so vo", "vo hu", "be hu", "chong soc", "van chuyen di xa")
    )
    hay_break = low if has_diacritics else norm
    if not is_active_breakage_complaint and any(k in hay_break for k in breakage_cues):
        hot_note = f"báo ngay Hotline {hot}" if hot else "nhắn ngay tại đây"
        asks_breakage_policy = bool(
            re.search(r"\b(?:chinh sach|doi tra|xu ly|mat phi|den bu|hoan|trach nhiem)\b", norm)
        )
        if asks_breakage_policy:
            return (
                "giao_hang_doi_tra",
                "Dạ với trường hợp hàng bị bể vỡ, hư hỏng trong quá trình vận chuyển, "
                "Công ty Cổ phần DT Food sẽ trực tiếp đứng ra giải quyết quyền lợi cho anh/chị "
                "và tự làm việc đền bù với đơn vị vận chuyển ạ.\n"
                f"Khi nhận hàng nếu phát hiện nứt vỡ, anh/chị chụp ảnh/quay video kiện hàng và {hot_note} "
                "để nhân viên tiếp nhận xử lý (tối đa 03 ngày làm việc) và báo rõ phương án hỗ trợ cho mình nhé!",
            )
        if kiem_hang_enabled:
            tail = (
                f"Khi nhận hàng anh/chị được kiểm tra cùng bưu tá, nếu có nứt vỡ do vận chuyển cứ {hot_note} "
                "để bên em xử lý hỗ trợ mình nhé!"
            )
        else:
            tail = (
                f"Nếu khi nhận hàng có tình trạng nứt vỡ do vận chuyển, anh/chị chụp ảnh và {hot_note} "
                "để nhân viên kiểm tra hỗ trợ mình nhé!"
            )
        return (
            "giao_hang_doi_tra",
            "Dạ khi gửi đi xa bên em đều đóng hộp và chèn chống sốc kỹ để bảo vệ hũ thủy tinh ạ.\n"
            + tail,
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
    norm_alias = re.sub(r"\b(?:gmail|mail)\b|thu dien tu", "email", norm)
    # Các câu hỏi thủ tục hợp đồng / ký quỹ / bảo lãnh / hải quan không có trong hồ sơ doanh nghiệp
    # -> trả None để rơi vào nhánh fallback/chuyển nhân viên thay vì mớm địa chỉ/giờ làm cho LLM bịa quy trình.
    if re.search(
        r"\b(?:ky\s+quy|bao\s+lanh|hop\s+dong|thu\s+tuc|hai\s+quan|l/c)\b",
        norm_alias,
    ) and not re.search(r"\b(?:ma\s+so\s+thue|mst|dia\s+chi|hotline|email)\b", norm_alias):
        return None
    if not any(h in norm_alias for h in _COMPANY_TOPIC_HINTS):
        return None

    # Xử lý riêng câu hỏi về email/gmail (đặc biệt sắc thái bảo mật "của ai" / "cá nhân")
    if re.search(r"\bemail\b", norm_alias):
        email_val = next(
            (v for k, v in entries if k == "email" or k.endswith(".email")),
            "",
        )
        asks_whose_email = bool(
            re.search(r"\b(?:cua ai|ca nhan|khach hang|khach khac|nguoi khac|rieng)\b", norm_alias)
        )
        if asks_whose_email:
            company_lbl = str(profile.get("ten_phap_nhan") or "công ty").strip()
            if email_val:
                return (
                    f"Dạ em chỉ có email liên hệ chính thức của {company_lbl} là {email_val} ạ "
                    "(em không lưu hay chia sẻ email cá nhân của khách hàng hay người khác)."
                )
            return "Dạ hiện em không lưu địa chỉ email cá nhân của ai và cũng chưa có email liên hệ công ty để gửi mình ạ."

    tokens = [t for t in norm_alias.split() if len(t) >= 3 and t not in _PROFILE_STOPWORDS]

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
        body = "\n".join(f"- {m}" for m in matched[:4])
        return f"Dạ em gửi thông tin bên em ạ:\n{body}"

    is_broad_intro = any(
        k in norm_alias for k in ("gioi thieu cong ty", "ve cong ty", "thong tin cong ty")
    )
    if not is_broad_intro:
        return None
    body = "\n".join(f"- {_fmt_entry(k, v)}" for k, v in entries[:5])
    return f"Dạ em gửi thông tin bên em ạ:\n{body}"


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
            body = "\n".join(f"- {c}" for c in certs)
            return f"Dạ các chứng nhận còn hiệu lực của bên em gồm:\n{body}"
        return "Dạ hiện em chưa có thông tin chứng nhận chi tiết để gửi mình ạ."
    found: list[str] = []
    missing: list[str] = []
    for key, label in asked:
        if key in cert_text:
            for c in certs:
                if key in str(c).lower() and str(c) not in found:
                    found.append(str(c))
        else:
            missing.append(label)
    blocks: list[str] = []
    if found:
        body = "\n".join(f"- {c}" for c in found)
        blocks.append(f"Dạ bên em hiện có các chứng nhận liên quan sau:\n{body}")
    if missing:
        blocks.append(
            f"Hiện em chưa có thông tin về {', '.join(missing)}. Anh/chị liên hệ Hotline để nhân viên xác nhận chính xác nhất nhé!"
        )
    if not blocks:
        return "Dạ hiện em chưa có thông tin về chứng nhận này. Anh/chị liên hệ Hotline để nhân viên xác nhận chính xác nhất nhé!"
    return "\n\n".join(blocks)


def answer_promo_claim(
    norm: str,
    promotions: dict[str, Any],
    identity: dict[str, Any],
    matched_prods: list[dict[str, Any]] | None = None,
    *,
    qty: int | None = None,
    unit: str = "",
    raw_text: str = "",
    keep_all_categories: bool = False,
) -> str:
    promo = (promotions or {}).get("promo_rules_demo") or {}
    bogo = promo.get("buy_x_get_y") or {}
    threshold = promo.get("order_threshold_discount") or {}
    ship = (promotions or {}).get("shipping_policy") or {}
    sku_promos = [
        r for r in ((promotions or {}).get("sku_promos") or [])
        if isinstance(r, dict) and r.get("enabled")
    ]
    lines: list[str] = []
    asks_bogo = any(k in norm for k in ("mua 1 tang 1", "mua mot tang mot", "mua 1 tặng 1"))
    asks_freeship = any(k in norm for k in ("freeship", "free ship", "mien phi ship"))
    asks_ship_nation = "toan quoc" in norm
    asks_percent_discount = (
        ("%" in raw_text)
        or any(
            k in norm
            for k in ("phan tram", "giam bao nhieu", "duoc giam", "co giam", "giam gia", "chiet khau")
        )
    ) and not any(k in norm for k in ("phan tram yen", "ham luong yen"))
    hot = (identity.get("hotline") or "").strip()
    hot_cta = f" hoặc gọi Hotline {hot}" if hot else ""

    # Nếu khách hỏi ưu đãi/giảm giá/tặng quà của sản phẩm cụ thể -> trả đúng chính sách của các SKU khớp
    if matched_prods and not asks_bogo and not asks_freeship:
        target_prods = filter_products_by_unit(matched_prods, unit) if unit else list(matched_prods)
        if not keep_all_categories:
            primary_cat = str(target_prods[0].get("category") or "").strip() if target_prods else ""
            if primary_cat:
                same_cat = [p for p in target_prods if str(p.get("category") or "").strip() == primary_cat]
                if same_cat:
                    target_prods = same_cat
        prod_promo_items: list[tuple[dict[str, Any], dict[str, Any]]] = []
        qty_notes: list[str] = []
        seen_qty_rules: set[tuple[int, int, str, str]] = set()
        for p in target_prods[:4]:
            rule = get_sku_promo(p["sku"], promotions)
            if rule:
                prod_promo_items.append((p, rule))
                if qty and qty >= 1:
                    buy_qty = int(rule.get("buy_qty") or 0)
                    free_qty = int(rule.get("free_qty") or 0)
                    gift_type = str(rule.get("gift_type") or "same_sku").strip().lower()
                    gift_unit = str(rule.get("gift_unit") or "gói cùng loại").strip()
                    unit_lbl = infer_product_unit(p["name"])
                    sig = (buy_qty, free_qty, gift_type, unit_lbl)
                    if buy_qty >= 1 and free_qty >= 1 and sig not in seen_qty_rules:
                        seen_qty_rules.add(sig)
                        if qty >= buy_qty:
                            earned = (qty // buy_qty) * free_qty
                            gift_txt = (
                                f"{earned} {gift_unit}"
                                if gift_type == "bonus_item"
                                else f"{earned} {unit_lbl} cùng loại"
                            )
                            qty_notes.append(
                                f"Với {qty} {unit_lbl}, anh/chị đã đủ mốc được tặng {gift_txt} ạ."
                            )
                        else:
                            need = buy_qty - qty
                            gift_suffix = gift_unit if gift_type == "bonus_item" else f"{unit_lbl} cùng loại"
                            qty_notes.append(
                                f"Với {qty} {unit_lbl}, anh/chị chỉ cần lấy thêm {need} {unit_lbl} nữa "
                                f"để đủ mốc mua {buy_qty} tặng {free_qty} {gift_suffix} ạ."
                            )

        use_numbered = len(prod_promo_items) >= 2
        prod_promo_lines = [
            (
                f"{idx}. {p['name']} ({format_vnd(int(p['retail_price']))})\n"
                f"  + Ưu đãi: {format_sku_promo_label(rule, p['name'])}"
                if use_numbered
                else f"- {p['name']} ({format_vnd(int(p['retail_price']))})\n"
                f"  + Ưu đãi: {format_sku_promo_label(rule, p['name'])}"
            )
            for idx, (p, rule) in enumerate(prod_promo_items, 1)
        ]

        blocks: list[str] = []
        if asks_percent_discount:
            if threshold.get("enabled") and int(threshold.get("discount_amount") or 0) > 0:
                blocks.append(
                    "Dạ hiện bên em chưa áp dụng giảm theo phần trăm (%), nhưng đang có ưu đãi giảm "
                    f"{format_vnd(int(threshold['discount_amount']))} cho đơn từ "
                    f"{format_vnd(int(threshold.get('min_subtotal') or 0))} ạ."
                )
            else:
                blocks.append("Dạ hiện bên em chưa áp dụng giảm theo phần trăm (%) cho đơn lẻ ạ.")

        if prod_promo_lines:
            header = (
                "Ưu đãi tặng quà đang áp dụng cho dòng sản phẩm anh/chị hỏi:"
                if blocks
                else "Dạ sản phẩm anh/chị hỏi hiện có ưu đãi:"
            )
            blocks.append(header + "\n" + "\n".join(prod_promo_lines))
            if qty_notes:
                blocks.append("\n".join(qty_notes))
            cta = (
                "Anh/chị nhắn số (1, 2...) hoặc tên mẫu muốn chọn để em tính tổng tiền chi tiết ạ?"
                if len(prod_promo_items) >= 2
                else "Anh/chị muốn em lên đơn luôn không ạ?"
            )
            blocks.append(cta)
            return "\n\n".join(blocks)

        # Không có CTKM riêng cho sản phẩm khớp
        if bogo.get("enabled") and int(bogo.get("buy_qty") or 0) > 0:
            blocks.append(f"Dạ hiện có ưu đãi chung: {bogo.get('description', 'mua X tặng Y')}.")
        elif not blocks or not threshold.get("enabled"):
            blocks.append(
                "Dạ hiện hệ thống chưa có dữ liệu chương trình giảm giá hay tặng quà riêng cho sản phẩm này ạ."
            )
        blocks.append(
            f"Anh/chị để lại SĐT{hot_cta} để nhân viên kiểm tra và tư vấn ưu đãi mới nhất cho mình nhé!"
        )
        return "\n\n".join(blocks)

    if asks_bogo:
        if bogo.get("enabled") and int(bogo.get("buy_qty") or 0) > 0:
            lines.append(f"Dạ hiện bên em đang có ưu đãi: {bogo.get('description', 'mua X tặng Y')}.")
        else:
            lines.append("Dạ hiện bên em chưa có chương trình mua 1 tặng 1 ạ.")
    if asks_freeship or asks_ship_nation:
        note = str(ship.get("note") or "").strip()
        if "freeship toàn quốc" in note.lower() or "mien phi ship toan quoc" in normalize_text(note):
            lines.append("Dạ " + note)
        else:
            ship_detail = note if note else "Phí giao hàng tính theo khu vực và đơn vị vận chuyển thực tế."
            lines.append(f"Dạ hiện bên em chưa có freeship toàn quốc mặc định ạ.\n- Giao hàng: {ship_detail}")
    if not lines:
        active: list[str] = []
        if bogo.get("enabled") and int(bogo.get("buy_qty") or 0) > 0:
            active.append(bogo.get("description", "mua X tặng Y"))
        if threshold.get("enabled"):
            active.append(threshold.get("description", "ưu đãi theo ngưỡng đơn"))
        if sku_promos:
            sku_lines = [
                f"{idx}. {str(r.get('title') or format_sku_promo_label(r)).replace(' — ', ': ')}"
                for idx, r in enumerate(sku_promos[:6], 1)
            ]
            pct_prefix = (
                "Dạ hiện bên em chưa áp dụng giảm theo phần trăm (%) cho đơn lẻ; "
                if asks_percent_discount
                else "Dạ "
            )
            head = (
                pct_prefix
                + "hiện bên em đang có ưu đãi theo từng dòng sản phẩm"
                + (f" (cùng ưu đãi {', '.join(active)})" if active else "")
                + ":\n"
            )
            return head + "\n".join(sku_lines) + "\n\nAnh/chị nhắn số (1, 2...) hoặc tên dòng đang quan tâm để em báo giá chi tiết ạ?"
        if active:
            lines.append("Dạ ưu đãi đang áp dụng hiện tại:\n" + "\n".join(f"- {a}" for a in active))
        else:
            lines.append("Dạ hiện bên em chưa có chương trình khuyến mãi hay freeship toàn quốc mặc định ạ.")
    lines.append(f"Anh/chị nhắn địa chỉ nhận hàng{hot_cta} để em báo phí ship thực tế nhé!")
    return "\n\n".join(lines)


def is_wholesale_context(norm: str) -> bool:
    """Câu hỏi về sỉ/đại lý/chiết khấu/số lượng lớn -> điều hướng Phòng Kinh Doanh (PKD)."""
    n = norm or ""
    if re.search(r"\b(?:khong|ko|kh|chua|chang)\s+(?:phai\s+|co\s+)?(?:mua|lay|ban|nhap|don|lam)\s+(?:si|dai\s+ly)\b", n):
        return False
    if re.search(r"\bdai\s+ly\s+(?:bao\s+hiem|ve|may\s+bay|xe|du\s+lich)\b", n):
        return False
    if any(
        re.search(rf"\b{re.escape(k)}\b", n)
        for k in (
            "dai ly", "chiet khau", "mua si", "gia si",
            "nhap si", "lay si", "ban si", "buon si", "khach si", "don si",
            "nha phan phoi", "cong tac vien",
        )
    ):
        return True
    if re.search(r"\bso\s+luong\s+lon\b", n) and not re.search(r"\b(?:nam\s+nao|lich\s+su|cong\s+suat)\b", n):
        return True
    return False


_B2B_PARTNERSHIP_RE = re.compile(
    r"\b(?:hop tac|doi tac|lien ket kinh doanh|chao hang|ho so nang luc|"
    r"nha cung cap|cung ung\s+(?:hang|san pham|so luong|nguyen lieu)|gia cong|oem|b2b|qua tang doanh nghiep)\b"
)
_B2B_INFO_QUESTION_GUARD_RE = re.compile(
    r"\b(?:nam nao|bao nhieu|nhu the nao|la gi|quoc te|nong dan|cong dong|lich su)\b"
)


def is_b2b_partnership_inquiry(norm: str) -> bool:
    """Nhận diện nhu cầu hợp tác doanh nghiệp / đối tác / chào hàng / OEM (không cướp câu hỏi thông tin công ty)."""
    n = norm or ""
    if not _B2B_PARTNERSHIP_RE.search(n):
        return False
    if _B2B_INFO_QUESTION_GUARD_RE.search(n):
        return False
    return True


_POLICY_STOPWORDS = frozenset({
    "thong", "tin", "khach", "hang", "cong", "ty", "shop", "ben", "minh", "cua",
    "lam", "sao", "cho", "hoi", "duoc", "khong", "nhu", "the", "nao", "co", "hay",
    "toi", "anh", "chi", "em", "voi", "khi", "thi", "neu", "ve", "va", "cac", "nhung",
})

_POLICY_SYNONYMS: dict[str, tuple[str, ...]] = {
    "stk": ("so tai khoan", "chuyen khoan", "vietinbank"),
    "chuyen khoan": ("stk", "so tai khoan", "vietinbank"),
    "hoa don": ("chung tu", "phieu xuat kho", "tai chinh"),
    "xuat kho": ("hoa don", "chung tu"),
    "be vo": ("hu hong", "den bu", "van chuyen"),
    "hu hong": ("be vo", "den bu", "van chuyen"),
    "bao lau": ("24h", "3 5 ngay", "thoi han", "thoi gian", "03 ba ngay"),
    "phi ship": ("cuoc phi", "van chuyen", "freeship"),
    "luu tru": ("thoi gian luu tru", "luu tru"),
    "xoa": ("xoa du lieu", "chinh sua", "tiep can"),
    "du lieu": ("chinh sua", "bao mat"),
    "si": ("buon si", "so luong lon", "hop dong", "0833"),
}

_POLICY_RULES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("doi_tra", ("doi tra", "hoan tien", "hoan phi", "tra hang", "doi hang", "gui tra")),
    ("bao_hanh", ("bao hanh", "dieu kien bao hanh", "loi nha san xuat")),
    ("kiem_hang", ("kiem hang", "dong kiem", "boc hop", "khui hop", "thu hang", "an thu", "tu choi nhan")),
    ("thanh_toan", ("chuyen khoan", "so tai khoan", "stk", "vietinbank", "hinh thuc thanh toan", "cach thanh toan", "thanh toan", "cod", "tien mat")),
    ("khieu_nai", ("khieu nai", "phan anh", "giai quyet khieu nai", "gop y", "thai do nhan vien")),
    ("bao_mat", ("bao mat", "thong tin ca nhan", "thu thap thong tin", "xoa du lieu", "chinh sua du lieu", "chinh sua thong tin", "luu tru thong tin", "lo sdt", "lo thong tin", "chia se thong tin", "ban thong tin")),
    ("chu_quan", ("chu quan", "bo cong thuong", "thuong mai dien tu", "tmdt", "ten doanh nghiep", "phap nhan")),
    ("van_chuyen", ("hoa don tai chinh", "phieu xuat kho", "chung tu giao", "nguyen dai", "nguyen kien", "hu hong trong qua trinh van chuyen", "hu hong khi van chuyen", "giao hang bao lau", "giao hang toan quoc", "mat may ngay", "may ngay nhan", "thoi gian giao", "don vi van chuyen", "cham giao", "phi ship", "tien ship", "cuoc van chuyen", "phi van chuyen", "giao nhan", "van chuyen")),
)


def extract_policy_excerpt(
    full_text: str, query_norm: str, max_chars: int = 750, reply_max_chars: int = 720
) -> tuple[str, str]:
    """Trích 1-2 đoạn chính sách khớp câu hỏi nhất (<= 700 ký tự) + câu gợi ý gọn <= 420 ký tự."""
    sections = [s.strip() for s in re.split(r"\n{2,}", full_text or "") if s.strip()]
    if not sections:
        return "", ""

    # Với câu hỏi tổng quát về các cách thanh toán, ưu tiên tóm tắt đầy đủ
    # tất cả phương thức; chấm điểm từng đoạn riêng lẻ dễ bỏ sót Cách 3 (chuyển khoản).
    asks_cod = any(
        re.search(rf"\b{re.escape(k)}\b", query_norm)
        for k in ("cod", "tien mat", "nhan hang tra", "tra tien mat")
    )
    asks_transfer = any(
        re.search(rf"\b{re.escape(k)}\b", query_norm)
        for k in ("chuyen khoan", "stk", "so tai khoan", "vietinbank", "ma qr", "qr")
    )
    asks_specific_payment = (asks_cod or asks_transfer) and not (asks_cod and asks_transfer)
    asks_payment_methods = (
        ("thanh toan" in query_norm or (asks_cod and asks_transfer))
        and not asks_specific_payment
        and (
            (asks_cod and asks_transfer)
            or any(
                cue in query_norm
                for cue in (
                    "hinh thuc",
                    "cach nao",
                    "nhung cach",
                    "bang cach",
                    "nhu the nao",
                    "the nao",
                    "ra sao",
                    "thanh toan sao",
                )
            )
        )
    )
    if asks_payment_methods:
        for section in sections:
            for line in section.splitlines():
                summary = line.strip()
                summary_norm = normalize_text(summary)
                if (
                    "thanh toan" in summary_norm
                    and "chuyen khoan" in summary_norm
                    and re.search(r"\b\d+\s+hinh thuc\b", summary_norm)
                ):
                    return summary, f"Dạ {summary}"
        method_sections = [
            sec
            for sec in sections
            if re.match(
                r"^(?:cach|phuong thuc|hinh thuc)\s+\d+\b",
                normalize_text(sec.splitlines()[0]),
            )
            or re.match(r"^[1-9]\d*\s*[.)]\s+", sec.splitlines()[0].strip())
        ]
        if len(method_sections) >= 2:
            method_summaries: list[str] = []
            for sec in method_sections:
                first_ln = sec.splitlines()[0].strip().rstrip(":")
                first_sent = re.split(r"(?<=[a-zà-ỹ0-9\)][.!?])\s+", first_ln, maxsplit=1)[0].strip()
                method_summaries.append(first_sent)
            excerpt_budget = max(max_chars, 1000)
            excerpt = "\n\n".join(method_sections)
            if len(excerpt) > excerpt_budget:
                excerpt = "\n".join(f"- {m}" for m in method_summaries)[:excerpt_budget]
            draft_lines = [f"Dạ hiện có {len(method_sections)} hình thức thanh toán ạ:"]
            if re.search(r"\b(?:ma qr|qr|quet ma)\b", query_norm):
                draft_lines = [
                    "Dạ hiện trên khung chat bên em chưa xuất mã QR tự động ạ, nhưng anh/chị có thể chọn thanh toán COD khi nhận hàng hoặc chuyển khoản trước theo các hình thức sau:"
                ]
            draft_lines.extend(f"- {m}" for m in method_summaries)
            draft = "\n".join(draft_lines)
            if len(draft) > reply_max_chars:
                draft = draft[: reply_max_chars - 3].rsplit(" ", 1)[0].rstrip(" ,;:-") + "..."
            return excerpt, draft

    q_words = [tok for tok in query_norm.split() if len(tok) >= 2 and tok not in _POLICY_STOPWORDS]
    q_tokens: set[str] = set(q_words)
    q_bigrams = [f"{q_words[i]} {q_words[i + 1]}" for i in range(len(q_words) - 1)]
    for kw, extras in _POLICY_SYNONYMS.items():
        if re.search(rf"\b{re.escape(kw)}\b", query_norm):
            for extra in extras:
                for tok in extra.split():
                    if tok not in _POLICY_STOPWORDS:
                        q_tokens.add(tok)

    scored: list[tuple[int, int, str]] = []
    for idx, sec in enumerate(sections):
        sec_norm = normalize_text(sec)
        first_line_norm = normalize_text(sec.splitlines()[0])
        score = 0
        for tok in q_tokens:
            pat = rf"\b{re.escape(tok)}\b"
            if re.search(pat, sec_norm):
                score += 4 if len(tok) >= 4 else 2
            if re.search(pat, first_line_norm):
                score += 4
        for bg in q_bigrams:
            bg_pat = rf"\b{re.escape(bg)}\b"
            if re.search(bg_pat, first_line_norm):
                score += 8
            elif re.search(bg_pat, sec_norm):
                score += 4
        scored.append((score, -idx, sec))

    scored.sort(reverse=True)
    picked: list[str] = []
    total_len = 0
    for score, _, sec in scored:
        if picked and score == 0 and not picked[0].rstrip().endswith(":"):
            break
        if not picked:
            picked.append(sec[:max_chars])
            total_len = len(picked[0])
        elif len(picked) < 4 and total_len + 2 + len(sec) <= max_chars:
            picked.append(sec)
            total_len += 2 + len(sec)

    excerpt = "\n\n".join(picked)
    source_for_draft = "\n".join(picked) if (len(picked) > 1 and picked[0].rstrip().endswith(":")) else picked[0]
    raw_lines = [ln.strip() for ln in source_for_draft.splitlines() if ln.strip()]
    if raw_lines:
        head_clean = re.sub(r"^(?:[a-zA-Z0-9]+[.)]\s+)", "", raw_lines[0]).strip()
        if len(raw_lines) > 1:
            sub_lines = [
                (ln if ln.startswith(("-", "+")) else f"- {ln}") for ln in raw_lines[1:]
            ]
            head_line = head_clean if head_clean.endswith(":") else f"{head_clean}:"
            first_clean = "\n".join([head_line, *sub_lines])
        else:
            first_clean = head_clean
    else:
        first_clean = ""
    if len(first_clean) <= reply_max_chars - 6:
        draft_body = first_clean
    else:
        draft_body = first_clean[: reply_max_chars - 12].rsplit(" ", 1)[0].rstrip(" ,;:-") + "..."
    if re.search(r"\b(?:ma qr|qr|quet ma)\b", query_norm) and "thanh toan" in normalize_text(full_text):
        draft = (
            "Dạ hiện trên khung chat bên em chưa xuất mã QR tự động ạ, nhưng anh/chị có thể thanh toán theo các hình thức sau:\n"
            + draft_body
        )
    else:
        draft = draft_body if draft_body.startswith("Dạ") else f"Dạ về {draft_body}"
    return excerpt, draft


def detect_policy_query(
    text: str,
    norm: str,
    policies_cfg: dict[str, Any],
    identity: dict[str, Any],
    matched_prods: list[dict[str, Any]] | None = None,
    wants_spec: bool = False,
    asks_price: bool = False,
    spec_flags: dict[str, bool] | None = None,
) -> dict[str, Any] | None:
    """Định tuyến câu hỏi vào 1 trong 8 thẻ chính sách; tắt -> chuyển Nhân viên/Hotline, bật -> trích toàn văn."""
    if (asks_price and bool(matched_prods)) or any(
        k in norm
        for k in (
            "dau bung", "di ung", "tieu chay", "buon non", "ngo doc",
            "bi moc", "nam moc", "mui la", "bi chua", "bi thiu", "van duc", "sui bot", "phong nap",
            "bi be", "so be", "be vo", "vo hu", "be hu", "chong soc",
        )
    ):
        return None

    has_shipping_doc_cue = any(k in norm for k in ("hoa don tai chinh", "phieu xuat kho", "chung tu giao"))
    if matched_prods and wants_spec:
        return None
    if wants_spec and not has_shipping_doc_cue:
        return None
    if spec_flags and spec_flags.get("barcode"):
        return None

    policies_map = (policies_cfg or {}).get("policies") or {}
    matched_key: str | None = None
    for key, cues in _POLICY_RULES:
        if any(re.search(rf"\b{re.escape(cue)}\b", norm) for cue in cues):
            matched_key = key
            break
    if not matched_key:
        return None
    # "mua lẻ 2 hũ ... về ăn thử" là ý định mua hàng, không phải hỏi chính sách kiểm/đồng kiểm hàng
    if (
        matched_key == "kiem_hang"
        and re.search(r"\b(?:mua|dat|lay)\b", norm)
        and not re.search(r"\b(?:kiem hang|dong kiem|boc hop|khui hop|tu choi nhan|kiem tra hang)\b", norm)
    ):
        return None

    item = policies_map.get(matched_key) or {}
    title = str(item.get("title") or matched_key).strip()
    enabled = bool(item.get("enabled", False))
    content = str(item.get("content") or "").strip()

    # Giữ tương thích ngược cho nhánh giao hàng cũ (promotions.shipping_policy.note) khi thẻ vận chuyển chưa bật
    if matched_key == "van_chuyen" and (not enabled or not content):
        return None

    if not enabled or not content:
        hot = str((identity or {}).get("hotline") or "").strip()
        clean_title = re.sub(r"^\d+\s*·\s*", "", title).strip().lower()
        if hot:
            reply = (
                f"Dạ phần {clean_title} bên em xin phép chuyển nhân viên tư vấn trực tiếp "
                f"hoặc anh/chị gọi Hotline {hot} để xác nhận chính xác nhất cho mình nhé!"
            )
        else:
            reply = (
                f"Dạ phần {clean_title} bên em xin phép chuyển nhân viên tư vấn trực tiếp ạ. "
                "Anh/chị để lại SĐT hoặc lời nhắn để nhân viên hỗ trợ mình nhé!"
            )
        return {"key": matched_key, "title": title, "enabled": False, "reply": reply}

    excerpt, draft = extract_policy_excerpt(content, norm)
    return {
        "key": matched_key,
        "title": title,
        "enabled": True,
        "excerpt": excerpt,
        "draft": draft,
    }
