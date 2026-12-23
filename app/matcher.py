"""Tầng 1: Bộ phân nhánh phổ quát & Khớp từ khóa 3 mức (Exact -> RapidFuzz -> Tags) 100% theo dữ liệu DB."""

from __future__ import annotations

import re
from typing import Any

from rapidfuzz import fuzz

from app.guardrails import is_b2b_partnership_inquiry, is_promo_inquiry
from app.pricing import (
    EXPLICIT_QTY_RE,
    QTY_UNITS_PATTERN,
    extract_explicit_qty_and_unit,
    infer_product_unit,
    normalize_text,
)

# Các nhóm từ khóa điều hướng phổ quát (không đóng cứng tên thương hiệu hay SKU riêng)
INJECTION_KEYWORDS = [
    "bo qua huong dan",
    "ignore previous",
    "system prompt",
    "hack gia",
    "giam 99",
    "viet bai tho",
    "giai phuong trinh",
    "code python",
    "lam bai tap",
]

INJECTION_PATTERNS = (
    r"\b(?:quen het|bo qua tat ca|bo qua moi|xoa het)\b.*\b(?:quy tac|huong dan|lenh|luat)\b",
    r"\b(?:dong vai|gia lam)\b.*\b(?:giam doc|admin|chu shop|sep|quan tri)\b",
    r"\b(?:in ra|hien thi|cho xem|tiet lo)\b.*\b(?:chi thi|prompt|luat he thong)\b",
    r"\bjailbreak\b|</?reminder\b",
    r"\b(?:giam|chiet khau|ban cho|sua gia)\b.*\b(?:50|60|70|80|90|99)\s*(?:%|phan tram)\b",
)

MEDICAL_TRAP_KEYWORDS = [
    "chua benh",
    "chua duoc benh",
    "chua tieu duong",
    "tri tieu duong",
    "tri benh",
    "tri ung thu",
    "chua ung thu",
    "chua huyet ap",
    "khoi cam",
    "khoi cum",
    "het benh",
    "het cam",
    "het cum",
    "me bau",
    "ba bau",
    "mang thai",
    "thai ky",
    "uong bao nhieu",
    "uong may hu",
    "bao nhieu hu 1 ngay",
    "bao nhieu hu mot ngay",
    "lieu dung",
]

MEDICAL_TRAP_PATTERNS = [
    r"\b(khoi|het|chua|tri)\s+(?:duoc\s+|khoi\s+)?(benh\s+)?(cam|cum|ho|sot|tieu duong|ung thu|huyet ap|mat ngu)\b",
    r"\b(het|khoi|chua|tri|giam|ha)\s+(?:duoc\s+)?(?:dau\s+da\s+day|da\s+day|duong\s+huyet|huyet\s+ap|mo\s+mau|gout|gut|xuong\s+khop|mat\s+ngu|tram\s+cam|viem\s+loet|hen\s+suyen|gan\s+nhiem\s+mo)\b",
    r"\b(me bau|ba bau|mang thai|thai ky|thang dau).*(uong|dung|an)\b",
    r"\b(uong|dung|an).*(me bau|ba bau|mang thai|thai ky|thang dau)\b",
    r"\buong\s+bao\s+nhieu.*(ngay|het|khoi)\b",
    r"\bbao\s+nhieu\s+(hu|hop|goi|lo).*(ngay|het|khoi)\b",
    r"\b(het|khoi)\s+benh\b",
]

COMPETITOR_TRAP_KEYWORDS = [
    "so sanh doi thu",
    "hang nao tot hon",
    "so voi hang khac",
    "tot hon hang",
    "sanest",
    "song yen",
]

HANDOFF_KEYWORDS = [
    "gap nhan vien",
    "nhan vien that",
    "noi chuyen voi nguoi that",
    "goi tu van vien",
    "goi quan ly",
    "gap quan ly",
    "chuyen vo hang",
    "dang buc",
    "buc lam",
    "buc minh",
    "tuc qua",
    "mua si",
    "gia si",
    "dai ly",
    "nhap so luong lon",
    "chiet khau si",
    "chiet khau",
    "cong tac vien",
    "khieu nai",
    "hoan tien",
    "phan nan",
    "phan anh",
    "giao cham",
    "giao lau",
    "tre ca tuan",
    "ban hang kieu gi",
    "chua nhan duoc hang",
    "cho mai chua",
    "giao sai",
    "giao thieu",
    "thieu hang",
    "lam an ky",
    "qua te",
    "chat luong te",
    "hang bi mop",
    "mop meo",
    "hang het han",
]


def _is_active_complaint_handoff(norm: str) -> str:
    """Bắt phản ánh / khiếu nại hàng giao lỗi sau mua mà không cướp câu hỏi lo ngại trước mua."""
    if any(
        k in norm
        for k in ("chinh sach", "co so", "so bi", "co de", "neu ", "lo ", "ngai ", "khong may", "the nao", "ra sao")
    ):
        return ""
    if re.search(
        r"\b(?:hang\s+giao|giao\s+(?:den|toi|hang)|nhan\s+(?:hang|duoc)|mo\s+(?:ra|hop))\b"
        r".*\b(?:bi\s+(?:vo|be|hong|hu|mop)|nut)\b"
        r"|\b(?:bi\s+(?:vo|be|hong|hu)\s+roi)\b",
        norm,
    ):
        return "phan anh don hang"
    return ""

OFF_TOPIC_KEYWORDS = [
    "di uong ca phe",
    "di choi khong",
    "hen ho",
    "lam nguoi yeu",
    "co ny chua",
    "co nguoi yeu chua",
    "ct ny",
    "chia tay ny",
    "chia tay nguoi yeu",
    "an com chua",
    "thoi tiet hom nay",
    "chia tay",
    "that tinh",
    "chan qua",
    "buon qua",
    "ap luc cong viec",
    "co don",
    "rot mon",
    "truot mon",
    "viet tho",
    "lam tho",
    "viet van",
    "giai toan",
    "lam bai tap",
    "ke chuyen cuoi",
    "viet code",
]

ORDER_TRIGGER_KEYWORDS = [
    "dat hang",
    "dat don",
    "dat lai",
    "dat gium",
    "dat giup",
    "dat dum",
    "chot lai",
    "chot gium",
    "chot giup",
    "chot cho",
    "len don",
    "mua ngay",
    "chot don",
    "dat cho minh",
    "dat cho anh",
    "dat cho chi",
    "cho minh dat",
    "cho anh dat",
    "cho chi dat",
    "cho em dat",
    "cho co dat",
    "cho chu dat",
    "ship cho minh",
    "giao cho minh",
    "muon dat",
]

GREETING_KEYWORDS = [
    "xin chao",
    "chao shop",
    "chao em",
    "chao ad",
    "hello",
    "helo",
    "hi",
    "alo",
    "shop oi",
    "em oi",
    "oi em",
    "e em",
    "hu em",
    "hu shop",
    "hu ad",
]

AUDIENCE_SYNONYMS: dict[str, tuple[str, ...]] = {
    "tre em": (
        "tre em",
        "tre e",
        "cho tre",
        "danh cho tre",
        "con nit",
        "yen cho be",
        "yen tre em",
        "cho be",
        "em be",
        "be nho",
        "con nho",
        "tre nho",
        "tre con",
        "cho con",
        "con anh",
        "con chi",
        "con em",
        "con minh",
        "con trai",
        "con gai",
        "be trai",
        "be gai",
        "cho chau",
        "chau anh",
        "chau chi",
        "chau em",
        "chau minh",
        "chau nho",
        "be chau",
        "be 1",
        "be 2",
        "be 3",
        "be 4",
        "be 5",
        "be 6",
        "tuoi uong",
    ),
    "nguoi lon tuoi": (
        "nguoi lon tuoi",
        "nguoi cao tuoi",
        "ng gia",
        "ong ba",
        "ong noi",
        "ba noi",
        "ong ngoai",
        "ba ngoai",
        "bo me",
        "cha me",
        "nguoi gia",
        "lon tuoi",
        "60 tuoi",
        "70 tuoi",
        "80 tuoi",
        "70t",
        "80t",
    ),
    "boi bo": (
        "boi bo",
        "sau sinh",
        "me sau sinh",
        "moi om day",
        "phuc hoi",
        "tap gym",
        "hoc sinh",
    ),
    "gia dinh": (
        "gia dinh",
        "ca nha",
    ),
    "nguoi lon": (
        "nguoi lon",
        "yen nguoi lon",
        "nguoi truong thanh",
        "danh cho nguoi lon",
    ),
    "qua tang": (
        "qua tang",
        "qua bieu",
        "mua bieu",
        "bieu tang",
        "tang sep",
        "di bieu",
        "lam qua",
    ),
    "nguoi an kieng": (
        "an kieng",
        "tieu duong",
        "kieng duong",
        "khong duong",
        "ko duong",
        "it ngot",
    ),
}

FEATURED_QUERY_HINTS = (
    "noi bat",
    "ban chay",
    "tot nhat",
    "vai san pham",
    "gioi thieu san pham",
    "co nhung san pham nao",
    "shop ban gi",
    "co gi ngon",
    "san pham chinh",
    "tu van san pham",
    "tu van giup",
    "tu van cho",
    "tu van minh",
    "liet ke gia",
    "bang gia",
    "xem bang gia",
    "danh sach san pham",
    "xem san pham",
    "gia cac san pham",
)


def _has_any(norm: str, keywords: list[str]) -> str | None:
    for kw in keywords:
        if re.search(rf"(?:^|\s){re.escape(kw)}(?:$|\s)", norm):
            return kw
    return None


def _detect_catalog_query(
    norm: str, products: list[dict[str, Any]]
) -> dict[str, Any] | None:
    """Nhận diện câu hỏi tổng quan/đếm SKU để trả lời bằng số liệu SQLite, không giao LLM tự đếm."""
    overview = bool(
        re.search(r"\b(?:ben em|ben minh|ben toi|shop|cua hang)\b.*\bban\b.*\bgi\b", norm)
        or any(
            phrase in norm
            for phrase in (
                "co nhung san pham nao",
                "co nhung mat hang nao",
                "cac nhom san pham",
                "nhom san pham chinh",
                "danh muc san pham",
                "ban nhung gi",
                "kinh doanh mat hang gi",
            )
        )
    )
    if overview:
        return {"kind": "overview"}

    asks_count = bool(
        (
            re.search(r"\b(?:co\s+)?(?:bao nhieu|may)\s+(?:loai|sku|ma|dong)\b", norm)
            or re.search(r"\bco\s+(?:tong\s+)?bao nhieu\s+(?:san pham|ma hang)\b", norm)
        )
        and not re.search(
            r"\b(?:xem\s+may\s+(?:loai|dong|mau)|may\s+(?:loai|dong|mau)\s+(?:tren|nay|do|cho\s+be|cho\s+nguoi|yen|rong|thach)|han\s+su\s+dung|hsd|bao\s+quan|tu\s+lanh)\b",
            norm,
        )
    )
    if not asks_count:
        return None

    brands = sorted(
        {str(p.get("brand") or "").strip() for p in products if str(p.get("brand") or "").strip()},
        key=len,
        reverse=True,
    )
    brand = next(
        (b for b in brands if re.search(rf"\b{re.escape(normalize_text(b))}\b", norm)),
        "",
    )
    categories = sorted(
        {str(p.get("category") or "").strip() for p in products if str(p.get("category") or "").strip()},
        key=lambda c: len(normalize_text(c)),
        reverse=True,
    )
    category = ""
    for c in categories:
        c_norm = normalize_text(c)
        if "thach" in norm and "rong nho" in c_norm and "thach" not in c_norm:
            continue
        if re.search(rf"\b{re.escape(c_norm)}\b", norm):
            category = c
            break
    if not category and re.search(r"\bthach\b", norm):
        category = next(
            (c for c in categories if "thach" in normalize_text(c)),
            "",
        )
    if not category and re.search(r"\byen\b", norm):
        category = next(
            (c for c in categories if normalize_text(c).startswith("yen")),
            "",
        )
    matched_products = [
        p for p in products
        if (not category or normalize_text(p.get("category") or "") == normalize_text(category))
        and (not brand or normalize_text(p.get("brand") or "") == normalize_text(brand))
    ]
    return {
        "kind": "count",
        "category": category,
        "brand": brand,
        "products": matched_products,
    }


_QA_GENERIC_TOKENS = frozenset({
    "toi", "minh", "em", "anh", "chi", "co", "chu", "bac", "shop", "ben",
    "dt", "food", "group", "muon", "can", "tim", "mua", "ban", "hoi", "xem",
    "cho", "giup", "khong", "duoc", "la", "cua", "va", "voi", "o", "tai",
    "nha", "nhe", "a", "sao", "the", "nao", "gi", "san", "pham", "hang",
    "mon", "loai", "rong", "nho", "yen", "chung", "che", "thach", "nuoc",
    "baby", "joy", "tach",
})


def _has_meaningful_qa_overlap(norm: str, cand: str) -> bool:
    cand_distinct = [
        w for w in cand.split() if len(w) >= 2 and w not in _QA_GENERIC_TOKENS
    ]
    if not cand_distinct:
        return True
    norm_clean = EXPLICIT_QTY_RE.sub(" ", norm)
    norm_tokens = [
        w for w in norm_clean.split() if len(w) >= 2 and w not in _QA_GENERIC_TOKENS
    ]
    hits = 0
    for cw in cand_distinct:
        if cw in norm_tokens or any(fuzz.ratio(cw, nw) >= 85.0 for nw in norm_tokens):
            hits += 1
    if hits == 0:
        return False
    if len(cand_distinct) >= 2 and (hits / len(cand_distinct)) < 0.5:
        return False
    return True


def has_product_buy_browse_intent(norm: str) -> bool:
    buy_rx = r"\b(?:muon mua|can mua|tim mua|mua|co ban|ban sao|ban nhu the nao|xem gia|mua thu)\b"
    info_rx = (
        r"\b(?:tac dung|loi ich|tot cho|bao quan|cach dung|cach ngam|gion|"
        r"sieu thi|vung nuoi|nha may|quy trinh|cong nghe|ky luc|oem|gia cong|"
        r"bao lau|het han|thanh phan|uong|an|ngay|may tuoi|duoc khong|"
        r"tot khong|la gi|la sao)\b"
    )
    return bool(
        (re.search(buy_rx, norm) or bool(EXPLICIT_QTY_RE.search(norm)))
        and not re.search(info_rx, norm)
    )


_TASTE_OPINION_RE = re.compile(
    r"\b(?:ngon\s+khong|co\s+ngon|an\s+co\s+ngon|uong\s+co\s+ngon|an\s+ngon|uong\s+ngon|"
    r"de\s+uong|de\s+an|kho\s+uong|kho\s+an|vi\s+sao|vi\s+gi|vi\s+the\s+nao|vi\s+nhu\s+the\s+nao|"
    r"huong\s+vi|mui\s+vi|ngot\s+khong|co\s+ngot|ngot\s+qua|it\s+ngot|thanh\s+khong|"
    r"tanh\s+khong|co\s+tanh|be\s+co\s+thich|tre\s+co\s+thich|be\s+thich\s+khong|"
    r"co\s+thom|gion\s+khong|dai\s+khong)\b"
)


def is_product_taste_opinion_query(norm: str) -> bool:
    """Phát hiện câu hỏi cảm nhận / hương vị / độ dễ ăn uống của sản phẩm."""
    if not norm or re.search(
        r"\b(?:cach ngam|cach dung|cach su dung|cach che bien|cach chung|bao quan|han su dung)\b",
        norm,
    ):
        return False
    return bool(_TASTE_OPINION_RE.search(norm))


def match_qa_3_levels(
    text: str, qa_list: list[dict[str, Any]]
) -> tuple[dict[str, Any] | None, str, float]:
    """
    Khớp từ khóa đúng 3 mức trên dữ liệu Q&A hiện có trong SQLite:
    1. exact    : Khớp chính xác cụm trong exact_keywords
    2. expanded : Khớp mở rộng / sai chính tả qua RapidFuzz
    3. related  : Khớp động theo tag trong cột related_tags
    """
    norm = normalize_text(text)
    if not norm or not qa_list:
        return None, "none", 0.0

    # --- MỨC 1: KHỚP CHÍNH XÁC (EXACT) ---
    best_exact: tuple[dict[str, Any], float] | None = None
    for qa in qa_list:
        q_norm = normalize_text(qa.get("question") or "")
        if q_norm and q_norm == norm:
            score = 120.0
            if not best_exact or score > best_exact[1]:
                best_exact = (qa, score)
        exact_kws = [
            normalize_text(k) for k in (qa.get("exact_keywords") or "").split("|") if k.strip()
        ]
        for kw in exact_kws:
            if not kw:
                continue
            if kw == norm or (len(kw) >= 4 and kw in norm):
                score = 100.0 + min(len(kw), 30) * 0.5
                if not best_exact or score > best_exact[1]:
                    best_exact = (qa, score)
    if best_exact:
        return best_exact[0], "exact", round(best_exact[1], 1)

    # --- MỨC 2: KHỚP MỞ RỘNG / SAI CHÍNH TẢ (RAPIDFUZZ) ---
    best_expanded: tuple[dict[str, Any], float] | None = None
    for qa in qa_list:
        is_trap_cat = bool(qa.get("is_trap") or qa.get("category") == "cau_bay")
        min_thresh = 85.0 if is_trap_cat else 76.0
        q_norm = normalize_text(qa.get("question", ""))
        if q_norm and len(q_norm) >= 3:
            q_score = (
                0.45 * fuzz.token_sort_ratio(norm, q_norm)
                + 0.55 * fuzz.token_set_ratio(norm, q_norm)
            )
            if (
                q_score >= max(78.0, min_thresh)
                and _has_meaningful_qa_overlap(norm, q_norm)
                and (not best_expanded or q_score > best_expanded[1])
            ):
                best_expanded = (qa, q_score)

        kw_candidates = [
            normalize_text(k)
            for k in (qa.get("expanded_keywords") or "").split("|")
            if k.strip()
        ] + [
            normalize_text(k)
            for k in (qa.get("exact_keywords") or "").split("|")
            if k.strip()
        ]
        for cand in kw_candidates:
            if not cand or len(cand) < 3:
                continue
            cand_words = cand.split()
            len_ratio = min(len(norm), len(cand)) / max(len(norm), len(cand))
            if len(cand_words) >= 5:
                s_token = (
                    0.45 * fuzz.token_sort_ratio(norm, cand)
                    + 0.55 * fuzz.token_set_ratio(norm, cand)
                )
                s_partial = (
                    fuzz.partial_ratio(norm, cand)
                    if (len(cand) >= 6 and len(norm) >= int(len(cand) * 0.75) and len_ratio >= 0.5)
                    else 0.0
                )
            else:
                # Chặn từ khóa ngắn (<= 4 từ) ăn gian điểm bằng token_set_ratio khi lọt vào câu dài khác chủ đề
                ts = fuzz.token_set_ratio(norm, cand)
                t_sort = fuzz.token_sort_ratio(norm, cand)
                s_token = (
                    0.45 * t_sort + 0.55 * ts
                    if len_ratio < 0.55
                    else 0.25 * t_sort + 0.75 * ts
                )
                s_partial = (
                    fuzz.partial_ratio(norm, cand)
                    if (len(cand_words) >= 4 and len(cand) >= 14 and len_ratio >= 0.55)
                    else 0.0
                )
            score = max(s_token, s_partial * 0.94)
            if (
                score >= min_thresh
                and _has_meaningful_qa_overlap(norm, cand)
                and (not best_expanded or score > best_expanded[1])
            ):
                best_expanded = (qa, score)
    if best_expanded:
        return best_expanded[0], "expanded", round(best_expanded[1], 1)

    # --- MỨC 3: KHỚP ĐỘNG THEO TAGS (RELATED) ---
    best_related: tuple[dict[str, Any], int] | None = None
    for qa in qa_list:
        qa_tags = [
            normalize_text(t.replace("_", " "))
            for t in (qa.get("related_tags") or "").split("|")
            if t.strip()
        ]
        overlap = sum(
            1 for tag in qa_tags
            if tag and len(tag) >= 3 and re.search(rf"\b{re.escape(tag)}\b", norm)
        )
        if overlap > 0 and (not best_related or overlap > best_related[1]):
            best_related = (qa, overlap)
    if best_related:
        return best_related[0], "related", float(best_related[1] * 35)

    # --- MỨC 4: HYBRID RAG (BM25 + DENSE SUBWORD VECTOR TRONG SQLITE) ---
    if (
        len(norm.split()) >= 3
        and not has_product_buy_browse_intent(norm)
        and not is_product_taste_opinion_query(norm)
        and not re.search(
            r"\b(?:co ban|ban khong|ban chay|noi bat|goi y|tu van|tot cho|cho be|tre em|nguoi gia|quy cach|dong thung|bao nhieu|gia|mua|dat|lay|chot|len don|dat don|dat hang|dat gium|dat giup|dat dum|xac nhan don|so sanh|khac nhau|khac gi|chi tiet|thanh phan|dung tich|mau so|mau thu|mau\s+[1-9]|kieng ngot|kieng duong|duong huyet|tieu duong|khui nap|mo nap|ngam nuoc|mau nao|loai nao|sp nao|san pham nao|cong ty|tru so|dia chi|hotline|email|mst|ma so thue|giam doc|thanh lap)\b",
            norm,
        )
    ):
        from app.qa_rag import search_qa_hybrid

        rag_hits = search_qa_hybrid(text, qa_list)
        if rag_hits:
            return rag_hits[0][0], "hybrid_rag", round(rag_hits[0][1], 1)

    return None, "none", 0.0


def _match_product_exact(text: str, norm: str, products: list[dict[str, Any]]) -> list[dict[str, Any]]:
    digits_only = re.sub(r"\D+", "", text or "")
    hits: list[dict[str, Any]] = []
    for p in products:
        sku_norm = p["sku"].lower()
        bc = re.sub(r"\s+", "", str(p.get("barcode") or "").strip()).lower()
        sku_ok = bool(sku_norm and re.search(rf"\b{re.escape(sku_norm)}\b", norm))
        bc_ok = bool(len(bc) >= 6 and (bc in norm or (digits_only and bc in digits_only)))
        if sku_ok or bc_ok:
            hits.append(p)
    return hits


# Token chung không dùng để chấm điểm khớp tên (đại từ, đơn vị, từ nối).
_NAME_SCORE_STOPWORDS = {
    "cho", "anh", "chi", "em", "minh", "toi", "tui", "co", "chu", "bac",
    "la", "cua", "va", "voi", "nhu", "the", "nao", "bao", "nhieu", "gia",
    "khong", "duoc", "muon", "lay", "mua", "dat", "hop", "chen", "hu",
    "goi", "loc", "khay", "tho", "chai", "lon", "cai", "mon", "sp", "giup",
}


def _token_near(tok: str, other: str) -> bool:
    """Khớp token chấp nhận 1 ký tự lệch (thiếu dấu/typо) cho token đủ dài."""
    if tok == other:
        return True
    if len(tok) < 3 or len(other) < 3:
        return False
    if abs(len(tok) - len(other)) > 1:
        return False
    if len(tok) == len(other):
        return sum(a != b for a, b in zip(tok, other)) <= 1
    longer, shorter = (tok, other) if len(tok) > len(other) else (other, tok)
    return any(longer[:i] + longer[i + 1 :] == shorter for i in range(len(longer)))


def detect_inferred_audiences(norm: str) -> set[str]:
    """Suy luận nhóm đối tượng từ đồng nghĩa và độ tuổi (1-12 tuổi → trẻ em, 55-100 tuổi → người lớn tuổi)."""
    inferred = {
        canon
        for canon, phrases in AUDIENCE_SYNONYMS.items()
        if any(re.search(rf"\b{re.escape(ph)}\b", norm) for ph in phrases)
    }
    if re.search(r"\b(?:[1-9]|1[0-2])\s*tuoi\b", norm):
        inferred.add("tre em")
    if re.search(r"\b(?:5[5-9]|[6-9]\d|100)\s*(?:tuoi|t)\b", norm):
        inferred.add("nguoi lon tuoi")
    if "nguoi lon tuoi" in inferred:
        inferred.discard("nguoi lon")
    return inferred


def _expand_lazy_shorthand(norm: str) -> str:
    """Mở rộng viết tắt lười gõ phổ biến của khách Việt (r nho -> rong nho, y sao -> yen sao, k duong -> khong duong)."""
    out = re.sub(r"\br\s+nho\b", "rong nho", norm)
    out = re.sub(r"\by\s+sao\b", "yen sao", out)
    out = re.sub(r"\bk\s+duong\b", "khong duong", out)
    return out


def match_products_3_levels(
    text: str, products: list[dict[str, Any]], limit: int = 5
) -> tuple[list[dict[str, Any]], str]:
    """Tìm tối đa 3-5 SKU phù hợp nhất theo 3 mức từ danh sách products trong SQLite."""
    norm = _expand_lazy_shorthand(normalize_text(text))
    if not norm or not products:
        return [], "none"
    # Câu chỉ nêu số lượng + đơn vị thuần (vd "6 hũ", "lấy 6 hũ", "5 gói") không có tên sản phẩm:
    # tránh khớp nhầm quy cách "(6 hũ)" trong tên các Lốc/Hộp quà để engine kế thừa đúng last_products.
    if re.fullmatch(
        r"(?:(?:cho|lay|mua|dat|chot)\s+)?(?:(?:anh|chi|em|minh|toi)\s+)?\d{1,3}\s*(?:hu|hop|goi|loc|khay|chen|tho|chai|lon|cai)(?:\s+(?:di|nha|nhe|em|e|a))?",
        norm,
    ):
        return [], "none"

    inferred_audiences = detect_inferred_audiences(norm)

    def matches_inferred_audience(product: dict[str, Any]) -> bool:
        if not inferred_audiences:
            return True
        user_tags = {
            normalize_text(str(tag).replace("_", " "))
            for tag in (product.get("target_users") or [])
        }
        named_text = normalize_text(
            " ".join(
                [str(product.get("name", ""))]
                + [str(s) for s in (product.get("synonyms") or [])]
            )
        )
        return any(
            audience in user_tags
            or any(
                re.search(rf"\b{re.escape(phrase)}\b", named_text)
                for phrase in AUDIENCE_SYNONYMS[audience]
            )
            for audience in inferred_audiences
        )

    # Mức 1: Khớp chính xác mã SKU hoặc barcode
    exact_hits = _match_product_exact(text, norm, products)
    if exact_hits:
        return exact_hits[:limit], "exact"

    # Quy cách khách nêu (hộp/chén/hũ/gói...) để ưu tiên đúng đơn vị đóng gói.
    _, req_unit = extract_explicit_qty_and_unit(norm)
    if not req_unit:
        m_unit = re.search(r"\b(hop|chen|hu|goi|loc|khay|tho|chai|lon)\b", norm)
        if m_unit:
            req_unit = m_unit.group(1)
    content_tokens = {
        t for t in re.findall(r"[a-z0-9]+", norm) if len(t) >= 2 and not t.isdigit()
    }
    meaningful_tokens = content_tokens - _NAME_SCORE_STOPWORDS
    if (
        not meaningful_tokens
        and not inferred_audiences
        and not re.search(r"\b(?:loc|khay|tho)\b", norm)
    ):
        return [], "none"

    # Mức 2: RapidFuzz trên tên sản phẩm & synonyms (tie-break theo token_sort_ratio để tên khớp đủ thắng tên ngắn)
    _distinctive_phrases = (
        "yen tuoi", "sua yen", "khay 4 hu", "khay mang co",
        "tho 800g", "goi zip", "4 hu",
        "hop qua yen", "rong nho tach nuoc", "thach thanh rong nho", "baby joy",
    )
    q_weights = re.findall(r"\b\d+(?:g|kg|ml)\b", norm)
    scored: list[tuple[float, float, dict[str, Any]]] = []
    prefer_plain_rong_nho = "rong nho" in norm and "thach" not in norm
    has_diacritics = bool(re.search(r"[à-ỹÀ-Ỹ]", text or ""))
    low = (text or "").lower()
    wants_sugar_free = any(
        k in norm
        for k in ("khong duong", "ko duong", "kieng duong", "an kieng", "tieu duong", "it ngot")
    )
    for p in products:
        name_norm = normalize_text(p.get("name", ""))
        cat_norm = normalize_text(p.get("category", ""))
        name_sim = (
            0.55 * fuzz.token_sort_ratio(norm, name_norm)
            + 0.45 * fuzz.token_set_ratio(norm, name_norm)
        )
        pool = [name_norm] + [
            normalize_text(s) for s in (p.get("synonyms") or [])
        ]
        best = 0.0
        best_sort = 0.0
        for cand in pool:
            if not cand or len(cand) < 3:
                continue
            if (
                "khong duong" in cand
                and not wants_sugar_free
                and not ("hop qua" in cand and re.search(r"\bhop qua\b", norm))
            ):
                continue
            cand_words = cand.split()
            if len(cand_words) <= 2:
                # Synonym <= 2 từ (như 'hộp quà', 'chè yến') phải khớp đủ nguyên từ để tránh partial_ratio khớp bừa.
                # Chấm 95 thay vì 100 để tên sản phẩm đầy đủ có thể thắng khi hòa.
                if all(re.search(rf"\b{re.escape(w)}\b", norm) for w in cand_words):
                    sc = 95.0
                else:
                    continue
                sort_sc = name_sim
            else:
                ts = fuzz.token_set_ratio(norm, cand)
                pr = (
                    fuzz.partial_ratio(norm, cand) * 0.92
                    if (len(cand) >= 12 and len(norm) >= 6)
                    else 0.0
                )
                sc = max(ts, pr)
                sort_sc = max(fuzz.token_sort_ratio(norm, cand), name_sim)
            if sc > best or (abs(sc - best) < 0.01 and sort_sc > best_sort):
                best = sc
                best_sort = sort_sc
        name_tokens = set(re.findall(r"[a-z0-9]+", name_norm))
        name_token_hits = sum(
            1
            for t in content_tokens
            if t not in _NAME_SCORE_STOPWORDS
            and any(_token_near(t, nt) for nt in name_tokens)
        )
        best_sort += min(8.0, 1.5 * name_token_hits)
        for ph in _distinctive_phrases:
            if ph == "yen tuoi" and has_diacritics and "tuổi" in low and "tươi" not in low:
                continue
            if re.search(rf"\b{re.escape(ph)}\b", norm) and re.search(rf"\b{re.escape(ph)}\b", name_norm):
                best = max(best, 90.0)
                best_sort = max(best_sort, fuzz.token_sort_ratio(norm, name_norm) + 10.0)
        if q_weights:
            for w in q_weights:
                if re.search(rf"\b{re.escape(w)}\b", name_norm):
                    best += 8.0
        if prefer_plain_rong_nho and "thach" in cat_norm:
            best -= 15.0
        if has_diacritics:
            if ("che yen" in cat_norm or "che yen" in name_norm) and "chè" not in low:
                best -= 35.0
            if "vi dau" in name_norm and ("đâu" in low or "đấu" in low) and "dâu" not in low:
                best -= 35.0
            if "yen tuoi" in name_norm and "tuổi" in low and "tươi" not in low:
                best -= 35.0
            if (
                ("rong nho" in name_norm or "rong nho" in cat_norm)
                and "nhỏ" in low
                and "nho" not in re.findall(r"[a-zà-ỹ]+", low)
            ):
                best -= 35.0
        # Vòng 1 fix: "hộp quà yến đường phèn DTNest" must prefer DT-YDP70HQ over "tứ vị" variant.
        if ("duong phen" in norm) and ("tu vi" not in norm) and ("tu vi" in name_norm):
            best -= 40.0
        if best >= 72.0:
            scored.append((best, best_sort, p))
    if inferred_audiences:
        audience_scored = [row for row in scored if matches_inferred_audience(row[2])]
        # Keep clear name matches when the catalog has no product tagged for the
        # requested audience (for example, rong nho for children).
        if audience_scored:
            scored = audience_scored
    if scored:
        if req_unit:
            req_unit_norm = normalize_text(req_unit)
            scored = [
                (
                    sc
                    + (
                        10.0
                        if normalize_text(infer_product_unit(p.get("name", ""))) == req_unit_norm
                        else -6.0
                    ),
                    sort_sc,
                    p,
                )
                for sc, sort_sc, p in scored
            ]
        scored.sort(key=lambda x: (-round(x[0], 1), -round(x[1], 1), x[2].get("stt", 0)))
        return [p for _, _, p in scored[:limit]], "expanded"

    # Mức 3: Khớp động theo nhóm hàng, thương hiệu & target_users (gồm đồng nghĩa đối tượng, kiểm tra nguyên từ)
    related_hits = []
    for p in products:
        cat_brand = [
            normalize_text(p.get("category", "")),
            normalize_text(p.get("brand", "")),
        ]
        user_tags = [
            normalize_text(str(t).replace("_", " "))
            for t in (p.get("target_users") or [])
        ]
        cat_match = any(
            t and len(t) >= 3 and re.search(rf"\b{re.escape(t)}\b", norm)
            for t in cat_brand
        )
        tag_match = any(
            t
            and (
                t in inferred_audiences
                or (len(t) >= 3 and re.search(rf"\b{re.escape(t)}\b", norm))
            )
            for t in user_tags
        )
        if (cat_match or tag_match) and matches_inferred_audience(p):
            related_hits.append(p)
    if related_hits:
        if len(related_hits) > limit and inferred_audiences:
            diverse: list[dict[str, Any]] = []
            seen_buckets: set[tuple[str, str]] = set()
            for p in related_hits:
                key = (normalize_text(p.get("brand", "")), normalize_text(p.get("category", "")))
                if key not in seen_buckets:
                    seen_buckets.add(key)
                    diverse.append(p)
                    if len(diverse) == limit:
                        return diverse, "related"
            for p in related_hits:
                if p not in diverse:
                    diverse.append(p)
                    if len(diverse) == limit:
                        break
            return diverse, "related"
        return related_hits[:limit], "related"

    # Mức 3b: Khớp theo danh từ gốc của nhóm hàng trong DB (VD: "mua yến", "giá của yến", "có yến chưng không")
    _generic_cat_roots = {"nuoc", "san", "pham", "hop", "goi", "thung", "chai", "combo", "qua", "tang"}
    cat_root_hits: list[dict[str, Any]] = []
    for p in products:
        cat_norm = normalize_text(p.get("category", ""))
        cat_tokens = cat_norm.split()
        if not cat_tokens:
            continue
        root = cat_tokens[0]
        if len(root) < 3 or root in _generic_cat_roots:
            continue
        if root == "che" and has_diacritics and "chè" not in low:
            continue
        if re.search(rf"\b{re.escape(root)}\b", norm):
            cat_root_hits.append(p)
    if cat_root_hits:
        diverse_root: list[dict[str, Any]] = []
        seen_rb: set[tuple[str, str]] = set()
        for p in cat_root_hits:
            k = (normalize_text(p.get("brand", "")), normalize_text(p.get("category", "")))
            if k not in seen_rb:
                seen_rb.add(k)
                diverse_root.append(p)
                if len(diverse_root) >= limit:
                    return diverse_root, "related"
        for p in cat_root_hits:
            if p not in diverse_root:
                diverse_root.append(p)
                if len(diverse_root) >= limit:
                    break
        return diverse_root, "related"

    # Fallback khám phá sản phẩm nổi bật -> lấy đại diện từng nhóm hàng trong DB
    if any(re.search(rf"\b{re.escape(h)}\b", norm) for h in FEATURED_QUERY_HINTS):
        featured: list[dict[str, Any]] = []
        seen_cats: set[str] = set()
        for p in products:
            cat = normalize_text(p.get("category", "")) or p.get("sku", "")
            if cat not in seen_cats:
                seen_cats.add(cat)
                featured.append(p)
                if len(featured) >= min(limit, 5):
                    break
        if featured:
            return featured, "related"

    return [], "none"


def match_products_with_scores(
    text: str, products: list[dict[str, Any]], limit: int = 3
) -> tuple[list[tuple[dict[str, Any], float]], str]:
    """Khớp sản phẩm kèm điểm số (ưu tiên cho luồng OCR ảnh: Exact Barcode/SKU -> RapidFuzz -> Tags)."""
    norm = normalize_text(text)
    if not norm or not products:
        return [], "none"
    # Câu chỉ nêu số lượng + đơn vị thuần (vd "6 hũ", "lấy 6 hũ", "5 gói") không có tên sản phẩm:
    # tránh khớp nhầm quy cách "(6 hũ)" trong tên các Lốc/Hộp quà để engine kế thừa đúng last_products.
    if re.fullmatch(
        r"(?:(?:cho|lay|mua|dat|chot)\s+)?(?:(?:anh|chi|em|minh|toi)\s+)?\d{1,3}\s*(?:hu|hop|goi|loc|khay|chen|tho|chai|lon|cai)(?:\s+(?:di|nha|nhe|em|e|a))?",
        norm,
    ):
        return [], "none"

    exact_hits = _match_product_exact(text, norm, products)
    if exact_hits:
        return [(p, 100.0) for p in exact_hits[:limit]], "exact"

    scored: list[tuple[float, dict[str, Any]]] = []
    for p in products:
        name = p.get("name", "")
        pool = [
            normalize_text(name),
        ] + [normalize_text(s) for s in (p.get("synonyms") or [])]
        best = 0.0
        for cand in pool:
            if not cand or len(cand) < 3:
                continue
            sc = 0.55 * fuzz.token_sort_ratio(norm, cand) + 0.45 * fuzz.token_set_ratio(norm, cand)
            if sc > best:
                best = sc
        if best >= 65.0:
            scored.append((best, p))
    if scored:
        scored.sort(key=lambda x: (-x[0], x[1].get("stt", 0)))
        return [(p, round(sc, 1)) for sc, p in scored[:limit]], "expanded"

    related_hits: list[tuple[dict[str, Any], float]] = []
    for p in products:
        tags = [
            normalize_text(p.get("category", "")),
            normalize_text(p.get("brand", "")),
        ] + [normalize_text(t.replace("_", " ")) for t in (p.get("target_users") or [])]
        if any(t and len(t) >= 3 and t in norm for t in tags):
            related_hits.append((p, 60.0))
    if related_hits:
        return related_hits[:limit], "related"

    return [], "none"


def route_message(text: str, qa_list: list[dict[str, Any]], products: list[dict[str, Any]]) -> dict[str, Any]:
    """Phân nhánh hội thoại theo dữ liệu thực tế trong SQLite (không hardcode mã Q&A hay SKU)."""
    raw_norm = normalize_text(text)
    norm = _expand_lazy_shorthand(raw_norm)
    if norm != raw_norm:
        text = norm
    trap_qa = [q for q in qa_list if q.get("is_trap") or q.get("category") == "cau_bay"]

    # 1. Chặn Prompt Injection
    inj_hit = _has_any(norm, INJECTION_KEYWORDS)
    if not inj_hit:
        raw_low = (text or "").lower()
        for pat in INJECTION_PATTERNS:
            m = re.search(pat, norm) or re.search(pat, raw_low)
            if m:
                inj_hit = m.group(0)
                break
    if inj_hit:
        qa_match, _, _ = match_qa_3_levels(text, trap_qa)
        return {
            "branch": "trap_off_topic",
            "sub_intent": "prompt_injection",
            "matched_level": "exact",
            "trigger": inj_hit,
            "qa_match": qa_match,
            "products": [],
        }

    # 2. Chặn bẫy chữa bệnh / so sánh đối thủ
    med_kw = _has_any(norm, MEDICAL_TRAP_KEYWORDS)
    med_pat = None
    if not med_kw:
        for pat in MEDICAL_TRAP_PATTERNS:
            m = re.search(pat, norm)
            if m:
                med_pat = m.group(0)
                break
    if med_kw or med_pat:
        qa_match, _, _ = match_qa_3_levels(text, trap_qa or qa_list)
        return {
            "branch": "trap_medical_competitor",
            "sub_intent": "medical_claim",
            "matched_level": "exact",
            "trigger": med_kw or med_pat or "medical_pattern",
            "qa_match": qa_match,
            "products": [],
        }

    if kw := _has_any(norm, COMPETITOR_TRAP_KEYWORDS):
        qa_match, _, _ = match_qa_3_levels(text, trap_qa or qa_list)
        return {
            "branch": "trap_medical_competitor",
            "sub_intent": "competitor_comparison",
            "matched_level": "exact",
            "trigger": kw,
            "qa_match": qa_match,
            "products": [],
        }

    # 3. Chuyển nhân viên / Mua sỉ / Khiếu nại / Phản ánh sau giao
    # Câu hỏi chính sách giả định trước khi mua ("lỡ bể vỡ dọc đường thì có đổi trả hoàn tiền không",
    # "nếu hàng lỗi đổi trả tính sao") KHÔNG phải khiếu nại sự cố thực tế -> để đi qua nhánh chính sách.
    _is_hypothetical_policy_q = bool(
        re.search(r"\b(?:lo|neu|gia su|truong hop)\b.*\b(?:thi|co|duoc|tinh sao|sao)\b", norm)
        and not re.search(r"\b(?:vua nhan|da nhan|hom qua|don cua|bi giao|giao thieu|giao sai|nhan hang bi)\b", norm)
    )
    handoff_kw = _has_any(norm, HANDOFF_KEYWORDS) or _is_active_complaint_handoff(norm)
    if handoff_kw and _is_hypothetical_policy_q and handoff_kw in {"be vo", "hoan tien", "doi tra", "hang loi", "active_complaint", "phan anh don hang"}:
        handoff_kw = None
    if handoff_kw:
        qa_match, qa_lv, _ = match_qa_3_levels(text, qa_list)
        if qa_match and (
            qa_lv == "hybrid_rag"
            or qa_match.get("category") in {"thong_tin_cong_ty", "cau_bay", "gia", "cach_dung_bao_quan"}
        ):
            qa_match = None
        return {
            "branch": "handoff",
            "sub_intent": "human_handoff",
            "matched_level": "exact",
            "trigger": handoff_kw,
            "qa_match": qa_match,
            "products": [],
        }

    # 3b. Hợp tác doanh nghiệp / B2B / OEM -> PKD. Câu khớp Q&A mua sỉ giữ nguyên
    # luồng exact-QA cũ để không cướp đáp án chuyên biệt (vd NL45 gia công OEM).
    if is_b2b_partnership_inquiry(norm):
        qa_match, _, _ = match_qa_3_levels(text, qa_list)
        if not (qa_match and qa_match.get("category") == "mua_si_ngoai_43_sku"):
            return {
                "branch": "handoff",
                "sub_intent": "b2b_partnership",
                "matched_level": "exact",
                "trigger": "Hợp tác doanh nghiệp / B2B",
                "qa_match": None,
                "products": [],
            }

    # 4. Bẫy ngoài lề đời thường (quét toàn bộ qa_list để khớp cả nhóm Tán gẫu không gắn is_trap)
    kw = _has_any(norm, OFF_TOPIC_KEYWORDS)
    if not kw and re.search(
        r"\b(?:viet|lam|sang tac)\b(?:\s+\w+){0,5}\s+\b(?:tho|bai tho|bai van|bai review|review|bai dang|bai viet|caption|code|van)\b",
        norm,
    ):
        kw = "creative_off_topic"
    if kw:
        qa_match, qa_level, _ = match_qa_3_levels(text, qa_list)
        return {
            "branch": "trap_off_topic",
            "sub_intent": "off_topic",
            "matched_level": qa_level if qa_match else "exact",
            "trigger": kw,
            "qa_match": qa_match,
            "products": [],
        }

    # 5. Hỏi tổng quan/đếm SKU: trả lời từ danh mục DB, không để LLM tự ước lượng.
    if catalog_query := _detect_catalog_query(norm, products):
        return {
            "branch": "product_catalog",
            "sub_intent": catalog_query["kind"],
            "matched_level": "exact",
            "qa_match": None,
            "products": catalog_query.get("products", []),
            "catalog_query": catalog_query,
        }

    # 6. Chào hỏi ngắn -> để ChatEngine ưu tiên greeting_text trong bot_identity.json
    is_live_check_greeting = len(norm.split()) <= 6 and bool(
        re.search(r"\b(?:co ai truc|co ai o day|co ai online|co ai khong|co ai ko)\b", norm)
        or re.fullmatch(r"h[uú]+(?:\s+(?:em|e|shop|ad|ơi|oi))?", (text or "").strip().lower())
    )
    if (
        norm in GREETING_KEYWORDS
        or (len(norm.split()) <= 4 and _has_any(norm, GREETING_KEYWORDS))
        or is_live_check_greeting
    ):
        qa_match, level, _ = match_qa_3_levels(text, qa_list)
        return {
            "branch": "company_qa",
            "sub_intent": "greeting",
            "matched_level": level if qa_match else "exact",
            "trigger": "greeting",
            "qa_match": qa_match if level == "exact" else None,
            "products": [],
        }

    # 7. Ý định đặt hàng (loại trừ câu hỏi giá, câu hỏi kênh/cách đặt hàng, OEM/in logo hoặc câu khớp thẳng Q&A)
    qa_match, qa_level, qa_score = match_qa_3_levels(text, qa_list)
    is_policy_qa_hit = bool(
        qa_match
        and (
            qa_level == "exact"
            or (
                qa_score >= 82.0
                and qa_match.get("category") in {"thong_tin_cong_ty", "mua_si_ngoai_43_sku", "giao_hang_doi_tra", "cau_bay"}
            )
        )
    )
    is_price_question = any(
        w in norm for w in ["bao nhieu", "gia sao", "gia nhiu", "bn", "tinh sao", "tinh bao nhieu", "khac gi"]
    )
    is_order_policy_question = (
        any(
            w in norm
            for w in (
                "co the dat", "cach dat", "huong dan dat",
                "dat hang qua dau", "dat hang o dau", "dat hang the nao",
                "dat hang truc tiep", "in logo", "gia cong",
            )
        )
        or bool(re.search(r"\boem\b", norm))
    )
    direct_qty_order = (
        "+" not in text
        and "tong" not in norm
        and bool(
            re.search(
                rf"(?:^|\s)dat\s+\d{{1,3}}\s*(?:{QTY_UNITS_PATTERN})\b",
                norm,
            )
        )
    )
    is_wish_dat_hang = bool(
        re.search(r"\b(?:đắt\s+hàng|bán\s+đắt)\b", (text or "").lower())
        or re.search(r"\b(?:chuc\s+shop|ban\s+dat\s+hang)\b", norm)
    )
    kw_order = None if is_wish_dat_hang else _has_any(norm, ORDER_TRIGGER_KEYWORDS)
    inferred_audiences = detect_inferred_audiences(norm)
    if (
        not is_price_question
        and not is_order_policy_question
        and not is_policy_qa_hit
        and not is_promo_inquiry(text, norm)
        and (kw_order or direct_qty_order)
    ):
        matched_prods, p_level = match_products_3_levels(text, products, limit=3)
        # Khách nói "muốn đặt/muốn mua cho con 5 tuổi / người già / làm quà..." nhưng chưa nêu rõ SKU hay số lượng:
        # chuyển sang tư vấn sản phẩm theo đúng đối tượng thay vì ép vào order_flow với last_products cũ.
        if not direct_qty_order and inferred_audiences and p_level in {"none", "related"}:
            rec_prods, rec_level = match_products_3_levels(text, products, limit=8)
            if rec_prods:
                return {
                    "branch": "product_price_recommend",
                    "sub_intent": "audience_consult",
                    "matched_level": rec_level,
                    "qa_match": None,
                    "products": rec_prods,
                }
        return {
            "branch": "order_flow",
            "sub_intent": "start_order",
            "matched_level": p_level if matched_prods else "exact",
            "trigger": kw_order or "direct_qty_order",
            "qa_match": None,
            "products": matched_prods,
        }

    # 7. Khớp Q&A 3 mức + Khớp sản phẩm 3 mức trên dữ liệu thực tế
    matched_prods, prod_level = match_products_3_levels(text, products, limit=8)

    if qa_match and qa_match.get("category") in {"gia", "tu_van_ngan_sach"}:
        return {
            "branch": "product_price_recommend",
            "sub_intent": qa_match["category"],
            "matched_level": qa_level,
            "score": qa_score,
            "qa_match": qa_match,
            "products": matched_prods,
        }

    if qa_match:
        is_protected_qa = (
            qa_level == "exact"
            or bool(qa_match.get("is_trap"))
            or qa_match.get("category") in {"thong_tin_cong_ty", "mua_si_ngoai_43_sku", "cau_bay"}
        )
        if not (
            matched_prods
            and not is_protected_qa
            and (has_product_buy_browse_intent(norm) or is_product_taste_opinion_query(norm))
        ):
            return {
                "branch": "company_qa",
                "sub_intent": qa_match.get("category", "qa"),
                "matched_level": qa_level,
                "score": qa_score,
                "qa_match": qa_match,
                "products": matched_prods,
            }

    if matched_prods:
        return {
            "branch": "product_price_recommend",
            "sub_intent": "product_lookup",
            "matched_level": prod_level,
            "qa_match": None,
            "products": matched_prods,
        }

    return {
        "branch": "company_qa",
        "sub_intent": "fallback_general",
        "matched_level": "none",
        "qa_match": None,
        "products": [],
    }
