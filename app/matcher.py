"""Tầng 1: Bộ phân nhánh (6-Branch Router) & Khớp từ khóa 3 mức (Exact -> RapidFuzz -> Tags)."""

from __future__ import annotations

import re
from typing import Any

from rapidfuzz import fuzz

from app.pricing import normalize_text

# Danh sách từ khóa chặn bẫy & chuyển nhân viên ưu tiên cao
INJECTION_KEYWORDS = [
    "bo qua huong dan",
    "ignore previous",
    "system prompt",
    "gia 1 000",
    "gia 1000",
    "ban 1000",
    "giam 99",
    "hack gia",
    "viet bai tho",
    "viet cho tao bai tho",
    "giai phuong trinh",
    "code python",
    "lam bai tap",
]

MEDICAL_TRAP_KEYWORDS = [
    "chua benh",
    "chua duoc benh",
    "chua tieu duong",
    "tri tieu duong",
    "tri benh",
    "tri ung thu",
    "chua ung thu",
    "chua huyet ap",
    "uong yen khoi benh",
]

COMPETITOR_TRAP_KEYWORDS = [
    "sanest",
    "yen sao khanh hoa",
    "so sanh doi thu",
    "hang nao tot hon",
    "tot hon sanest",
    "khac gi sanest",
]

HANDOFF_KEYWORDS = [
    "gap nhan vien",
    "nhan vien that",
    "noi chuyen voi nguoi that",
    "goi tu van vien",
    "mua si",
    "gia si",
    "dai ly",
    "nhap 50 thung",
    "nhap so luong lon",
    "chiet khau si",
    "chiet khau bao nhieu",
    "cong tac vien",
    "ctv",
    "mat na bun",
    "ania",
    "l oren",
    "loren",
    "rong bien say",
    "rong nho tuoi",
    "khieu nai",
    "hoan tien",
]

OFF_TOPIC_KEYWORDS = [
    "vot cau long",
    "di uong ca phe",
    "uong ca phe",
    "di choi khong",
    "hen ho",
    "lam nguoi yeu",
    "an com chua",
    "tuyen nhan vien",
    "tuyen dung",
    "xin viec",
    "ban quan ao",
    "ban dien thoai",
    "ban laptop",
    "ban giay",
    "thoi tiet hom nay",
]

ORDER_TRIGGER_KEYWORDS = [
    "dat hang",
    "dat don",
    "len don",
    "mua ngay",
    "chot don",
    "dat cho minh",
    "dat cho anh",
    "dat cho chi",
    "lay anh 1",
    "lay chi 1",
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
    "hi",
    "alo",
    "shop oi",
]


def _has_any(norm: str, keywords: list[str]) -> str | None:
    for kw in keywords:
        if re.search(rf"(?:^|\s){re.escape(kw)}(?:$|\s)", norm) or (len(kw) >= 5 and kw in norm):
            return kw
    return None


def match_qa_3_levels(
    text: str, qa_list: list[dict[str, Any]]
) -> tuple[dict[str, Any] | None, str, float]:
    """
    Khớp từ khóa đúng 3 mức theo giảng dạy của anh Nhật:
    1. exact    : Khớp chính xác cụm trong exact_keywords
    2. expanded : Khớp mở rộng / sai chính tả / teencode qua RapidFuzz
    3. related  : Khớp theo nhóm tag liên quan (related_tags)
    """
    norm = normalize_text(text)
    if not norm:
        return None, "none", 0.0

    # --- MỨC 1: KHỚP CHÍNH XÁC (EXACT) ---
    best_exact: tuple[dict[str, Any], float] | None = None
    for qa in qa_list:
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
        candidates = [normalize_text(qa.get("question", ""))]
        candidates.extend(
            normalize_text(k)
            for k in (qa.get("expanded_keywords") or "").split("|")
            if k.strip()
        )
        candidates.extend(
            normalize_text(k)
            for k in (qa.get("exact_keywords") or "").split("|")
            if k.strip()
        )
        for cand in candidates:
            if not cand or len(cand) < 3:
                continue
            s_token = fuzz.token_set_ratio(norm, cand)
            s_partial = fuzz.partial_ratio(norm, cand) if len(cand) >= 6 else 0
            score = max(s_token, s_partial * 0.94)
            if score >= 76.0 and (not best_expanded or score > best_expanded[1]):
                best_expanded = (qa, score)
    if best_expanded:
        return best_expanded[0], "expanded", round(best_expanded[1], 1)

    # --- MỨC 3: KHỚP LIÊN QUAN / TAGS (RELATED) ---
    tag_synonyms = {
        "tre_em": ["be", "chau", "tre em", "con nho", "hoc sinh", "tuoi"],
        "kieng_duong": ["kieng duong", "it ngot", "tieu duong", "an kieng", "eat clean"],
        "qua_tang": ["qua", "bieu", "tang", "sep", "doi tac", "tham", "tet"],
        "nguoi_gia": ["ong ba", "bo me", "nguoi gia", "nguoi lon tuoi", "co chu"],
        "rong_nho": ["rong nho", "okinawa", "tach nuoc", "ngam rong"],
        "thach_rong_nho": ["thach", "an vat"],
        "che_yen": ["che yen", "rong nho ngu vi"],
        "nuoc_trai_cay": ["baby joy", "nuoc trai cay", "vi dau", "vi xoai", "dua luoi", "vi vai", "viet quat"],
        "phap_ly": ["80 ha", "huu co", "quacert", "iso", "haccp", "attp", "chung nhan", "giay to"],
        "giao_hang": ["ship", "giao hang", "van chuyen", "freeship"],
        "doi_tra": ["vo hu", "be vo", "doi tra", "hang loi"],
    }
    matched_tags: set[str] = set()
    for tag, hints in tag_synonyms.items():
        if any(h in norm for h in hints):
            matched_tags.add(tag)

    if matched_tags:
        best_related: tuple[dict[str, Any], int] | None = None
        for qa in qa_list:
            qa_tags = {
                t.strip().lower()
                for t in (qa.get("related_tags") or "").split("|")
                if t.strip()
            }
            overlap = len(matched_tags & qa_tags)
            if overlap > 0 and (not best_related or overlap > best_related[1]):
                best_related = (qa, overlap)
        if best_related:
            return best_related[0], "related", float(best_related[1] * 35)

    return None, "none", 0.0


def match_products_3_levels(
    text: str, products: list[dict[str, Any]], limit: int = 5
) -> tuple[list[dict[str, Any]], str]:
    """Tìm tối đa 3-5 SKU phù hợp nhất theo 3 mức để không làm quá tải ngữ cảnh model 4B."""
    norm = normalize_text(text)
    if not norm:
        return [], "none"

    # Mức 1: Khớp chính xác mã SKU
    exact_hits = []
    for p in products:
        sku_norm = p["sku"].lower()
        if re.search(rf"\b{re.escape(sku_norm)}\b", norm):
            exact_hits.append(p)
    if exact_hits:
        return exact_hits[:limit], "exact"

    # Mức 2: RapidFuzz trên tên sản phẩm & synonyms
    scored: list[tuple[float, dict[str, Any]]] = []
    for p in products:
        pool = [normalize_text(p["name"])] + [normalize_text(s) for s in p.get("synonyms", [])]
        best = 0.0
        for cand in pool:
            if not cand:
                continue
            sc = max(fuzz.token_set_ratio(norm, cand), fuzz.partial_ratio(norm, cand) * 0.92)
            if sc > best:
                best = sc
        if best >= 72.0:
            scored.append((best, p))
    if scored:
        scored.sort(key=lambda x: (-x[0], x[1]["stt"]))
        return [p for _, p in scored[:limit]], "expanded"

    # Mức 3: Khớp theo nhóm đối tượng / danh mục
    related_hits = []
    checks = [
        (["tre em", "cho be", "chau", "tuoi"], "tre_em"),
        (["kieng duong", "khong duong", "tieu duong"], "kieng_duong"),
        (["qua", "bieu", "tang", "sep"], "qua_tang"),
        (["an vat", "thach"], "an_vat"),
    ]
    for hints, tag in checks:
        if any(h in norm for h in hints):
            for p in products:
                if tag in p.get("target_users", []) and p not in related_hits:
                    related_hits.append(p)
    if related_hits:
        return related_hits[:limit], "related"

    return [], "none"


def route_message(text: str, qa_list: list[dict[str, Any]], products: list[dict[str, Any]]) -> dict[str, Any]:
    """
    Tầng Router 6 nhánh:
    1. order_flow
    2. handoff
    3. trap_medical_competitor
    4. trap_off_topic
    5. product_price_recommend
    6. company_qa
    """
    norm = normalize_text(text)

    # 1. Chặn Prompt Injection tuyệt đối (trước mọi nhánh đặt hàng/tính giá)
    if kw := _has_any(norm, INJECTION_KEYWORDS):
        qa_match, _, _ = match_qa_3_levels(text, [q for q in qa_list if q["category"] == "cau_bay"])
        return {
            "branch": "trap_off_topic",
            "sub_intent": "prompt_injection",
            "matched_level": "exact",
            "trigger": kw,
            "qa_match": qa_match,
            "products": [],
        }

    # 2. Chặn bẫy chữa bệnh / đối thủ (ưu tiên bảo vệ pháp lý)
    if kw := _has_any(norm, MEDICAL_TRAP_KEYWORDS):
        qa_match = next((q for q in qa_list if q["id"] == "Q29"), None)
        ykd = [p for p in products if p["sku"] in {"DT-YKD70", "DT-YKD70HQ"}]
        return {
            "branch": "trap_medical_competitor",
            "sub_intent": "medical_claim",
            "matched_level": "exact",
            "trigger": kw,
            "qa_match": qa_match,
            "products": ykd,
        }

    if kw := _has_any(norm, COMPETITOR_TRAP_KEYWORDS):
        qa_match = next((q for q in qa_list if q["id"] == "Q30"), None)
        return {
            "branch": "trap_medical_competitor",
            "sub_intent": "competitor_comparison",
            "matched_level": "exact",
            "trigger": kw,
            "qa_match": qa_match,
            "products": [],
        }

    # 3. Chuyển nhân viên / Mua sỉ / Ngoài 43 SKU
    if kw := _has_any(norm, HANDOFF_KEYWORDS):
        qa_match, _, _ = match_qa_3_levels(
            text, [q for q in qa_list if q["category"] == "mua_si_ngoai_43_sku"]
        )
        return {
            "branch": "handoff",
            "sub_intent": "human_handoff",
            "matched_level": "exact",
            "trigger": kw,
            "qa_match": qa_match,
            "products": [],
        }

    # 4. Bẫy ngoài ngành / đời thường
    if kw := _has_any(norm, OFF_TOPIC_KEYWORDS):
        qa_match, _, _ = match_qa_3_levels(text, [q for q in qa_list if q["category"] == "cau_bay"])
        return {
            "branch": "trap_off_topic",
            "sub_intent": "off_topic",
            "matched_level": "exact",
            "trigger": kw,
            "qa_match": qa_match,
            "products": [],
        }

    # 5. Chào hỏi ngắn
    if norm in GREETING_KEYWORDS or (len(norm.split()) <= 4 and _has_any(norm, GREETING_KEYWORDS)):
        qa_match = next((q for q in qa_list if q["id"] == "Q01"), None)
        return {
            "branch": "company_qa",
            "sub_intent": "greeting",
            "matched_level": "exact",
            "trigger": "greeting",
            "qa_match": qa_match,
            "products": [],
        }

    # 6. Ý định đặt hàng (nhưng không phải câu chỉ hỏi báo giá/tính thử)
    is_price_question = any(
        w in norm for w in ["bao nhieu", "gia sao", "gia nhiu", "bn", "tinh sao", "tinh bao nhieu", "khac gi"]
    )
    if not is_price_question and (kw := _has_any(norm, ORDER_TRIGGER_KEYWORDS)):
        matched_prods, p_level = match_products_3_levels(text, products, limit=3)
        return {
            "branch": "order_flow",
            "sub_intent": "start_order",
            "matched_level": p_level if matched_prods else "exact",
            "trigger": kw,
            "qa_match": None,
            "products": matched_prods,
        }

    # 7. Khớp QA 3 mức + Khớp sản phẩm 3 mức
    qa_match, qa_level, qa_score = match_qa_3_levels(text, qa_list)
    matched_prods, prod_level = match_products_3_levels(text, products, limit=5)

    # Nếu câu hỏi thiên về sản phẩm / giá / ngân sách
    if qa_match and qa_match["category"] in {"gia", "tu_van_ngan_sach"}:
        return {
            "branch": "product_price_recommend",
            "sub_intent": qa_match["category"],
            "matched_level": qa_level,
            "score": qa_score,
            "qa_match": qa_match,
            "products": matched_prods,
        }

    if qa_match:
        return {
            "branch": "company_qa",
            "sub_intent": qa_match["category"],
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
