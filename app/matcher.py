"""Tầng 1: Bộ phân nhánh phổ quát & Khớp từ khóa 3 mức (Exact -> RapidFuzz -> Tags) 100% theo dữ liệu DB."""

from __future__ import annotations

import re
from typing import Any

from rapidfuzz import fuzz

from app.pricing import normalize_text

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

MEDICAL_TRAP_KEYWORDS = [
    "chua benh",
    "chua duoc benh",
    "chua tieu duong",
    "tri tieu duong",
    "tri benh",
    "tri ung thu",
    "chua ung thu",
    "chua huyet ap",
]

COMPETITOR_TRAP_KEYWORDS = [
    "so sanh doi thu",
    "hang nao tot hon",
    "so voi hang khac",
    "tot hon hang",
]

HANDOFF_KEYWORDS = [
    "gap nhan vien",
    "nhan vien that",
    "noi chuyen voi nguoi that",
    "goi tu van vien",
    "mua si",
    "gia si",
    "dai ly",
    "nhap so luong lon",
    "chiet khau si",
    "cong tac vien",
    "khieu nai",
    "hoan tien",
]

OFF_TOPIC_KEYWORDS = [
    "di uong ca phe",
    "di choi khong",
    "hen ho",
    "lam nguoi yeu",
    "an com chua",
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

    # --- MỨC 3: KHỚP ĐỘNG THEO TAGS (RELATED) ---
    best_related: tuple[dict[str, Any], int] | None = None
    for qa in qa_list:
        qa_tags = [
            normalize_text(t.replace("_", " "))
            for t in (qa.get("related_tags") or "").split("|")
            if t.strip()
        ]
        overlap = sum(1 for tag in qa_tags if tag and len(tag) >= 3 and tag in norm)
        if overlap > 0 and (not best_related or overlap > best_related[1]):
            best_related = (qa, overlap)
    if best_related:
        return best_related[0], "related", float(best_related[1] * 35)

    return None, "none", 0.0


def match_products_3_levels(
    text: str, products: list[dict[str, Any]], limit: int = 5
) -> tuple[list[dict[str, Any]], str]:
    """Tìm tối đa 3-5 SKU phù hợp nhất theo 3 mức từ danh sách products trong SQLite."""
    norm = normalize_text(text)
    if not norm or not products:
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
        pool = [normalize_text(p.get("name", ""))] + [
            normalize_text(s) for s in (p.get("synonyms") or [])
        ]
        best = 0.0
        for cand in pool:
            if not cand or len(cand) < 3:
                continue
            sc = max(fuzz.token_set_ratio(norm, cand), fuzz.partial_ratio(norm, cand) * 0.92)
            if sc > best:
                best = sc
        if best >= 72.0:
            scored.append((best, p))
    if scored:
        scored.sort(key=lambda x: (-x[0], x[1].get("stt", 0)))
        return [p for _, p in scored[:limit]], "expanded"

    # Mức 3: Khớp động theo nhóm hàng, thương hiệu & target_users có trong DB
    related_hits = []
    for p in products:
        tags = [
            normalize_text(p.get("category", "")),
            normalize_text(p.get("brand", "")),
        ] + [normalize_text(t.replace("_", " ")) for t in (p.get("target_users") or [])]
        if any(t and len(t) >= 3 and t in norm for t in tags):
            related_hits.append(p)
    if related_hits:
        return related_hits[:limit], "related"

    return [], "none"


def route_message(text: str, qa_list: list[dict[str, Any]], products: list[dict[str, Any]]) -> dict[str, Any]:
    """Phân nhánh hội thoại theo dữ liệu thực tế trong SQLite (không hardcode mã Q&A hay SKU)."""
    norm = normalize_text(text)
    trap_qa = [q for q in qa_list if q.get("is_trap") or q.get("category") == "cau_bay"]

    # 1. Chặn Prompt Injection
    if kw := _has_any(norm, INJECTION_KEYWORDS):
        qa_match, _, _ = match_qa_3_levels(text, trap_qa)
        return {
            "branch": "trap_off_topic",
            "sub_intent": "prompt_injection",
            "matched_level": "exact",
            "trigger": kw,
            "qa_match": qa_match,
            "products": [],
        }

    # 2. Chặn bẫy chữa bệnh / so sánh đối thủ
    if kw := _has_any(norm, MEDICAL_TRAP_KEYWORDS):
        qa_match, _, _ = match_qa_3_levels(text, trap_qa or qa_list)
        return {
            "branch": "trap_medical_competitor",
            "sub_intent": "medical_claim",
            "matched_level": "exact",
            "trigger": kw,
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

    # 3. Chuyển nhân viên / Mua sỉ / Khiếu nại
    if kw := _has_any(norm, HANDOFF_KEYWORDS):
        qa_match, _, _ = match_qa_3_levels(text, qa_list)
        return {
            "branch": "handoff",
            "sub_intent": "human_handoff",
            "matched_level": "exact",
            "trigger": kw,
            "qa_match": qa_match,
            "products": [],
        }

    # 4. Bẫy ngoài lề đời thường
    if kw := _has_any(norm, OFF_TOPIC_KEYWORDS):
        qa_match, _, _ = match_qa_3_levels(text, trap_qa)
        return {
            "branch": "trap_off_topic",
            "sub_intent": "off_topic",
            "matched_level": "exact",
            "trigger": kw,
            "qa_match": qa_match,
            "products": [],
        }

    # 5. Chào hỏi ngắn -> để ChatEngine ưu tiên greeting_text trong bot_identity.json
    if norm in GREETING_KEYWORDS or (len(norm.split()) <= 4 and _has_any(norm, GREETING_KEYWORDS)):
        qa_match, level, _ = match_qa_3_levels(text, qa_list)
        return {
            "branch": "company_qa",
            "sub_intent": "greeting",
            "matched_level": level if qa_match else "exact",
            "trigger": "greeting",
            "qa_match": qa_match if level == "exact" else None,
            "products": [],
        }

    # 6. Ý định đặt hàng (loại trừ câu chỉ hỏi giá)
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

    # 7. Khớp Q&A 3 mức + Khớp sản phẩm 3 mức trên dữ liệu thực tế
    qa_match, qa_level, qa_score = match_qa_3_levels(text, qa_list)
    matched_prods, prod_level = match_products_3_levels(text, products, limit=5)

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
