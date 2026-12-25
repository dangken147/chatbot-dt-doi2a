"""Bộ tra cứu thuần túy gọn nhẹ cho Vision OCR (khớp SKU/barcode) và Q&A 3 tầng + Hybrid RAG."""

from __future__ import annotations

import re
from typing import Any

from rapidfuzz import fuzz

from app.pricing import normalize_text
from app.qa_rag import search_qa_hybrid

_QA_STOPWORDS = {
    "a", "an", "anh", "ban", "ben", "cac", "cai", "chi", "cho", "co", "cua",
    "da", "di", "do", "duoc", "e", "em", "gi", "ha", "hay", "ho", "hoi",
    "k", "kh", "khong", "ko", "la", "lam", "luon", "ma", "minh", "mot",
    "muon", "nao", "nay", "ne", "nha", "nhe", "nhi", "nhung", "noi", "o",
    "oi", "sao", "shop", "the", "thi", "toi", "tui", "tu", "v", "va", "vay",
    "ve", "voi", "xem",
}


def _has_meaningful_qa_overlap(norm_query: str, norm_cand: str) -> bool:
    q_toks = {t for t in norm_query.split() if len(t) >= 2 and t not in _QA_STOPWORDS}
    c_toks = {t for t in norm_cand.split() if len(t) >= 2 and t not in _QA_STOPWORDS}
    if not q_toks or not c_toks:
        return True
    return bool(q_toks & c_toks)


def match_qa_3_levels(
    text: str, qa_list: list[dict[str, Any]]
) -> tuple[dict[str, Any] | None, str, float]:
    """Khớp Q&A thuần túy: exact -> expanded (RapidFuzz) -> related tags -> hybrid_rag."""
    norm = normalize_text(text)
    if not norm or not qa_list:
        return None, "none", 0.0

    # 1. EXACT
    best_exact: tuple[dict[str, Any], float] | None = None
    for qa in qa_list:
        q_norm = normalize_text(qa.get("question") or "")
        if q_norm and q_norm == norm:
            best_exact = (qa, 120.0)
            break
        exact_kws = [normalize_text(k) for k in (qa.get("exact_keywords") or "").split("|") if k.strip()]
        for kw in exact_kws:
            if kw and (kw == norm or (len(kw) >= 4 and kw in norm)):
                score = 100.0 + min(len(kw), 30) * 0.5
                if not best_exact or score > best_exact[1]:
                    best_exact = (qa, score)
    if best_exact:
        return best_exact[0], "exact", round(best_exact[1], 1)

    # 2. EXPANDED (RapidFuzz)
    best_expanded: tuple[dict[str, Any], float] | None = None
    for qa in qa_list:
        is_trap = bool(qa.get("is_trap") or qa.get("category") == "cau_bay")
        min_thresh = 85.0 if is_trap else 76.0
        q_norm = normalize_text(qa.get("question") or "")
        if q_norm and len(q_norm) >= 3:
            q_score = 0.45 * fuzz.token_sort_ratio(norm, q_norm) + 0.55 * fuzz.token_set_ratio(norm, q_norm)
            if q_score >= max(78.0, min_thresh) and _has_meaningful_qa_overlap(norm, q_norm):
                if not best_expanded or q_score > best_expanded[1]:
                    best_expanded = (qa, q_score)
        kw_cands = [
            normalize_text(k) for k in (qa.get("expanded_keywords") or "").split("|") if k.strip()
        ] + [
            normalize_text(k) for k in (qa.get("exact_keywords") or "").split("|") if k.strip()
        ]
        for cand in kw_cands:
            if not cand or len(cand) < 3:
                continue
            len_ratio = min(len(norm), len(cand)) / max(len(norm), len(cand))
            ts = fuzz.token_set_ratio(norm, cand)
            t_sort = fuzz.token_sort_ratio(norm, cand)
            s_token = 0.45 * t_sort + 0.55 * ts if len_ratio < 0.55 else 0.25 * t_sort + 0.75 * ts
            if s_token >= min_thresh and _has_meaningful_qa_overlap(norm, cand):
                if not best_expanded or s_token > best_expanded[1]:
                    best_expanded = (qa, s_token)
    if best_expanded:
        return best_expanded[0], "expanded", round(best_expanded[1], 1)

    # 3. RELATED TAGS
    best_related: tuple[dict[str, Any], int] | None = None
    for qa in qa_list:
        tags = [normalize_text(t.replace("_", " ")) for t in (qa.get("related_tags") or "").split("|") if t.strip()]
        overlap = sum(1 for tag in tags if tag and len(tag) >= 3 and re.search(rf"\b{re.escape(tag)}\b", norm))
        if overlap > 0 and (not best_related or overlap > best_related[1]):
            best_related = (qa, overlap)
    if best_related:
        return best_related[0], "related", float(best_related[1] * 35)

    # 4. HYBRID RAG (BM25 + Dense Subword Vector)
    if len(norm.split()) >= 3:
        rag_hits = search_qa_hybrid(text, qa_list)
        if rag_hits:
            return rag_hits[0][0], "hybrid_rag", round(rag_hits[0][1], 1)

    return None, "none", 0.0


def _match_product_exact(text: str, norm: str, products: list[dict[str, Any]]) -> list[dict[str, Any]]:
    digits_only = re.sub(r"\D+", "", text or "")
    hits: list[dict[str, Any]] = []
    for p in products:
        sku_norm = str(p.get("sku") or "").lower()
        bc = re.sub(r"\s+", "", str(p.get("barcode") or "").strip()).lower()
        sku_ok = bool(sku_norm and re.search(rf"\b{re.escape(sku_norm)}\b", norm))
        bc_ok = bool(len(bc) >= 6 and (bc in norm or (digits_only and bc in digits_only)))
        if sku_ok or bc_ok:
            hits.append(p)
    return hits


def match_products_with_scores(
    text: str, products: list[dict[str, Any]], limit: int = 3
) -> tuple[list[tuple[dict[str, Any], float]], str]:
    """Khớp sản phẩm kèm điểm số (dùng cho luồng OCR ảnh: Exact Barcode/SKU -> RapidFuzz -> Tags)."""
    norm = normalize_text(text)
    if not norm or not products:
        return [], "none"
    exact_hits = _match_product_exact(text, norm, products)
    if exact_hits:
        return [(p, 100.0) for p in exact_hits[:limit]], "exact"

    scored: list[tuple[float, dict[str, Any]]] = []
    for p in products:
        pool = [normalize_text(p.get("name") or "")] + [normalize_text(s) for s in (p.get("synonyms") or [])]
        best = max(
            (
                0.55 * fuzz.token_sort_ratio(norm, cand) + 0.45 * fuzz.token_set_ratio(norm, cand)
                for cand in pool
                if cand and len(cand) >= 3
            ),
            default=0.0,
        )
        if best >= 65.0:
            scored.append((best, p))
    if scored:
        scored.sort(key=lambda x: (-x[0], x[1].get("stt", 0)))
        return [(p, round(sc, 1)) for sc, p in scored[:limit]], "expanded"

    related_hits: list[tuple[dict[str, Any], float]] = []
    for p in products:
        tags = [normalize_text(p.get("category") or ""), normalize_text(p.get("brand") or "")] + [
            normalize_text(t.replace("_", " ")) for t in (p.get("target_users") or [])
        ]
        if any(t and len(t) >= 3 and t in norm for t in tags):
            related_hits.append((p, 60.0))
    if related_hits:
        return related_hits[:limit], "related"
    return [], "none"
