"""Bộ tra cứu thuần túy gọn nhẹ cho Vision OCR (khớp SKU/barcode/tên sản phẩm)."""

from __future__ import annotations

import re
from typing import Any

from rapidfuzz import fuzz

from app.pricing import normalize_text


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
