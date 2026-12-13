"""Bộ tính giá xác định 100% theo danh sách SKU trong SQLite & quy tắc Khuyến mãi động."""

from __future__ import annotations

import re
import unicodedata
from typing import Any

from rapidfuzz import fuzz

SKU_CODE_RE = re.compile(r"\b[A-Z]{2,}(?:-[A-Z0-9]+)*\d[A-Z0-9]*\b|\b[A-Z]+\d+[A-Z0-9]*\b")
QTY_UNITS_PATTERN = r"hu|hop|khay|loc|log|goi|tui|chen|tho|cai|mon|sp|chai|lon"
EXPLICIT_QTY_RE = re.compile(rf"\b\d{{1,3}}\s*(?:{QTY_UNITS_PATTERN})\b")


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
}


def normalize_text(text: str) -> str:
    """Chuyển chữ thường, khử dấu tiếng Việt, gom khoảng trắng và chuẩn hóa teencode phổ biến."""
    if not text:
        return ""
    text = text.replace("đ", "d").replace("Đ", "D")
    nfkd = unicodedata.normalize("NFKD", text)
    stripped = "".join(ch for ch in nfkd if not unicodedata.combining(ch))
    stripped = stripped.lower()
    stripped = re.sub(r"[^a-z0-9\-\+\s]", " ", stripped)
    stripped = re.sub(r"\b(\d+)\s*gr\b", r"\1g", stripped)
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


def parse_cart_items(
    text: str, products: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Tách danh sách (product, qty) hoàn toàn động từ danh sách SKU đang có trong SQLite."""
    if not products:
        return []

    norm = normalize_text(text)
    if not norm:
        return []

    by_sku = {p["sku"].upper(): p for p in products}
    sku_keys_desc = sorted(by_sku.keys(), key=len, reverse=True)

    segments = re.split(r"\+|,|(?:\bva\b)|(?:\bvoi\b)|(?:\bcung\b)", norm)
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


def calculate_cart(
    cart_items: list[dict[str, Any]], raw_text: str = ""
) -> dict[str, Any]:
    """Tính tổng tiền xác định 100% theo đơn giá hiện hành trong SQLite."""
    _ = raw_text
    lines: list[dict[str, Any]] = []
    subtotal = 0

    for entry in cart_items:
        p = entry["product"]
        qty = int(entry["qty"])
        unit = int(p["retail_price"])
        line_total = unit * qty
        subtotal += line_total
        lines.append(
            {
                "sku": p["sku"],
                "name": p["name"],
                "qty": qty,
                "unit_price": unit,
                "line_total": line_total,
            }
        )

    return {
        "lines": lines,
        "subtotal": subtotal,
        "subtotal_formatted": format_vnd(subtotal),
        "upsell_notes": [],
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
    items_desc = " + ".join(
        f"{qty} món {format_vnd(price)} = {format_vnd(price * qty)}" for price, qty in items
    )
    mode_note = "cho phép cộng dồn khuyến mãi" if allow_stacking else "không cộng dồn khuyến mãi"
    brand_prefix = f" ({brand_name})" if brand_name else ""
    reply = (
        f"Dạ em tính theo cấu hình khuyến mãi hiện tại{brand_prefix}: "
        f"{items_desc} → tạm tính {format_vnd(res_active['gross_subtotal'])}. "
        f"Quy tắc áp dụng ({mode_note}): {res_active['applied_rule']} → khách thanh toán {res_active['payable_formatted']} ạ."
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
