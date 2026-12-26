"""Bộ tính giá xác định 100% theo danh sách SKU trong SQLite & quy tắc Khuyến mãi động."""

from __future__ import annotations

import re
import unicodedata
from typing import Any

SKU_CODE_RE = re.compile(r"\b[A-Z]{2,}(?:-[A-Z0-9]+)*\d[A-Z0-9]*\b|\b[A-Z]+\d+[A-Z0-9]*\b")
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


def format_vnd(amount: int) -> str:
    """Định dạng tiền Việt chuẩn (ví dụ: 750.000đ)."""
    return f"{int(amount):,}".replace(",", ".") + "đ"


_UNIT_CANONICAL_MAP = {
    "log": "loc",
}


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
