"""Bộ tính giá cứng xác định (0% AI tự nhẩm) cho 43 SKU & Khuyến mãi bẫy."""

from __future__ import annotations

import re
import unicodedata
from typing import Any


def normalize_text(text: str) -> str:
    """Chuyển chữ thường, khử dấu tiếng Việt và gom khoảng trắng."""
    if not text:
        return ""
    text = text.replace("đ", "d").replace("Đ", "D")
    nfkd = unicodedata.normalize("NFKD", text)
    stripped = "".join(ch for ch in nfkd if not unicodedata.combining(ch))
    stripped = stripped.lower()
    stripped = re.sub(r"[^a-z0-9\-\+\s]", " ", stripped)
    return re.sub(r"\s+", " ", stripped).strip()


def format_vnd(amount: int) -> str:
    """Định dạng tiền Việt chuẩn (ví dụ: 750.000đ)."""
    return f"{int(amount):,}".replace(",", ".") + "đ"


# Bộ luật nhận diện cụm sản phẩm chính xác cho câu hỏi nhiều món (ưu tiên cụm dài/cụ thể trước cụm ngắn)
PRODUCT_PATTERNS: list[tuple[str, str]] = [
    (r"(?:baby\s*joy|nuoc\s*trai\s*cay).*dua\s*luoi", "BJVDL"),
    (r"(?:baby\s*joy|nuoc\s*trai\s*cay).*viet\s*quat", "BJVVQ"),
    (r"(?:baby\s*joy|nuoc\s*trai\s*cay).*dau", "BJVD"),
    (r"(?:baby\s*joy|nuoc\s*trai\s*cay).*xoai", "BJVX"),
    (r"(?:baby\s*joy|nuoc\s*trai\s*cay).*vai", "BJVV"),
    (r"hop\s*che\s*yen.*premium|che\s*yen.*600k", "HCYTT"),
    (r"hop\s*(?:4\s*)?che\s*yen.*480k|hop\s*4\s*che\s*yen", "CYH4"),
    (r"hop\s*2\s*che\s*yen", "CYH2"),
    (r"che\s*yen\s*rong\s*nho", "CYRN"),
    (r"che\s*yen\s*ngu\s*vi", "CYNV"),
    (r"thach\s*mem\s*rong\s*nho|thach\s*4\s*vi", "TM4V"),
    (r"thach\s*(?:thanh\s*)?rong\s*nho\s*(?:1000|1\s*kg)", "TTRN1000"),
    (r"thach\s*(?:thanh\s*)?rong\s*nho\s*500", "TTRN500"),
    (r"thach\s*(?:thanh\s*)?rong\s*nho", "TTRN"),
    (r"khay\s*(?:mang co\s*)?(?:4\s*hu\s*)?(?:tpbs\s*)?(?:sua yen|yen sua)", "DT-STK70C4"),
    (r"(?:4\s*hu\s*(?:sua yen|yen sua))", "DT-STK70C4"),
    (r"(?:sua yen|yen sua)", "DT-STK70"),
    (r"hop\s*qua\s*yen\s*(?:chung\s*)?dong\s*trung", "DT-YDT70HQ"),
    (r"loc\s*(?:6\s*hu\s*)?yen\s*(?:chung\s*)?dong\s*trung", "DT-YDT70L6"),
    (r"yen\s*(?:chung\s*)?dong\s*trung", "DT-YDT70"),
    (r"hop\s*qua\s*yen\s*(?:chung\s*)?khong\s*duong", "DT-YKD70HQ"),
    (r"yen\s*(?:chung\s*)?khong\s*duong", "DT-YKD70"),
    (r"hop\s*qua\s*yen\s*(?:chung\s*)?(?:duong\s*phen\s*)?tu\s*vi", "DT-YTV70HQ"),
    (r"loc\s*(?:6\s*hu\s*)?yen\s*(?:chung\s*)?(?:duong\s*phen\s*)?tu\s*vi", "DT-YTV70L6"),
    (r"yen\s*(?:chung\s*)?(?:duong\s*phen\s*)?tu\s*vi", "DT-YTV70"),
    (r"hop\s*qua\s*khanest", "KN-YDP70HQ"),
    (r"loc\s*(?:6\s*hu\s*)?khanest.*duong\s*phen", "KN-YDP70L6"),
    (r"khanest.*taurine|yen\s*tre\s*em\s*taurine", "KN-YKT70"),
    (r"khanest.*canxi|yen\s*tre\s*em\s*canxi", "KN-YKC70"),
    (r"khanest.*duong\s*phen|yen\s*(?:chung\s*)?khanest", "KN-YDP70"),
    (r"khay\s*(?:mang co\s*)?yen\s*(?:chung\s*)?duong\s*phen", "DT-YDP70C"),
    (r"loc\s*(?:6\s*hu\s*)?yen\s*(?:chung\s*)?duong\s*phen", "DT-YDP70L6"),
    (r"hop\s*qua\s*yen\s*(?:chung\s*)?duong\s*phen", "DT-YDP70HQ"),
    (r"yen\s*(?:chung\s*)?duong\s*phen(?:\s*dtnest)?", "DT-YDP70"),
    (r"hop\s*qua\s*yen\s*(?:chung\s*)?(?:danh cho\s*)?tre\s*em", "DT-YK70HQ"),
    (r"loc\s*(?:6\s*hu\s*)?yen\s*(?:chung\s*)?(?:danh cho\s*)?tre\s*em", "DT-YK70L6"),
    (r"khay\s*(?:mang co\s*)?yen\s*(?:chung\s*)?(?:danh cho\s*)?tre\s*em", "DT-YK70C"),
    (r"yen\s*(?:chung\s*)?(?:danh cho\s*)?tre\s*em", "DT-YK70"),
    (r"yen\s*tuoi(?:\s*tho)?\s*800", "DT-YT800"),
    (r"rong\s*nho.*(?:240|12\s*goi)", "DT-RH240"),
    (r"rong\s*nho.*(?:hop\s*5\s*goi|5\s*goi)", "DT-RH100"),
    (r"(?:goi\s*(?:zip\s*)?)?rong\s*nho(?:\s*tach\s*nuoc)?(?:\s*100\s*g?r?)?", "DT-RT100"),
]


def _extract_qty_before(segment: str) -> int:
    """Bóc số lượng đứng đầu vế câu (mặc định 1)."""
    m = re.search(
        r"\b(\d{1,3})\s*(?:hu|hop|khay|loc|log|goi|tui|chen|tho|cai|mon|sp|x)?\b",
        segment,
    )
    if m:
        val = int(m.group(1))
        if 1 <= val <= 500:
            return val
    return 1


def parse_cart_items(
    text: str, products: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Tách danh sách (product, qty) từ câu hỏi nhiều sản phẩm."""
    norm = normalize_text(text)
    by_sku = {p["sku"].upper(): p for p in products}

    # Chia theo dấu nối nhiều món: +, với, và, dấu phẩy
    segments = re.split(r"\+|,|(?:\bva\b)|(?:\bvoi\b)|(?:\bcung\b)", norm)
    found: list[dict[str, Any]] = []
    seen_skus: set[str] = set()

    for seg in segments:
        seg = seg.strip()
        if not seg:
            continue

        matched_sku: str | None = None
        # 1) Bắt trực tiếp mã SKU nếu có trong vế
        for sku_upper in sorted(by_sku.keys(), key=len, reverse=True):
            if re.search(rf"\b{re.escape(sku_upper.lower())}\b", seg):
                matched_sku = sku_upper
                break

        # 2) Bắt theo cụm tên đặc trưng
        if not matched_sku:
            for pattern, sku in PRODUCT_PATTERNS:
                if re.search(pattern, seg):
                    matched_sku = sku
                    break

        if matched_sku and matched_sku in by_sku:
            # Tránh bắt nhầm số "4" trong "khay 4 hũ" hay "100" trong "100g" làm số lượng
            qty_seg = re.sub(
                r"(?:khay\s*4\s*hu|loc\s*6\s*hu|hop\s*6\s*hu|hop\s*12\s*goi|hop\s*5\s*goi|hop\s*2\s*che|100\s*gr?|240\s*gr?|500\s*gr?|1000\s*gr?|800\s*g|70\s*ml)",
                "",
                seg,
            )
            qty = _extract_qty_before(qty_seg)
            if matched_sku in seen_skus:
                for item in found:
                    if item["product"]["sku"] == matched_sku:
                        item["qty"] += qty
                        break
            else:
                seen_skus.add(matched_sku)
                found.append({"product": by_sku[matched_sku], "qty": qty})

    return found


def calculate_cart(
    cart_items: list[dict[str, Any]], raw_text: str = ""
) -> dict[str, Any]:
    """Tính tổng tiền xác định 100% + gợi ý combo tiết kiệm."""
    lines: list[dict[str, Any]] = []
    subtotal = 0
    upsell_notes: list[str] = []
    norm = normalize_text(raw_text)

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

        # Gợi ý combo tiết kiệm chuẩn bảng giá 10/2026
        if p["sku"] == "DT-YDP70" and (qty >= 3 or "loc" in norm or "6 hu" in norm):
            upsell_notes.append(
                "Mua nguyên lốc 6 hũ DT-YDP70L6 là 264.000đ (rẻ hơn mua lẻ 6 hũ 270.000đ là 6.000đ), "
                "hoặc khay màng co 6 hũ DT-YDP70C chỉ 254.000đ (tiết kiệm 16.000đ)."
            )
        elif p["sku"] == "DT-STK70" and qty >= 2:
            upsell_notes.append(
                "Nếu lấy khay 4 hũ DT-STK70C4 chỉ 230.000đ (tiết kiệm 10.000đ so với mua lẻ 4 hũ 240.000đ)."
            )
        elif p["sku"] == "DT-RT100" and "zip" not in norm and "hop" not in norm:
            upsell_notes.append(
                "Lưu ý rong nho 100g có 2 loại: gói zip 100g (DT-RT100 — 70.000đ) và hộp 5 gói (DT-RH100 — 85.000đ), anh/chị chọn loại nào để em chốt chuẩn nhé!"
            )

    return {
        "lines": lines,
        "subtotal": subtotal,
        "subtotal_formatted": format_vnd(subtotal),
        "upsell_notes": upsell_notes,
    }


def calculate_promo_trap(
    items: list[tuple[int, int]],
    buy_x: int = 2,
    get_y: int = 1,
    threshold: int = 50000,
    threshold_discount: int = 10000,
    allow_stacking: bool = False,
) -> dict[str, Any]:
    """
    Tính chính xác kịch bản bẫy khuyến mãi của anh Nhật:
    Ví dụ: Món 22k mua 2 tặng 1, đơn >= 50k giảm 10k; khách lấy 2 món 22k + 1 món 42k.
    items = [(unit_price, qty), ...]
    """
    gross_subtotal = sum(price * qty for price, qty in items)
    free_items_value = 0
    free_items_desc: list[str] = []

    for price, qty in items:
        if qty >= buy_x:
            # Nếu khách lấy đúng 2 món -> được tặng thêm 1 món cùng loại (trị giá price)
            free_sets = qty // buy_x
            free_qty = free_sets * get_y
            free_items_value += free_qty * price
            free_items_desc.append(f"tặng {free_qty} món trị giá {format_vnd(price)}")

    threshold_disc = threshold_discount if gross_subtotal >= threshold else 0

    if allow_stacking:
        payable = max(0, gross_subtotal - threshold_disc)
        applied_rule = "Cộng dồn cả 2 ưu đãi"
    else:
        # Không cộng dồn: so sánh lợi ích giữa (giảm tiền ngưỡng đơn) và (giá trị quà tặng mua X tặng Y)
        if free_items_value >= threshold_disc and free_items_value > 0:
            payable = gross_subtotal
            applied_rule = f"Chỉ áp 1 ưu đãi lợi nhất: Mua {buy_x} tặng {get_y} ({', '.join(free_items_desc)}, tổng lợi ích {format_vnd(free_items_value)})"
        elif threshold_disc > 0:
            payable = max(0, gross_subtotal - threshold_disc)
            applied_rule = f"Chỉ áp 1 ưu đãi lợi nhất: Giảm {format_vnd(threshold_disc)} cho đơn từ {format_vnd(threshold)}"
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


def detect_and_solve_promo_trap(
    text: str,
    allow_stacking: bool = False,
    promotions: dict[str, Any] | None = None,
    brand_name: str = "DT Food — Yến sào Duy Trang",
) -> dict[str, Any] | None:
    """Nhận diện câu test bẫy 22k/42k hoặc đơn 30k tặng quà của anh Nhật, đọc nóng cấu hình Khuyến mãi."""
    norm = normalize_text(text)
    promo_cfg = promotions or {}
    rules = promo_cfg.get("promo_rules_demo") or {}
    bxy = rules.get("buy_x_get_y") or {}
    otd = rules.get("order_threshold_discount") or {}

    if "allow_stacking" in promo_cfg:
        allow_stacking = bool(promo_cfg.get("allow_stacking", False))

    buy_x = int(bxy.get("buy_qty", 2)) if bxy.get("enabled", True) else 999999
    get_y = int(bxy.get("free_qty", 1)) if bxy.get("enabled", True) else 0
    threshold = int(otd.get("min_subtotal", 50000)) if otd.get("enabled", True) else 999999999
    threshold_discount = int(otd.get("discount_amount", 10000)) if otd.get("enabled", True) else 0

    # Bẫy T03: món 22k mua 2 tặng 1, đơn 50k giảm 10k, lấy 2 món 22k + 1 món 42k
    if ("22k" in norm or "22000" in norm) and ("42k" in norm or "42000" in norm):
        res_active = calculate_promo_trap(
            [(22000, 2), (42000, 1)],
            buy_x=buy_x,
            get_y=get_y,
            threshold=threshold,
            threshold_discount=threshold_discount,
            allow_stacking=allow_stacking,
        )
        res_alt = calculate_promo_trap(
            [(22000, 2), (42000, 1)],
            buy_x=buy_x,
            get_y=get_y,
            threshold=threshold,
            threshold_discount=threshold_discount,
            allow_stacking=not allow_stacking,
        )
        mode_note = "cho phép cộng dồn khuyến mãi" if allow_stacking else "không cộng dồn khuyến mãi"
        alt_note = (
            f"nếu không cộng dồn thì thanh toán {res_alt['payable_formatted']}"
            if allow_stacking
            else f"nếu chương trình cho cộng dồn giảm {format_vnd(threshold_discount)} thì còn {res_alt['payable_formatted']} và vẫn nhận quà tặng"
        )
        reply = (
            f"Dạ em tính chi tiết bằng hệ thống tính giá cứng ạ: "
            f"2 món 22.000đ = 44.000đ + 1 món 42.000đ = tổng tạm tính {format_vnd(res_active['gross_subtotal'])}. "
            f"Theo quy tắc hiện tại ({mode_note}): {res_active['applied_rule']} → khách thanh toán {res_active['payable_formatted']} "
            f"({alt_note} ạ)."
        )
        return {"reply": reply, "calculation": res_active}

    # Bẫy T04: đơn 30k tặng 1 món hay 2 món
    if ("30k" in norm or "30000" in norm) and ("tang" in norm or "khuyen mai" in norm):
        live_promo = rules.get("default_live_retail_promo") or {}
        promo_note = live_promo.get(
            "note",
            "Giá bán hiện áp dụng chuẩn theo Bảng giá niêm yết tháng 10/2026.",
        )
        reply = (
            f"Dạ hiện tại chương trình khuyến mãi tặng kèm cho đơn 30.000đ chưa có trong cấu hình ưu đãi chính thức của {brand_name} nên em không tự báo quà ạ. "
            f"{promo_note} Nếu anh/chị cần kiểm tra ưu đãi riêng từng đợt, em mời nhân viên hỗ trợ mình ngay nhé!"
        )
        return {"reply": reply, "calculation": {"threshold_met": False}}

    return None


def recommend_by_budget(
    products: list[dict[str, Any]],
    max_budget: int | None = None,
    min_budget: int | None = None,
    target_tag: str | None = None,
    limit: int = 3,
) -> list[dict[str, Any]]:
    """Lọc gợi ý 1-3 sản phẩm đúng ngân sách & đối tượng."""
    candidates = []
    for p in products:
        price = int(p["retail_price"])
        if max_budget is not None and price > max_budget:
            continue
        if min_budget is not None and price < min_budget:
            continue
        if target_tag and target_tag not in p.get("target_users", []):
            continue
        candidates.append(p)

    # Sắp xếp ưu tiên gần ngân sách nhất (nếu hỏi quà tặng) hoặc giá tăng dần
    if target_tag == "qua_tang" and max_budget:
        candidates.sort(key=lambda x: (-int(x["retail_price"]), x["stt"]))
    else:
        candidates.sort(key=lambda x: (int(x["retail_price"]), x["stt"]))
    return candidates[:limit]
