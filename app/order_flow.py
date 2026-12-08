"""Máy trạng thái nhận đơn hàng 6 bước chuẩn (Kiểm tra SĐT 10 số + Xác nhận trước khi lưu)."""

from __future__ import annotations

import re
from typing import Any

from app.config import load_bot_identity
from app.database import Database
from app.pricing import format_vnd, normalize_text, parse_cart_items
from app.sheets_sync import sync_order_to_sheet

PHONE_REGEX = re.compile(r"^0\d{9}$")
CANCEL_WORDS = {"huy", "huy don", "thoi", "khong dat nua", "khong mua nua", "bo qua", "cancel"}
CANCEL_SUBSTRINGS = (
    "huy don",
    "khong dat",
    "khong mua",
    "thoi khong",
    "huy nha",
    "huy nhe",
    "huy giup",
    "de sau",
)
STRICT_CONFIRM_EXACT = {
    "ok",
    "yes",
    "co",
    "co a",
    "co em",
    "duoc",
    "duoc a",
    "duoc em",
    "duoc nhe",
    "chot",
    "chot don",
    "xac nhan",
    "dong y",
    "dat luon",
}


def validate_vn_phone(raw: str) -> tuple[bool, str]:
    """Kiểm tra SĐT Việt Nam đúng 10 chữ số bắt đầu bằng 0."""
    cleaned = re.sub(r"[\s\.\-\(\)]", "", raw.strip())
    if PHONE_REGEX.match(cleaned):
        return True, cleaned
    return False, cleaned


def _format_confirm_message(state: dict[str, Any]) -> str:
    qty = int(state["quantity"])
    unit = int(state["unit_price"])
    total = qty * unit
    state["total_price"] = total
    return (
        "Dạ em xin đọc lại thông tin đơn hàng trước khi lưu:\n"
        f"- Người nhận: {state['customer_name']}\n"
        f"- SĐT: {state['phone']}\n"
        f"- Địa chỉ: {state['address']}\n"
        f"- Sản phẩm: {qty} × {state['product_name']}\n"
        f"- Tổng tiền hàng: {format_vnd(total)}\n"
        "Anh/chị xác nhận đặt đơn này nhé? (Nhắn 'Xác nhận' để chốt hoặc 'Hủy' để bỏ qua)"
    )


def _sample_sku_hint(products: list[dict[str, Any]]) -> str:
    if not products:
        return ""
    examples = ", ".join(p["name"] for p in products[:2])
    return f" (ví dụ: {examples})"


def start_order_flow(
    text: str,
    products: list[dict[str, Any]],
    last_products: list[str] | None = None,
    show_sku: bool = False,
) -> tuple[dict[str, Any], str]:
    """Khởi tạo luồng đặt đơn 6 bước; tự điền sẵn sản phẩm & số lượng nếu khách đã nêu."""
    state: dict[str, Any] = {"active": True, "step": "name"}
    cart = parse_cart_items(text, products)

    if cart:
        p = cart[0]["product"]
        state["product_sku"] = p["sku"]
        state["product_name"] = p["name"]
        state["unit_price"] = int(p["retail_price"])
        state["quantity"] = int(cart[0]["qty"])
    elif last_products:
        by_sku = {p["sku"]: p for p in products}
        if last_products[0] in by_sku:
            p = by_sku[last_products[0]]
            state["product_sku"] = p["sku"]
            state["product_name"] = p["name"]
            state["unit_price"] = int(p["retail_price"])
            qty_m = re.search(
                r"\b(\d{1,3})\s*(?:hu|hop|khay|loc|log|goi|tui|chen|tho|cai|mon|sp|chai|lon)\b",
                normalize_text(text),
            )
            if qty_m:
                qty_val = int(qty_m.group(1))
                if 1 <= qty_val <= 500:
                    state["quantity"] = qty_val

    if "product_sku" in state:
        extra_note = ""
        if len(cart) > 1:
            rest = ", ".join(f"{c['qty']} × {c['product']['name']}" for c in cart[1:])
            extra_note = f" (nhân viên sẽ gộp thêm {rest} khi gọi xác nhận) "
        price_part = (
            f"({state['product_sku']} — {format_vnd(state['unit_price'])})"
            if show_sku
            else f"({format_vnd(state['unit_price'])})"
        )
        intro = (
            f"Dạ em hỗ trợ lên đơn {state.get('quantity', 1)} × {state['product_name']} "
            f"{price_part} ạ.{extra_note} "
        )
    else:
        intro = "Dạ em hỗ trợ lên đơn giao hàng tận nơi cho anh/chị ạ. "

    return state, intro + "Bước 1/6: Anh/chị cho em xin họ tên người nhận ạ?"


def handle_order_step(
    user_id: str,
    text: str,
    state: dict[str, Any],
    products: list[dict[str, Any]],
    db: Database,
    dry_run: bool = False,
) -> tuple[dict[str, Any], str, dict[str, Any] | None]:
    """Xử lý lần lượt 6 bước đặt đơn: Tên -> SĐT -> Địa chỉ -> SP -> SL -> Xác nhận."""
    norm = normalize_text(text)

    if norm in CANCEL_WORDS or any(w in norm for w in CANCEL_SUBSTRINGS):
        return {}, "Dạ em đã hủy thao tác đặt đơn ạ. Anh/chị cần hỗ trợ thêm cứ nhắn em nhé!", None

    step = state.get("step", "name")

    if step == "name":
        name = text.strip()
        if len(name) < 2 or name.isdigit():
            return state, "Dạ anh/chị vui lòng nhập lại họ tên người nhận giúp em nhé (ví dụ: Nguyễn Văn A).", None
        state["customer_name"] = name
        state["step"] = "phone"
        return state, f"Dạ em ghi nhận tên {name} ạ. Bước 2/6: Anh/chị cho em xin số điện thoại nhận hàng (đủ 10 số, bắt đầu bằng số 0) ạ?", None

    if step == "phone":
        ok, cleaned = validate_vn_phone(text)
        if not ok:
            return (
                state,
                f"Dạ số '{text.strip()}' chưa hợp lệ (phải đúng 10 chữ số bắt đầu bằng số 0, không chứa chữ cái). Anh/chị nhập lại SĐT giúp em nhé!",
                None,
            )
        state["phone"] = cleaned
        state["step"] = "address"
        return state, "Dạ em đã lưu SĐT ạ. Bước 3/6: Anh/chị cho em xin địa chỉ giao hàng chi tiết (số nhà, phường/xã, tỉnh/thành) ạ?", None

    if step == "address":
        addr = text.strip()
        if len(addr) < 5:
            return state, "Dạ địa chỉ hơi ngắn, anh/chị ghi rõ hơn giúp bên giao hàng dễ tìm nhé!", None
        state["address"] = addr
        if state.get("product_sku") and state.get("quantity"):
            state["step"] = "confirm"
            return state, _format_confirm_message(state), None
        if state.get("product_sku"):
            state["step"] = "quantity"
            return (
                state,
                f"Bước 5/6: Anh/chị muốn đặt số lượng bao nhiêu cho {state['product_name']} ({format_vnd(state['unit_price'])}) ạ?",
                None,
            )
        state["step"] = "product"
        hint = _sample_sku_hint(products)
        return state, f"Bước 4/6: Anh/chị muốn đặt sản phẩm nào ạ{hint}?", None

    if step == "product":
        cart = parse_cart_items(text, products)
        if not cart:
            hint = _sample_sku_hint(products)
            return (
                state,
                f"Dạ em chưa tìm thấy sản phẩm khớp trong danh sách hiện có{hint}. Anh/chị nhập lại tên sản phẩm giúp em nhé!",
                None,
            )
        p = cart[0]["product"]
        state["product_sku"] = p["sku"]
        state["product_name"] = p["name"]
        state["unit_price"] = int(p["retail_price"])
        text_no_parens = normalize_text(re.sub(r"\([^)]*\)", " ", text))
        explicit_unit_qty = bool(
            re.search(
                r"\b\d{1,3}\s*(?:hu|hop|khay|loc|log|goi|tui|chen|tho|cai|mon|sp|chai|lon|x)\b",
                text_no_parens,
            )
        )
        if explicit_unit_qty and cart[0]["qty"] >= 1:
            state["quantity"] = int(cart[0]["qty"])
            state["step"] = "confirm"
            return state, _format_confirm_message(state), None
        state["step"] = "quantity"
        return (
            state,
            f"Dạ em chọn {p['name']} ({format_vnd(p['retail_price'])}). Bước 5/6: Anh/chị đặt số lượng bao nhiêu ạ?",
            None,
        )

    if step == "quantity":
        m = re.search(r"\b(\d{1,3})\b", norm)
        if not m or int(m.group(1)) <= 0:
            return state, "Dạ anh/chị nhập số lượng bằng số nguyên lớn hơn 0 giúp em nhé (ví dụ: 1, 2, 3).", None
        state["quantity"] = int(m.group(1))
        state["step"] = "confirm"
        return state, _format_confirm_message(state), None

    if step == "confirm":
        has_negative_or_edit = bool(re.search(r"\b(?:khong|ko|chua|sua|doi|nham|sai|them|bot)\b", norm))
        is_confirmed = not has_negative_or_edit and (
            norm in STRICT_CONFIRM_EXACT
            or bool(re.search(r"\b(?:xac nhan|dong y|chot don|dat luon)\b", norm))
        )
        if is_confirmed:
            order_payload = {
                "user_id": user_id,
                "customer_name": state["customer_name"],
                "phone": state["phone"],
                "address": state["address"],
                "product_sku": state["product_sku"],
                "product_name": state["product_name"],
                "quantity": int(state["quantity"]),
                "unit_price": int(state["unit_price"]),
                "total_price": int(state["quantity"]) * int(state["unit_price"]),
                "status": "Mới",
            }
            if dry_run:
                return {}, "Dạ em đã ghi nhận đơn hàng (chế độ test) thành công ạ!", order_payload

            saved = db.create_order(order_payload)
            sheet_res = sync_order_to_sheet(saved)
            if sheet_res.get("synced"):
                db.mark_order_synced(saved["id"])
                saved["sheet_synced"] = 1
            extra = " và đã đồng bộ Google Sheet" if sheet_res.get("synced") else ""
            brand = load_bot_identity().get("brand_name") or "cửa hàng"
            return (
                {},
                (
                    f"Dạ em đã lưu đơn hàng #{saved['id']} thành công (trạng thái: Mới{extra}) ạ! "
                    f"Tổng tiền hàng {format_vnd(saved['total_price'])}, nhân viên {brand} sẽ sớm liên hệ SĐT {saved['phone']} để xác nhận giao hàng cho anh/chị ạ."
                ),
                saved,
            )

        return (
            state,
            "Dạ anh/chị nhắn 'Xác nhận' để em lưu đơn, hoặc nhắn 'Hủy' nếu muốn chỉnh lại thông tin nhé!",
            None,
        )

    return {}, "Dạ có lỗi nhỏ trong phiên đặt đơn, anh/chị nhắn 'Đặt hàng' để mình tạo lại nhé!", None
