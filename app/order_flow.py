"""Máy trạng thái nhận đơn hàng 6 bước chuẩn (Kiểm tra SĐT 10 số + Xác nhận trước khi lưu)."""

from __future__ import annotations

import re
import unicodedata
from typing import Any

from app.config import load_bot_identity
from app.database import Database
from app.pricing import (
    QTY_UNITS_PATTERN,
    build_sku_upsell_offer,
    format_upsell_pitch,
    format_vnd,
    get_sku_promo,
    infer_product_unit,
    normalize_text,
    parse_cart_items,
    strip_pack_spec_phrases,
)
from app.sheets_sync import sync_order_to_sheet
from app.pronoun import detect_proxy_order_signal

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
    "chot di",
    "ok chot di",
    "chot don",
    "xac nhan",
    "dong y",
    "dat luon",
    "ok dung het roi",
    "dung het roi",
    "uk",
    "uh",
    "uhm",
    "gui di",
    "gui di e",
    "gui di em",
    "giao di",
    "giao di e",
    "giao di em",
    "trien di",
    "trien di e",
}

PENDING_CART_CONFIRM_EXACT = STRICT_CONFIRM_EXACT | {
    "oke",
    "okie",
    "ok nha",
    "ok em",
    "ok shop",
    "chot luon",
    "lay luon",
    "dat",
    "vang",
    "da",
}


def validate_vn_phone(raw: str) -> tuple[bool, str]:
    """Kiểm tra SĐT Việt Nam đúng 10 chữ số bắt đầu bằng 0."""
    cleaned = re.sub(r"[\s\.\-\(\)]", "", raw.strip())
    if PHONE_REGEX.match(cleaned):
        return True, cleaned
    return False, cleaned


_CHANGE_LEAD_RE = re.compile(
    r"^(?:à|a|thôi|thoi|ờ|o|đổi\s*ý|doi\s*y|mình|minh|muốn|muon|lấy|lay|chọn|chon|thay|đổi|doi)\b[\s,:\-]*",
    flags=re.IGNORECASE,
)


_QTY_UNIT_TOKENS = {
    "hu", "hop", "khay", "loc", "log", "goi", "tui", "chen", "tho", "cai",
    "mon", "sp", "chai", "lon", "lo", "ml", "g", "gr", "kg", "l", "x",
    "san", "pham", "lay", "chon", "doi", "qua", "thanh", "thay", "bang",
    "muon", "minh", "em", "anh", "chi", "cho", "voi", "cung", "va", "mot", "hai",
}


def _content_tokens(norm_text: str) -> set[str]:
    toks = set(re.findall(r"[a-z0-9]+", norm_text or ""))
    return {
        t
        for t in toks
        if t not in _QTY_UNIT_TOKENS
        and not t.isdigit()
        and not re.fullmatch(r"\d+(?:ml|g|l|kg)", t)
    }


def _cart_has_product_tokens(segment: str, cart: list[dict[str, Any]]) -> bool:
    """True chỉ khi vế câu chứa token định danh sản phẩm thật (tên/thương hiệu/synonym).

    Chặn cụm trơ như \u201c5 hộp\u201d/\u201c-5 hộp\u201d bị fuzzy-match sang SKU không liên quan.
    """
    seg_toks = _content_tokens(normalize_text(segment))
    if not seg_toks:
        return False
    for item in cart:
        p = item.get("product") or {}
        pool = [p.get("sku", ""), p.get("name", "")] + list(p.get("synonyms") or [])
        for cand in pool:
            if seg_toks & _content_tokens(normalize_text(str(cand))):
                return True
    return False


def pick_cart_by_brand(
    text: str, cart: list[dict[str, Any]], products: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Khóa thương hiệu khi khách ghi rõ đúng 1 thương hiệu (DTNest/KhaNest/Okinawa...)."""
    if not cart:
        return cart
    norm = normalize_text(text)
    brands = {normalize_text(p.get("brand") or "") for p in products if p.get("brand")}
    mentioned = [
        b for b in brands if b and re.search(rf"\b{re.escape(b)}\b", norm)
    ]
    if len(mentioned) != 1:
        return cart
    brand = mentioned[0]
    preferred = [
        c for c in cart if normalize_text((c.get("product") or {}).get("brand") or "") == brand
    ]
    if not preferred:
        # Cart parser chọn nhầm thương hiệu khác: bóc lại trong tập con đúng thương hiệu.
        subset = [p for p in products if normalize_text(p.get("brand") or "") == brand]
        reparsed = parse_cart_items(text, subset)
        if reparsed:
            return reparsed
        return cart
    first = preferred[0]
    if cart[0] is first:
        return cart
    return [first] + [c for c in cart if c is not first]


def _items_from_cart(cart: list[dict[str, Any]]) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for c in cart:
        p = c["product"]
        items.append(
            {
                "sku": p["sku"],
                "name": p["name"],
                "unit_price": int(p["retail_price"]),
                "quantity": int(c.get("qty") or 1),
            }
        )
    return items


def _state_total(state: dict[str, Any]) -> int:
    items = state.get("items") or []
    if items:
        return sum(int(i["quantity"]) * int(i["unit_price"]) for i in items)
    return int(state.get("quantity") or 1) * int(state.get("unit_price") or 0)


def _apply_cart_to_state(state: dict[str, Any], cart: list[dict[str, Any]]) -> None:
    """Ghi cart vào state: giữ khóa cũ của item đầu + 'items' đầy đủ khi đặt nhiều món."""
    if not cart:
        return
    items = _items_from_cart(cart)
    if len(items) > 1:
        state["items"] = items
    else:
        state.pop("items", None)
    first = items[0]
    state["product_sku"] = first["sku"]
    state["product_name"] = first["name"]
    state["unit_price"] = first["unit_price"]
    state["quantity"] = first["quantity"]
    state["total_price"] = _state_total(state)


def merge_cart_into_state(state: dict[str, Any], cart: list[dict[str, Any]]) -> None:
    """Gộp thêm món mới (hoặc cộng dồn SL cùng SKU) vào đơn đang đặt thay vì xóa sạch giỏ cũ."""
    if not cart:
        return
    existing: list[dict[str, Any]] = []
    if state.get("items"):
        existing = [dict(i) for i in state["items"]]
    elif state.get("product_sku"):
        existing = [
            {
                "sku": state["product_sku"],
                "name": state.get("product_name", ""),
                "unit_price": int(state.get("unit_price") or 0),
                "quantity": int(state.get("quantity") or 1),
            }
        ]
    new_items = _items_from_cart(cart)
    by_sku = {i["sku"]: i for i in existing}
    for ni in new_items:
        if ni["sku"] in by_sku:
            by_sku[ni["sku"]]["quantity"] = min(500, int(by_sku[ni["sku"]]["quantity"]) + int(ni["quantity"]))
        else:
            existing.append(ni)
            by_sku[ni["sku"]] = ni
    if len(existing) > 1:
        state["items"] = existing
    else:
        state.pop("items", None)
    first = existing[0]
    state["product_sku"] = first["sku"]
    state["product_name"] = first["name"]
    state["unit_price"] = first["unit_price"]
    state["quantity"] = first["quantity"]
    state["total_price"] = _state_total(state)


def cart_display_name(state: dict[str, Any]) -> str:
    """Tên hiển thị đơn hàng: giữ nguyên tên SP khi 1 món, liệt kê đủ món khi nhiều món."""
    items = state.get("items") or []
    if len(items) > 1:
        return "; ".join(f"{i['quantity']} × {i['name']}" for i in items)
    return str(state.get("product_name") or "")


def parse_product_change(text: str, products: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Bóc sản phẩm khi khách đổi ý giữa chừng, kể cả khi cùng tin nhắn có SĐT/địa chỉ."""
    segment = re.split(
        r"\b(?:sđt|sdt|phone|điện\s*thoại|dien\s*thoai|địa\s*chỉ|dia\s*chi|dc)\b",
        text or "",
        maxsplit=1,
        flags=re.IGNORECASE,
    )[0]
    while True:
        cleaned = _CHANGE_LEAD_RE.sub("", segment).strip(" ,.-")
        if cleaned == segment:
            break
        segment = cleaned
    cart = parse_cart_items(segment, products)
    if cart and not _cart_has_product_tokens(segment, cart):
        return []
    return cart


def _format_order_item_lines(
    state: dict[str, Any], promotions: dict[str, Any] | None = None
) -> str:
    items = state.get("items") or []
    rows = (
        items
        if len(items) > 1
        else [
            {
                "sku": state.get("product_sku", ""),
                "name": state.get("product_name", ""),
                "quantity": int(state.get("quantity") or 1),
                "unit_price": int(state.get("unit_price") or 0),
            }
        ]
    )
    out: list[str] = []
    for it in rows:
        qty = int(it["quantity"])
        name = str(it["name"])
        unit_lbl = infer_product_unit(name)
        qty_str = f"{qty} {unit_lbl}" if unit_lbl != "sản phẩm" else f"{qty} ×"
        line_total = qty * int(it.get("unit_price") or 0)
        out.append(f"- {qty_str} {name}: {format_vnd(line_total)}")
        rule = get_sku_promo(str(it.get("sku") or ""), promotions)
        if rule:
            buy_qty = int(rule.get("buy_qty") or 0)
            free_qty = int(rule.get("free_qty") or 0)
            if buy_qty >= 1 and free_qty >= 1 and qty >= buy_qty:
                earned = (qty // buy_qty) * free_qty
                gift_type = str(rule.get("gift_type") or "same_sku").strip().lower()
                gift_unit = str(rule.get("gift_unit") or "gói cùng loại").strip()
                gift_txt = f"tặng {earned} {gift_unit}" if gift_type == "bonus_item" else f"tặng {earned} {unit_lbl} cùng loại"
                out.append(f"  + Ưu đãi: {gift_txt}")
    return "\n".join(out)


def _attach_hot_upsell_for_state(
    state: dict[str, Any], promotions: dict[str, Any] | None
) -> dict[str, Any] | None:
    """Gắn ưu đãi upsell 'hot' vào state (pending_upsell) nếu khách chưa từ chối."""
    if state.get("upsell_declined"):
        state.pop("pending_upsell", None)
        return None
    sku = str(state.get("product_sku") or "")
    qty = int(state.get("quantity") or 1)
    name = str(state.get("product_name") or "")
    price = int(state.get("unit_price") or 0)
    items = state.get("items") or []
    if items:
        first = items[0]
        sku = sku or str(first.get("sku") or "")
        qty = int(first.get("quantity") or qty)
        name = name or str(first.get("name") or "")
        price = price or int(first.get("unit_price") or 0)
    if not sku:
        state.pop("pending_upsell", None)
        return None
    offer = build_sku_upsell_offer(
        {"sku": sku, "name": name, "retail_price": price}, qty, promotions
    )
    if offer and offer.get("is_hot"):
        state["pending_upsell"] = offer
        return offer
    state.pop("pending_upsell", None)
    return None


def _format_confirm_message(
    state: dict[str, Any], promotions: dict[str, Any] | None = None
) -> str:
    total = _state_total(state)
    state["total_price"] = total
    product_lines = _format_order_item_lines(state, promotions=promotions)
    offer = _attach_hot_upsell_for_state(state, promotions)
    upsell_block = ""
    if offer:
        upsell_block = "\n\n" + format_upsell_pitch(offer, cta_mode="confirm")
        footer = (
            "Anh/chị có thể sửa thông tin (vd: 'sửa sđt ...', 'sửa địa chỉ ...') "
            "hoặc nhắn 'Hủy' nếu chưa chốt nhé!"
        )
    else:
        footer = (
            "Anh/chị nhắn 'Xác nhận' để chốt đơn, nhắn mục cần sửa "
            "(vd: 'sửa sđt ...', 'đổi 3 hộp', 'sửa địa chỉ ...') hoặc 'Hủy' nhé!"
        )
    return (
        "Dạ em gửi lại thông tin đơn hàng để anh/chị kiểm tra trước khi chốt:\n\n"
        "Thông tin nhận hàng:\n"
        f"- Người nhận: {state['customer_name']}\n"
        f"- SĐT: {state['phone']}\n"
        f"- Địa chỉ: {state['address']}\n\n"
        "Sản phẩm đặt mua:\n"
        f"{product_lines}\n"
        f"- Tổng tiền hàng: {format_vnd(total)} (chưa gồm phí ship)"
        f"{upsell_block}\n\n"
        f"{footer}"
    )


def _sample_sku_hint(products: list[dict[str, Any]]) -> str:
    if not products:
        return ""
    examples = ", ".join(p["name"] for p in products[:2])
    return f" (ví dụ: {examples})"


def _extract_qty_from_text(text: str) -> int | None:
    norm = strip_pack_spec_phrases(normalize_text(text))
    qty_m = re.search(
        rf"\b(\d{{1,3}})\s*(?:{QTY_UNITS_PATTERN}|lo|hũ|hộp)\b",
        norm,
    )
    if qty_m:
        qty_val = int(qty_m.group(1))
        if 1 <= qty_val <= 500:
            return qty_val
    return None


def _has_pronoun_ref(norm: str) -> bool:
    return bool(re.search(r"\b(cai do|cai nay|mau do|mau tren|mau nay|loai do|loai nay|san pham do|mon do|no|nay)\b", norm))


_NUMERIC_CHOICE_RE = re.compile(
    r"^(?:(?:chon|xem|lay|dat|chot|tinh)\s+)?(?:(?:so|mau|loai|cai|thu)\s+)?([1-9])$"
)


def parse_numeric_choice(text: str, count: int) -> int | None:
    """Trả về chỉ số 0-based (0..count-1) khi khách gõ tắt 1, 2, 3, 'số 2', 'chọn 2', 'đặt 2' (không kèm đơn vị/giá)."""
    if count <= 0 or not text:
        return None
    raw = text.strip().rstrip(".")
    raw_low = raw.lower()
    if (
        not raw
        or "%" in raw_low
        or "+" in raw_low
        or bool(re.search(r"\d\s*(?:k|đ|₫|đồng|dong|vnd)\b", raw_low))
    ):
        return None
    norm = normalize_text(raw)
    if not norm:
        return None
    m = _NUMERIC_CHOICE_RE.fullmatch(norm)
    if not m:
        return None
    idx = int(m.group(1)) - 1
    return idx if 0 <= idx < count else None


def parse_numeric_choices(text: str, count: int) -> list[int]:
    """Trả về danh sách chỉ số 0-based (giữ thứ tự, khử trùng) cho cả chọn 1 mẫu ('2', 'mẫu 2')
    lẫn chọn nhiều mẫu ('1,3', '1 và 3', 'mẫu 2 và 3', 'lên đơn cho anh mẫu 2 và 3 nhé')."""
    if count <= 0 or not text:
        return []
    single = parse_numeric_choice(text, count)
    if single is not None:
        return [single]
    raw = text.strip().rstrip(".")
    raw_low = raw.lower()
    if (
        not raw
        or "%" in raw_low
        or bool(re.search(r"0\d{8,10}", re.sub(r"[\s.\-]", "", raw_low)))
        or bool(re.search(r"\d\s*(?:k|đ|₫|đồng|dong|vnd)\b", raw_low))
    ):
        return []
    norm = normalize_text(raw)
    if not norm:
        return []
    # Không nhận nhầm số lượng kèm đơn vị (vd "2 hộp", "3 hũ", "5 gói") làm số thứ tự mẫu
    if re.search(rf"\b\d{{1,3}}\s*(?:{QTY_UNITS_PATTERN})\b", norm):
        return []
    # Trường hợp 1: Chuỗi ngắn chỉ gồm các số phân cách bằng dấu phẩy / '+' / 'và' / 'với' (vd "1,3", "1, 2, 3", "1 và 3")
    raw_no_space = re.sub(r"\s+", " ", raw_low).strip()
    is_pure_num_list = bool(
        re.fullmatch(
            r"(?:(?:mẫu|mau|số|so|loại|loai|chọn|chon|lấy|lay|đặt|dat)\s+)*[1-9](?:\s*(?:,|&|\+|và|va|với|voi|-)\s*(?:(?:mẫu|mau|số|so|loại|loai)\s+)?[1-9])+(?:\s+(?:đi|di|nha|nhé|nhe|ạ|a|em|e|shop))*",
            raw_no_space,
        )
    )
    # Trường hợp 2: Câu đặt hàng có cụm "mẫu/số/loại X và/với/, Y" (vd "lên đơn cho anh mẫu 2 và 3 nhé")
    m_phrase = re.search(
        r"\b(?:mẫu|mau|số|so|loại|loai)\s*([1-9](?:\s*(?:,|&|\+|và|va|với|voi)\s*(?:(?:mẫu|mau|số|so|loại|loai)\s*)?[1-9])+)\b",
        raw_low,
    )
    if not is_pure_num_list and not m_phrase:
        m_single_phrase = re.search(
            r"\b(?:mẫu|mau|số|so|loại|loai)\s*(?:số|so|thứ|thu)?\s*([1-9])\b",
            raw_low,
        )
        if m_single_phrase:
            idx_s = int(m_single_phrase.group(1)) - 1
            return [idx_s] if 0 <= idx_s < count else []
        return []
    target_str = m_phrase.group(1) if m_phrase else raw_no_space
    nums = [int(d) - 1 for d in re.findall(r"\b([1-9])\b", target_str)]
    unique_valid: list[int] = []
    for idx in nums:
        if 0 <= idx < count and idx not in unique_valid:
            unique_valid.append(idx)
    return unique_valid if len(unique_valid) >= 2 else []


def _format_order_start_intro(
    state: dict[str, Any],
    show_sku: bool = False,
    promotions: dict[str, Any] | None = None,
) -> str:
    """Tạo câu mở đầu lên đơn dùng chung cho start_order_flow và start_order_from_cart."""
    if "product_sku" not in state:
        return "Dạ em hỗ trợ lên đơn giao tận nơi ạ.\n\n"
    items = state.get("items") or []
    if len(items) > 1:
        item_lines = "\n".join(
            f"- {i['quantity']} {infer_product_unit(i['name'])} {i['name']}: {format_vnd(int(i['quantity']) * int(i['unit_price']))}"
            for i in items
        )
        return (
            f"Dạ em lên đơn gồm:\n{item_lines}\n"
            f"- Tổng tiền hàng: {format_vnd(_state_total(state))}\n\n"
        )
    unit_lbl = infer_product_unit(state["product_name"])
    qty = int(state.get("quantity", 1))
    qty_str = f"{qty} {unit_lbl}" if unit_lbl != "sản phẩm" else f"{qty} ×"
    sku_prefix = f"mã {state['product_sku']}, " if show_sku else ""
    unit_price = int(state["unit_price"])
    if qty >= 2:
        price_part = (
            f"({sku_prefix}{format_vnd(unit_price)}/{unit_lbl}, "
            f"tạm tính {format_vnd(qty * unit_price)})"
        )
    else:
        price_part = f"({sku_prefix}{format_vnd(unit_price)})"
    gift_part = ""
    rule = get_sku_promo(str(state.get("product_sku") or ""), promotions)
    if rule:
        buy_qty = int(rule.get("buy_qty") or 0)
        free_qty = int(rule.get("free_qty") or 0)
        if buy_qty >= 1 and free_qty >= 1 and qty >= buy_qty:
            earned = (qty // buy_qty) * free_qty
            if str(rule.get("gift_type") or "same_sku").strip().lower() == "bonus_item":
                gift_unit = str(rule.get("gift_unit") or "quà tặng").strip()
            else:
                gift_unit = f"{unit_lbl} cùng loại"
            gift_part = f" (ưu đãi: tặng {earned} {gift_unit})"
    intro = (
        f"Dạ em lên đơn {qty_str} {state['product_name']} "
        f"{price_part}{gift_part} ạ.\n\n"
    )
    offer = _attach_hot_upsell_for_state(state, promotions)
    if offer:
        intro += format_upsell_pitch(offer, cta_mode="question") + "\n\n"
    return intro


def start_order_flow(
    text: str,
    products: list[dict[str, Any]],
    last_products: list[str] | None = None,
    show_sku: bool = False,
    prefer_sku: str | None = None,
    promotions: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], str]:
    """Khởi tạo luồng đặt đơn 6 bước; tự điền sẵn sản phẩm & số lượng nếu khách đã nêu."""
    state: dict[str, Any] = {"active": True, "step": "name"}
    if detect_proxy_order_signal(text):
        state["is_proxy_order"] = True
    cart = parse_cart_items(text, products)
    norm = normalize_text(text)
    by_sku = {p["sku"]: p for p in products}
    wants_each_type = bool(re.search(r"\bmoi loai\b|\bmoi mau\b|\bca hai\b", norm))

    if wants_each_type and len(cart) < 2 and last_products and len(last_products) >= 2:
        # "mỗi loại" áp dụng cho toàn bộ tập SKU vừa hiển thị (tối đa 6 card), không cắt còn 2 mẫu.
        recent_skus = list(dict.fromkeys(last_products))
        pair = [by_sku[s] for s in recent_skus if s in by_sku]
        if len(pair) >= 2:
            qty_each = _extract_qty_from_text(text) or 1
            cart = [{"product": p, "qty": qty_each} for p in pair]

    if not cart and last_products and len(set(last_products)) > 1:
        candidates = [by_sku[sku] for sku in dict.fromkeys(last_products) if sku in by_sku]
        if len(candidates) > 1:
            num_idxs = parse_numeric_choices(text, len(candidates))
            if num_idxs:
                cart = [{"product": candidates[i], "qty": 1} for i in num_idxs]
            else:
                state["step"] = "choose_product"
                state["candidate_skus"] = [p["sku"] for p in candidates]
                choices = "\n".join(
                    f"{i}. {p['name']}: {format_vnd(int(p['retail_price']))}"
                    for i, p in enumerate(candidates, 1)
                )
                return (
                    state,
                    "Dạ em sẵn sàng lên đơn ạ. Em vừa gửi nhiều mẫu nên chưa tự chọn thay anh/chị:\n"
                    f"{choices}\n\nAnh/chị nhắn số (1, 2...), tên hoặc mã sản phẩm muốn đặt nhé!",
                )

    if cart:
        cart = pick_cart_by_brand(text, cart, products)
        # Brand disambiguation: "hộp quà ... DTNest" must not fall back to KhaNest just because
        # the cart parser saw the shared product-name synonyms first.
        if prefer_sku:
            pref = next((x for x in products if x.get("sku") == prefer_sku), None)
            if pref and normalize_text(pref.get("brand") or "") != normalize_text(
                cart[0]["product"].get("brand") or ""
            ):
                rest = [c for c in cart[1:] if c["product"]["sku"] != pref["sku"]]
                cart = [{"product": pref, "qty": cart[0]["qty"]}] + rest
        _apply_cart_to_state(state, cart)
    elif last_products:
        # resolve pronoun reference ("cái đó/mẫu trên...") or fallback to last mentioned product
        use_last = _has_pronoun_ref(norm) or not cart
        if use_last and last_products[0] in by_sku:
            p = by_sku[last_products[0]]
            state["product_sku"] = p["sku"]
            state["product_name"] = p["name"]
            state["unit_price"] = int(p["retail_price"])
            qty_val = _extract_qty_from_text(text)
            if qty_val:
                state["quantity"] = qty_val
            state["total_price"] = _state_total(state)
    if not state.get("product_sku"):
        state["step"] = "product"
        hint = _sample_sku_hint(products)
        return (
            state,
            f"Dạ em hỗ trợ lên đơn giao tận nơi ạ.\n\nAnh/chị muốn đặt sản phẩm nào bên em ạ{hint}?",
        )
    intro = _format_order_start_intro(state, show_sku, promotions)
    return state, intro + "Anh/chị cho em xin họ tên người nhận nhé?"


def start_order_from_cart(
    cart_items: list[dict[str, Any]],
    show_sku: bool = False,
    promotions: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], str]:
    """Khởi tạo luồng đặt đơn từ giỏ đã chốt giá (hard_pricing_cart)."""
    state: dict[str, Any] = {"active": True, "step": "name"}
    _apply_cart_to_state(state, cart_items)
    intro = _format_order_start_intro(state, show_sku, promotions)
    return state, intro + "Anh/chị cho em xin họ tên người nhận nhé?"


def _extract_phone(text: str) -> str | None:
    raw = text or ""
    # Loại bỏ cụm MST / mã số thuế trước khi quét SĐT để không lấy nhầm MST 10 số làm SĐT nhận hàng
    no_acc = unicodedata.normalize("NFD", raw.lower())
    no_acc = "".join(ch for ch in no_acc if unicodedata.category(ch) != "Mn").replace("đ", "d")
    cleaned = re.sub(
        r"(?:mst|ma\s+so\s+thue|ma\s+thue|vat)\s*(?:cong\s+ty\s*)?(?:minh|ben\s+anh|ben\s+em|cua\s+anh)?\s*[:#\-]?\s*\d(?:[\s.\-]?\d){8,12}",
        " ",
        no_acc,
        flags=re.IGNORECASE,
    )
    # Ưu tiên bắt 10 chữ số liên tiếp trước để không gộp SĐT với số nhà kế bên ("0901234567 12 Le Loi")
    m_direct = re.search(r"(?<!\d)(0\d{9})(?!\d)", cleaned)
    if m_direct:
        return m_direct.group(1)
    m = re.search(r"(?<!\d)(0\d{9})(?!\d)", re.sub(r"[\s\.\-\(\)]", "", cleaned))
    return m.group(1) if m else None


# =========================================================================
# ĐỊA CHỈ: thu thập tiệm tiến (1-shot nếu đủ, chỉ hỏi phần thiếu)
# =========================================================================
_VN_CITY_TERMS = tuple(
    sorted(
        {
            "ha noi", "hanoi", "tp hcm", "tphcm", "ho chi minh", "sai gon",
            "da nang", "hai phong", "can tho", "nha trang", "khanh hoa",
            "da lat", "lam dong", "quy nhon", "binh dinh", "vung tau",
            "ba ria", "phu quoc", "kien giang", "buon ma thuot", "dak lak",
            "thu duc", "bien hoa", "dong nai", "phan thiet", "binh thuan",
            "hue", "thua thien hue", "hoi an", "quang nam", "cam ranh",
            "ninh hoa", "dien khanh", "phan rang", "ninh thuan", "tuy hoa",
            "phu yen", "pleiku", "gia lai", "kon tum", "dak nong",
            "binh duong", "binh phuoc", "tay ninh", "long an", "tien giang",
            "my tho", "ben tre", "tra vinh", "vinh long", "dong thap",
            "an giang", "long xuyen", "hau giang", "soc trang", "bac lieu",
            "ca mau", "quang ngai", "quang binh", "quang tri", "ha tinh",
            "nghe an", "vinh", "thanh hoa", "ninh binh", "nam dinh",
            "thai binh", "ha nam", "hung yen", "hai duong", "quang ninh",
            "ha long", "bac ninh", "bac giang", "vinh phuc", "phu tho",
            "thai nguyen", "lang son", "cao bang", "bac kan", "tuyen quang",
            "ha giang", "lao cai", "yen bai", "son la", "dien bien",
            "lai chau", "hoa binh", "hcm", "hn", "dn", "sg",
        },
        key=lambda t: (-len(t.split()), -len(t)),
    )
)

_SKIP_HOUSE_NO_PHRASES = (
    "khong co so nha",
    "ko co so nha",
    "k co so nha",
    "khong nho so nha",
    "khong biet so nha",
    "chua co so nha",
    "nha khong co so",
    "bo qua so nha",
    "bo qua",
    "khong co",
    "khong biet",
)
_SKIP_HOUSE_NO_RE = re.compile(
    r"\b(?:" + "|".join(re.escape(p) for p in _SKIP_HOUSE_NO_PHRASES) + r")\b",
    re.IGNORECASE,
)
_ADDRESS_ESCAPE_RE = re.compile(
    r"\b(?:chi co vay|toi do goi|shipper goi|goi chi duong)\b", re.IGNORECASE
)

_WARD_RE = re.compile(
    r"(?<![A-Za-zÀ-ỹĐđ])(?:"
    r"(?:phường|phuong|xã|xa|thị\s+trấn|thi\s+tran|quận|quan|huyện|huyen|"
    r"thị\s+xã|thi\s+xa)\s*[A-Za-zÀ-ỹĐđ0-9][A-Za-zÀ-ỹĐđ0-9\s\-]{0,30}"
    r"|[pqh]\s*\d{1,2}(?:\s*[A-Za-zÀ-ỹĐđ0-9][A-Za-zÀ-ỹĐđ0-9\s\-]{0,20})?"
    r"|(?:tt|tx|[pqh])\s*\.\s*[A-Za-zÀ-ỹĐđ0-9][A-Za-zÀ-ỹĐđ0-9\s\-]{0,30}"
    r")",
    re.IGNORECASE,
)

_RAW_WORD_RE = re.compile(r"[A-Za-zÀ-ỹĐđ0-9]+")


def _raw_word_spans(raw: str) -> list[tuple[str, int, int]]:
    return [(m.group(0), m.start(), m.end()) for m in _RAW_WORD_RE.finditer(raw)]


def _phrase_span(
    raw: str, phrase: str, token_spans: list[tuple[str, int, int]] | None = None
) -> tuple[int, int] | None:
    """Tìm span ký tự của cụm từ đã chuẩn hóa trên chuỗi gốc (giữ nguyên dấu/hoa thường)."""
    toks = (phrase or "").split()
    if not toks:
        return None
    spans = token_spans if token_spans is not None else _raw_word_spans(raw)
    if not spans:
        return None
    norms = [normalize_text(s[0]) for s in spans]
    for i in range(len(spans) - len(toks) + 1):
        if norms[i : i + len(toks)] == toks:
            return spans[i][1], spans[i + len(toks) - 1][2]
    return None


def _overlaps(a: tuple[int, int] | None, b: tuple[int, int] | None) -> bool:
    return bool(a and b and a[0] < b[1] and b[0] < a[1])


def _extract_address_parts(raw: str, waiting_for: str = "any") -> dict[str, Any]:
    """Bóc detail/ward/city từ 1 câu địa chỉ, chấp nhận cả dạng không dấu phẩy."""
    text = (raw or "").strip()
    norm_text = normalize_text(text)
    token_spans = _raw_word_spans(text)
    result: dict[str, Any] = {
        "detail": "",
        "ward": "",
        "city": "",
        "detail_skipped": bool(_SKIP_HOUSE_NO_RE.search(norm_text)),
    }

    # 1. Ward có tiền tố rõ ràng (P./Q1/xã/phường/quận...)
    ward_span: tuple[int, int] | None = None
    ward_val = ""
    if m := _WARD_RE.search(text):
        ward_span = (m.start(), m.end())
        ward_val = text[m.start() : m.end()].strip(" ,.-")

    # 2. City: ưu tiên cụm dài nhất trong từ điển (ưu tiên xuất hiện sau cùng
    #    để "..., Nha Trang, Khánh Hòa" chọn đúng tỉnh/thành cuối câu).
    city_span: tuple[int, int] | None = None
    city_val = ""
    best: tuple[int, int, str] | None = None
    for term in _VN_CITY_TERMS:
        span = _phrase_span(text, term, token_spans)
        if not span:
            continue
        cand = (len(term.split()), span[0], term)
        if best is None or cand[:2] > best[:2]:
            best = cand
            city_span = span
            city_val = text[span[0] : span[1]]
    if city_span and ward_span:
        if _overlaps(city_span, ward_span):
            if city_span[1] == ward_span[1] and city_span[0] > ward_span[0]:
                # Ward regex tham lam nuốt cả thành phố ở cuối -> cắt đúng ranh giới.
                ward_span = (ward_span[0], city_span[0])
                ward_val = text[ward_span[0] : ward_span[1]].strip(" ,.-")
            else:
                city_span = None
                city_val = ""

    # 3. Bỏ cụm bỏ qua số nhà khỏi phần còn lại
    skip_spans: list[tuple[int, int]] = []
    for phrase in _SKIP_HOUSE_NO_PHRASES:
        span = _phrase_span(text, phrase, token_spans)
        if span:
            skip_spans.append(span)

    cut_spans = [s for s in (city_span, ward_span, *skip_spans) if s]
    remainder = text
    for start, end in sorted(cut_spans, key=lambda s: s[0], reverse=True):
        remainder = remainder[:start] + " " + remainder[end:]
    remainder = re.sub(r"[\s,.\-;:/]+", " ", remainder).strip()
    rem_has_letters = len(re.findall(r"[A-Za-zÀ-ỹĐđ]", remainder))
    purely_numeric = bool(remainder) and bool(re.fullmatch(r"[\d\s/.\-]+", remainder))

    city_present = bool(city_val)
    ward_present = bool(ward_val)
    detail_value = ""

    if not city_present and waiting_for == "city" and not purely_numeric:
        if len(re.findall(r"[A-Za-zÀ-ỹĐđ]", remainder)) >= 3:
            city_val = remainder
            city_present = True
            remainder = ""
            rem_has_letters = 0
    if not ward_present and waiting_for == "ward" and remainder and not purely_numeric:
        if len(remainder) >= 3 and rem_has_letters >= 2:
            ward_val = remainder
            ward_present = True
            remainder = ""
            rem_has_letters = 0
    if remainder and not purely_numeric and rem_has_letters >= 2:
        if waiting_for == "detail_or_ward" and result["detail_skipped"] and not ward_present:
            ward_val = remainder
            ward_present = True
        else:
            detail_value = remainder

    result["city"] = city_val.strip(" ,.-")
    result["ward"] = ward_val.strip(" ,.-")
    result["detail"] = detail_value.strip(" ,.-")
    return result


def _assemble_address(parts: dict[str, Any]) -> str:
    pieces = [
        str(parts.get(key) or "").strip(" ,.-")
        for key in ("detail", "ward", "city")
    ]
    pieces = [p for p in pieces if p]
    out: list[str] = []
    for i, piece in enumerate(pieces):
        npiece = normalize_text(piece)
        if any(i != j and npiece and npiece in normalize_text(other) for j, other in enumerate(pieces)):
            continue
        out.append(piece)
    return ", ".join(dict.fromkeys(out))


def _merge_address_input(
    state: dict[str, Any], raw: str
) -> tuple[bool, str | None]:
    """Gộp địa chỉ mới vào state; trả (đã_đủ, câu_hỏi_bổ_sung)."""
    norm_raw = normalize_text(raw)
    parts = dict(
        state.get("address_parts")
        or {
            "detail": "",
            "ward": "",
            "city": "",
            "detail_skipped": False,
            "asks": 0,
            "waiting_for": "any",
        }
    )
    had_prior = bool(
        parts.get("detail")
        or parts.get("ward")
        or parts.get("city")
        or parts.get("detail_skipped")
    )
    extracted = _extract_address_parts(raw, parts.get("waiting_for", "any"))
    for key in ("detail", "ward", "city"):
        if extracted.get(key):
            parts[key] = extracted[key]
    if extracted.get("detail_skipped"):
        parts["detail_skipped"] = True

    district_complete = bool(
        parts.get("detail")
        and parts.get("ward")
        and re.search(r"\b(?:quan|huyen|q\d{1,2})\b", norm_raw)
    )
    is_complete = (
        bool(parts.get("city")) and bool(parts.get("detail") or parts.get("ward"))
    ) or district_complete

    if is_complete:
        skipped = bool(_SKIP_HOUSE_NO_RE.search(norm_raw))
        if not had_prior and not skipped:
            state["address"] = raw.strip()
        else:
            state["address"] = _assemble_address(parts)
        state.pop("address_parts", None)
        return True, None

    if _ADDRESS_ESCAPE_RE.search(norm_raw) or int(parts.get("asks") or 0) >= 2:
        candidate = _assemble_address(parts) or re.sub(
            r"[\s,.\-;:/]+", " ", raw
        ).strip()
        if len(candidate) >= 5 and not re.fullmatch(r"[\d\s/.\-]+", candidate):
            state["address"] = candidate
            state.pop("address_parts", None)
            return True, None

    parts["asks"] = int(parts.get("asks") or 0) + 1
    city = str(parts.get("city") or "").strip()
    has_street_or_ward = bool(parts.get("detail") or parts.get("ward"))

    if city and not has_street_or_ward:
        if parts.get("detail_skipped"):
            parts["waiting_for"] = "ward"
            prompt = (
                f"Dạ em ghi nhận khu vực {city} và bỏ qua số nhà ạ. "
                "Anh/chị cho em xin tên phường/xã (hoặc thôn/đường) nhé?"
            )
        else:
            parts["waiting_for"] = "detail_or_ward"
            prompt = (
                f"Dạ em ghi nhận khu vực {city} ạ. Anh/chị bổ sung thêm số nhà/tên đường "
                "(hoặc mốc gần nhà) và phường/xã giúp shipper dễ giao nhé! "
                "(Nếu không có số nhà cứ nhắn 'không có số nhà' kèm phường/xã ạ)"
            )
    elif has_street_or_ward and not city:
        parts["waiting_for"] = "city"
        saved_label = _assemble_address(parts)
        prompt = (
            f"Dạ em ghi nhận {saved_label} ạ. Anh/chị cho em xin thêm tỉnh/thành phố nhé?"
        )
    elif parts.get("detail_skipped") and not parts.get("ward") and not city:
        parts["waiting_for"] = "ward"
        prompt = (
            "Dạ không sao ạ, em bỏ qua số nhà nhé. "
            "Anh/chị cho em xin phường/xã và tỉnh/thành phố nhận hàng ạ?"
        )
    else:
        parts["waiting_for"] = "any"
        prompt = (
            "Dạ địa chỉ hơi ngắn hoặc chưa đủ thông tin giao hàng. "
            "Anh/chị ghi giúp em số nhà/tên đường (hoặc thôn), phường/xã và tỉnh/thành phố nhé! "
            "(Nếu không có số nhà cứ nhắn 'không có số nhà' ạ)"
        )

    state["address_parts"] = parts
    return False, prompt



_CONFIRM_AS_NAME_BLOCK = {
    "ok",
    "oke",
    "okie",
    "uk",
    "uh",
    "uhm",
    "yes",
    "chot",
    "chot don",
    "xac nhan",
    "dong y",
    "dat luon",
    "gui di",
    "gui di e",
    "gui di em",
    "giao di",
    "giao di e",
    "giao di em",
    "trien di",
    "trien di e",
    "nhanh nha",
    "nhanh nhe",
    "huy",
    "huy don",
    "thoi",
    "cancel",
    "co",
    "duoc",
}

_WAIT_MESSAGE_PATTERNS = (
    r"^(?:doi|cho)\s+(?:(?:anh|chi|em|minh)\s+)?(?:ti|mot ti|chut|mot chut|xiu)(?:\s+(?:nhe|nha))?$",
    r"^(?:tu tu|khoan|khoan da|de anh xem|de chi xem|de minh xem|cho minh xem chut)$",
    r"^(?:anh|chi|em|minh)\s+(?:doi|cho)\s+(?:ti|mot ti|chut|mot chut|xiu)(?:\s+(?:nhe|nha))?$",
)


def is_wait_message(text: str) -> bool:
    """Nhận diện câu xin chờ để không bao giờ ghi nhầm vào slot tên/SĐT/địa chỉ."""
    norm = normalize_text(text)
    return any(re.fullmatch(pattern, norm) for pattern in _WAIT_MESSAGE_PATTERNS)


def _looks_like_name(text: str) -> bool:
    """Kiểm tra chuỗi có giống họ tên thật hay không.

    Không chặn theo substring thô: tên chứa \u201cGia\u201d/\u201cHuy\u201d vẫn hợp lệ.
    Chỉ chặn khi cả câu là lệnh xác nhận/điều khiển, là câu hỏi, hoặc có intent hỏi giá rõ ràng.
    """
    t = text.strip()
    if len(t) < 2 or len(t) > 60:
        return False
    if re.search(r"\d", t):
        return False
    if is_wait_message(t):
        return False
    if "?" in t:
        return False
    norm = normalize_text(t)
    if not norm or norm in _CONFIRM_AS_NAME_BLOCK or norm in {"nguoi nhan", "ten nguoi nhan", "ho ten"}:
        return False
    if len(norm.split()) > 7:
        return False
    # Đại từ sở hữu / câu hỏi / mua bán giao hàng: không phải tên.
    # Không chặn trơ "gia", "bao", "may", "sao" để giữ tên thật (Gia Huy, Ngọc Mây...).
    if re.search(r"\b(?:cua|cho)\s+(?:anh|chi|em|minh|toi|tui)\b", norm):
        return False
    if re.search(
        r"\b(?:tong|nhieu|bn|bao\s+nhieu|bao\s+lau|bao\s+gio|thanh\s+tien|tam\s+tinh|tien|khuyen\s+mai|uu\s+dai|freeship|free\s+ship|ship|phi\s+ship|giao\s+hang|thanh\s+toan|chuyen\s+khoan|cod|kiem\s+hang|kiem\s+tra|doi\s+tra|bao\s+quan|han\s+dung|hsd|hoa\s+don|vat)\b",
        norm,
    ):
        return False
    if re.search(r"(?:^|\s)(?:khong|ko|chua|ha|nhi|nao)\s*$", norm):
        return False
    if re.search(
        r"\b(?:suy nghi|de minh|de anh|de chi|cam on|cam on em|tks|thanks|thank you|ok|oke|okay|chua can|khong can|hoi dat|dat qua|de sau|chua mua|khong mua|thoi nhe|khong sao)\b",
        norm,
    ):
        return False
    if re.search(r"\b(?:sao|vay|the)\s+(?:em|e|shop|ad)\b", norm):
        return False
    if re.search(r"\b(xac nhan|dong y|dat luon|chot don|dat hang|dia chi|huy don)\b", norm):
        return False
    if re.search(r"\b(?:gui|giao|chuyen|trien)\s+(?:di|luon|nhanh)\b", norm):
        return False
    if re.search(r"\bhuy\s+(?:don|di|nua|nha|nhe|luon|giup|ho)\b", norm):
        return False
    if re.search(r"\b(?:chot|dat|lay)\s+(?:luon|di|ngay|nhe|nha|giup|cho)\b", norm):
        return False
    if re.search(r"\b(?:bye|tam\s+biet|hello|hi|alo)\b", norm):
        return False
    if re.search(
        r"\b(?:yen|rong\s+nho|thach|duong\s+phen|khong\s+duong|loai|mau|loc|hop|goi|hu|thung|chai|baby\s+joy|khanest|dtnest|okinawa|che\s+yen)\b",
        norm,
    ):
        return False
    if re.search(r"\bmua\b", norm):
        return False
    if re.search(r"\bshop\b", norm) or norm.startswith(("khoan ", "khoan da", "cho hoi", "hoi ")):
        return False
    # Chỉ coi là hỏi giá khi \u201cgia\u201d đi kèm ngữ cảnh hỏi giá, không chặn mọi tên chứa \u201cGia\u201d
    # (kể cả tên bắt đầu bằng Gia như \u201cGia Huy\u201d).
    if re.search(r"\bgia\b", norm) and re.search(r"\b(bao nhieu|bao nhieu tien)\b", norm):
        return False
    if re.search(r"\bbao nhieu\b", norm):
        return False
    return True


_SIDE_QUESTION_LEADS = ("khoan", "khoan da", "cho hoi", "hoi chut", "ne shop")


def _try_edit_at_confirm(
    text: str,
    norm: str,
    state: dict[str, Any],
    products: list[dict[str, Any]],
    promotions: dict[str, Any] | None,
) -> tuple[dict[str, Any], str, None] | None:
    """Sửa nhanh từng trường ngay tại bước xác nhận, không hủy/khởi tạo lại đơn."""
    # 1. SĐT
    phone_new = _extract_phone(text)
    if re.search(r"\b(?:sdt|so dien thoai|dien thoai|phone)\b", norm) or (
        re.search(r"\b(?:sua|doi|nham|sai|cap nhat)\b", norm) and phone_new
    ):
        if phone_new:
            ok, cleaned = validate_vn_phone(phone_new)
            if ok:
                state["phone"] = cleaned
                return (
                    state,
                    "Dạ em đã cập nhật SĐT mới ạ.\n\n"
                    + _format_confirm_message(state, promotions=promotions),
                    None,
                )
        state.pop("phone", None)
        state["step"] = "phone"
        return (
            state,
            "Dạ anh/chị nhập lại số điện thoại mới (đủ 10 số, bắt đầu bằng số 0) giúp em nhé!",
            None,
        )

    # 2. Địa chỉ
    if re.search(
        r"\b(?:sua|doi|cap nhat|nham|sai)\s+dia\s+chi\b|\bdia\s+chi\s*(?:la|moi|:)\b",
        norm,
    ):
        m = re.search(
            r"(?:địa\s*chỉ|dia\s*chi)\s*(?:là|la|mới|moi|thành|thanh|:|-)?\s*(.*)$",
            text,
            flags=re.IGNORECASE,
        )
        sub = (m.group(1) if m else "").strip(" ,.-")
        state.pop("address", None)
        state.pop("address_parts", None)
        if sub:
            done, prompt = _merge_address_input(state, sub)
            if done:
                return (
                    state,
                    "Dạ em đã cập nhật địa chỉ mới ạ.\n\n"
                    + _format_confirm_message(state, promotions=promotions),
                    None,
                )
            state["step"] = "address"
            return state, prompt, None
        state["step"] = "address"
        return (
            state,
            "Dạ anh/chị gửi giúp em địa chỉ giao hàng mới "
            "(số nhà/đường hoặc thôn, phường/xã, tỉnh/thành phố) nhé!",
            None,
        )

    # 3. Tên người nhận
    if re.search(r"\b(?:sua|doi|cap nhat)\s+(?:ho\s+)?ten\b", norm):
        m = re.search(
            r"(?:họ\s*tên|ho\s*ten|tên|ten)\s*"
            r"(?:người\s*nhận|nguoi\s*nhan|là|la|mới|moi|thành|thanh|:|-)?\s*(.*)$",
            text,
            flags=re.IGNORECASE,
        )
        cand = (m.group(1) if m else "").strip(" ,.-")
        if cand and _looks_like_name(cand):
            state["customer_name"] = cand
            return (
                state,
                "Dạ em đã cập nhật tên người nhận mới ạ.\n\n"
                + _format_confirm_message(state, promotions=promotions),
                None,
            )
        state.pop("customer_name", None)
        state["step"] = "name"
        return state, "Dạ anh/chị nhập lại họ tên người nhận mới giúp em nhé!", None

    # 4. Đổi sản phẩm (không kèm tên cụ thể)
    if re.search(r"\b(?:sua|doi)\s+(?:san\s+pham|mau|mon)\b", norm):
        state["step"] = "product"
        hint = _sample_sku_hint(products)
        return state, f"Dạ anh/chị muốn đổi sang sản phẩm nào ạ{hint}?", None

    # 5. Số lượng
    if re.search(
        r"\b(?:so luong|doi|sua|lay|thanh|tang|giam|them|bot)\b", norm
    ) or _extract_qty_from_text(text):
        qty = _extract_qty_from_text(text)
        if qty is None and re.search(r"so luong|thanh|doi|sua", norm):
            m = re.search(r"\b(\d{1,3})\b", norm)
            if m:
                qty = int(m.group(1))
        if re.search(r"-\s*\d", text or ""):
            qty = None
        if qty is not None and 1 <= qty <= 500:
            cur_qty = int(state.get("quantity") or 1)
            raw_low = (text or "").lower()
            is_abs_set = bool(re.search(r"\b(?:doi|sua|chinh)\s+(?:thanh|sang|lai|ve)\s+\d{1,3}\b", norm))
            is_gift_tang = bool(re.search(r"(?:được\s+)?tặng\s+\d{1,3}\b", raw_low) or re.search(r"\bduoc\s+tang\s+\d{1,3}\b", norm))
            if not is_abs_set and (
                re.search(r"\b(?:lay\s+)?them\s+\d{1,3}\b", norm)
                or (re.search(r"\b(?:lay\s+)?tang\s+\d{1,3}\b", norm) and not is_gift_tang)
            ):
                qty = min(500, cur_qty + qty)
            elif not is_abs_set and re.search(r"\b(?:bot|giam)\s+\d{1,3}\b", norm):
                qty = max(1, cur_qty - qty)
            state["quantity"] = qty
            items = state.get("items") or []
            if items:
                items[0]["quantity"] = qty
                state["items"] = items
            state["total_price"] = _state_total(state)
            return (
                state,
                "Dạ em đã cập nhật số lượng mới ạ.\n\n"
                + _format_confirm_message(state, promotions=promotions),
                None,
            )
        if re.search(r"\bso\s+luong\b", norm):
            state["step"] = "quantity"
            return (
                state,
                f"Dạ anh/chị muốn đổi số lượng thành bao nhiêu cho "
                f"{state.get('product_name', 'sản phẩm này')} ạ?",
                None,
            )
        return None

    return None



def is_side_question(text: str, norm: str | None = None) -> bool:
    """Nhận diện tin nhắn hỏi ngang/rẽ nhánh khi đang đặt dở (có/không dấu '?')."""
    raw = text or ""
    n = normalize_text(raw) if norm is None else norm
    if n in STRICT_CONFIRM_EXACT or n in CANCEL_WORDS:
        return False
    if _SKIP_HOUSE_NO_RE.search(n) or _ADDRESS_ESCAPE_RE.search(n):
        return False
    if has_contact_payload(raw):
        return False
    # Lệnh sửa thông tin đơn / số lượng không phải câu hỏi ngang.
    if re.search(
        r"\b(?:sua|doi|cap nhat)\s+(?:sdt|so dien thoai|dien thoai|phone|dia chi|ten|ho ten|so luong|san pham)\b",
        n,
    ):
        return False
    asks_about_promo_or_amount = (
        "?" in raw
        or re.search(r"\b(?:tang may|bao nhieu|khuyen mai|uu dai)\b", n)
        or re.search(r"\bvay em\s*$", n)
    )
    if (
        not asks_about_promo_or_amount
        and re.search(r"\b(?:doi|lay|sua|chot|tang|giam|them|bot)\s+(?:thanh\s+|lai\s+)?\d{1,3}\b", n)
    ):
        return False
    if n in {"khong xac nhan", "sai roi", "toi muon sua"}:
        return False
    if "?" in raw:
        return True
    # Lệnh bỏ 1 món cụ thể khi bắt đầu bằng "khoan bỏ thạch rong nho ra..." phải đi vào mid-flow edit, không phải side-question.
    if re.search(r"\b(?:bo|xoa|khong\s+lay|ko\s+lay)\b", n) and (
        re.search(r"\bra\b", n)
        or re.search(r"\b(?:yen|rong\s+nho|thach|baby\s+joy|che\s+yen|khanest|dtnest|okinawa)\b", n)
    ):
        return False
    if any(n.startswith(p) for p in _SIDE_QUESTION_LEADS):
        return True
    total_price_cues = (
        r"\btong\b|\bthanh tien\b|\btam tinh\b|\bnhieu tien\b"
        r"|\bhet (?:bao nhieu|nhieu|bn)\b|\bbao nhieu\b|\bbn\b"
        r"|\bgia (?:sao|nhieu|bn|bao nhieu|the nao)\b"
        r"|\bkhuyen mai\b|\buu dai\b|\bfreeship\b"
        r"|\btang (?:gi|kem|them)\b|\bco (?:tang|giam|km)\b"
        r"|(?:cua (?:anh|chi|minh|toi)|don nay)[^\n]{0,30}(?:nhieu|bn|bao nhieu|het|tien)"
    )
    policy_usage_cues = (
        r"\bbao lau\b|\bco lau\b|\b(?:ship|giao)\b[^\n]{0,20}\blau\b|\bmay (?:ngay|thang|phut|gio|tien)\b|\bkhi nao\b|\bchung nao\b"
        r"|\bthanh toan\b|\bchuyen khoan\b|\bcod\b|\bhoadon\b|\bhoa don\b|\bvat\b"
        r"|\btra tien sao\b|\bkiem hang\b|\bkiem tra hang\b"
        r"|\bdoi tra\b|\bbao quan\b|\bhan su dung\b|\bhsd\b"
        r"|\bco ban\b|\bloai nao\b|\bmau nao\b|\bneu\b[^\n]{0,30}\bthi\b"
        r"|\bcach (?:dung|ngam|an|uong|che)\b|\b(?:an|uong|dung|ngam) sao\b"
    )
    particle_cues = (
        r"\b(?:duoc khong|duoc ko|dc ko|dc khong)\b"
        r"|\b(?:sao|vay|ha|khong|ko)\s+(?:em|e|shop|ad)\s*$"
    )
    return bool(re.search(total_price_cues, n) or re.search(policy_usage_cues, n) or re.search(particle_cues, n))


def has_contact_payload(text: str) -> bool:
    """True khi tin nhắn chứa sẵn dữ liệu liên hệ có nhãn (SĐT/họ tên/địa chỉ) — không phải câu hỏi ngang."""
    raw = text or ""
    if _extract_phone(raw):
        return True
    norm = normalize_text(raw)
    # Câu hỏi về địa chỉ shop/công ty ("địa chỉ shop ở đâu?") KHÔNG bao giờ là dữ liệu liên hệ khách.
    if "?" in raw or re.search(r"\bo dau\b", norm) or re.search(
        r"\bdia chi\s+(?:shop|cua hang|cong ty|ben em|ben minh|dt)\b", norm
    ):
        return False
    return any(
        k in norm
        for k in ("ho ten", "sdt", "dien thoai", "dia chi")
    )


def side_question_reminder(state: dict[str, Any]) -> str:
    """Câu nhắc quay lại đúng bước đặt hàng đang dở sau khi trả lời câu hỏi ngang."""
    step = state.get("step", "name")
    if step == "address":
        parts = state.get("address_parts") or {}
        city = str(parts.get("city") or "").strip()
        has_street_or_ward = bool(parts.get("detail") or parts.get("ward"))
        if city and not has_street_or_ward:
            return (
                f"Mình tiếp tục đơn nhé: anh/chị cho em xin số nhà/tên đường hoặc "
                f"phường/xã ở {city} ạ?"
            )
        if has_street_or_ward and not city:
            return (
                "Mình tiếp tục đơn nhé: anh/chị cho em xin tỉnh/thành phố nhận hàng ạ?"
            )
    prompts = {
        "choose_product": "Mình tiếp tục đơn nhé: anh/chị muốn chốt mẫu nào trong các mẫu vừa xem ạ?",
        "name": "Mình tiếp tục đơn nhé: anh/chị cho em xin họ tên người nhận ạ?",
        "phone": "Mình tiếp tục đơn nhé: anh/chị cho em xin số điện thoại nhận hàng (đủ 10 số, bắt đầu bằng số 0) ạ?",
        "address": "Mình tiếp tục đơn nhé: anh/chị cho em xin địa chỉ giao hàng chi tiết (số nhà, phường/xã, tỉnh/thành) ạ?",
        "product": "Mình tiếp tục đơn nhé: anh/chị muốn đặt sản phẩm nào ạ?",
        "confirm": "Mình quay lại đơn nhé: anh/chị nhắn 'Xác nhận' để chốt đơn hoặc 'Hủy' nếu cần chỉnh lại ạ!",
    }
    if step == "quantity":
        prod = state.get("product_name") or "sản phẩm này"
        return f"Mình tiếp tục đơn nhé: anh/chị muốn đặt số lượng bao nhiêu cho {prod} ạ?"
    return prompts.get(step, prompts["name"])


def _extract_name_and_address(text: str) -> tuple[str | None, str | None]:
    """Try to parse 'Tên ... sđt ... địa chỉ ...' or 'Họ tên: ..., sdt ..., địa chỉ ...' in one message."""
    raw = text.strip()
    # phone
    phone = _extract_phone(raw)
    # address after keywords
    addr = None
    m_addr = re.search(r"(?:địa\s*chỉ|dia\s*chi|dc|đ/c)\s*[:\-]?\s*(.+)$", raw, flags=re.IGNORECASE)
    if m_addr:
        addr = m_addr.group(1).strip(" .,-")
        # cut phone from addr
        if phone:
            addr = re.sub(r"(?<!\d)" + re.escape(phone) + r"(?!\d)", "", addr).strip(" ,.-")
        # cut leading name fragment if glued
    # name
    name = None
    m_name = re.search(
        r"(?:họ\s*tên\s*người\s*nhận|ho\s*ten\s*nguoi\s*nhan|tên\s*người\s*nhận|ten\s*nguoi\s*nhan|người\s*nhận|nguoi\s*nhan|họ\s*tên|ho\s*ten|tên|ten)\s*(?:là|la)?\s*[:\-]?\s*([A-Za-zÀ-ỹĐđ\s]{2,60})",
        raw,
        flags=re.IGNORECASE,
    )
    if m_name:
        cand = m_name.group(1).strip(" ,.-")
        # stop at phone/address keywords
        cand = re.split(r"\b(?:sđt|sdt|phone|điện\s*thoại|dien\s*thoai|địa\s*chỉ|dia\s*chi|dc)\b", cand, maxsplit=1, flags=re.IGNORECASE)[0].strip(" ,.-")
        cand = re.sub(r"^(?:mình|minh|em|tôi|toi|anh|chị|chi)\s*(?:là|la)\s*", "", cand, flags=re.IGNORECASE).strip(" ,.-")
        if _looks_like_name(cand):
            name = cand
    # if no explicit addr marker, try to take text after phone as address BEFORE short-name fallback
    if not addr and phone:
        after = raw
        after = re.sub(r".*?" + re.escape(phone), "", after, count=1, flags=re.IGNORECASE).strip(" ,.-")
        after = re.sub(r"^(?:địa\s*chỉ|dia\s*chi|dc|đ/c)\s*[:\-]?\s*", "", after, flags=re.IGNORECASE).strip(" ,.-")
        # Kiểu "0933445566 tùng 18 trần phú nha trang": tách tên 1-3 chữ đứng trước số nhà
        m_lead_name = re.match(r"^([A-Za-zÀ-ỹĐđ\s]{2,30}?)\s+(\d+\s+.+)$", after)
        if m_lead_name and not name:
            lead_cand = m_lead_name.group(1).strip(" ,.-")
            rest_addr = m_lead_name.group(2).strip(" ,.-")
            lead_norm = normalize_text(lead_cand)
            if (
                1 <= len(lead_cand.split()) <= 3
                and _looks_like_name(lead_cand)
                and not re.match(r"^(?:so|duong|ngo|hem|to|xom|thon|phuong|quan|huyen|ap|khu|kcn)\b", lead_norm)
            ):
                name = lead_cand
                after = rest_addr
        if len(after) >= 8 and re.search(r"\d", after):
            addr = after
    if not name and "?" not in raw:
        # first segment before comma/phone (chỉ khi không phải câu hỏi ngang)
        first = re.split(r"[,|\n]", raw)[0].strip()
        if phone and phone in first:
            first = first.split(phone, 1)[0].strip(" ,.-")
        first = re.split(r"\b(?:sđt|sdt|phone|điện\s*thoại|dien\s*thoai)\b", first, maxsplit=1, flags=re.IGNORECASE)[0].strip(" ,.-")
        first = re.sub(
            r"^(?:gửi\s+về|gui\s+ve|giao\s+về|giao\s+ve|ship\s+về|ship\s+ve|ship\s+qua|người\s+nhận|nguoi\s+nhan|tên\s+người\s+nhận|ten\s+nguoi\s+nhan)\s*(?:là|la|:|\-)?\s*",
            "",
            first,
            flags=re.IGNORECASE,
        ).strip(" ,.-")
        if _looks_like_name(first) and len(first.split()) >= 2:
            name = first
    # Khách gõ lười kiểu "ok chốt 2 hộp, Hùng 0912345678, 88 Lê Lợi..." hoặc "ok dat 1 thung do thoi, lan 0987654321 12 vo van tan..."
    if not name and phone and "?" not in raw:
        for seg in re.split(r"[,|\n]", raw):
            if phone in re.sub(r"[\s.\-]", "", seg):
                seg_before_phone = re.split(r"(?<!\d)" + re.escape(phone) + r"(?!\d)", seg, maxsplit=1)[0]
                seg_before_phone = re.sub(
                    r"\b(?:sđt|sdt|phone|điện\s*thoại|dien\s*thoai|gửi\s+về|gui\s+ve|giao\s+về|giao\s+ve|ship\s+về|ship\s+ve)\b\s*[:\-]?",
                    " ",
                    seg_before_phone,
                    flags=re.IGNORECASE,
                )
                seg_cand = re.sub(r"\s+", " ", seg_before_phone).strip(" ,.-:")
                if seg_cand and 1 <= len(seg_cand.split()) <= 3 and _looks_like_name(seg_cand):
                    name = seg_cand
                    break
    # Khách gõ lười kiểu "0988777666 a nam" hoặc "tuan 0901234567" (SĐT kèm tên ngắn 1-3 từ, không có dấu phẩy)
    if not name and phone and "?" not in raw:
        stripped_phone = re.sub(r"(?<!\d)" + re.escape(phone) + r"(?!\d)", " ", raw)
        stripped_phone = re.sub(r"\b(?:sđt|sdt|phone|điện\s*thoại|dien\s*thoai)\b\s*[:\-]?", " ", stripped_phone, flags=re.IGNORECASE)
        if addr:
            stripped_phone = stripped_phone.replace(addr, " ")
        cand_short = re.sub(r"\s+", " ", stripped_phone).strip(" ,.-:")
        if cand_short and 1 <= len(cand_short.split()) <= 3 and _looks_like_name(cand_short):
            name = cand_short
    # Fallback 2: Địa chỉ nằm giữa các dấu phẩy (vd "gửi về cô Hoa, 128 Lê Duẩn, Hải Châu, Đà Nẵng, số mẹ e là 0987654321")
    if not addr and "," in raw:
        chunks = [c.strip() for c in raw.split(",") if c.strip()]
        addr_chunks: list[str] = []
        for idx_c, ch in enumerate(chunks):
            ch_norm = normalize_text(ch)
            if idx_c == 0 and name and normalize_text(name) in ch_norm and not re.search(r"\d", ch):
                continue
            if phone and (phone in re.sub(r"[\s.\-]", "", ch)):
                ch_wo_phone = re.sub(r"(?<!\d)" + re.escape(phone) + r"(?!\d)", "", ch).strip(" ,.-:")
                if not re.search(r"\b(?:duong|phuong|quan|huyen|tinh|tp|hcm|ha noi|da nang|nha trang|q\d{1,2}|p\d{1,2})\b", normalize_text(ch_wo_phone)):
                    continue
                ch = ch_wo_phone
            if ch:
                addr_chunks.append(ch)
        mid = ", ".join(addr_chunks).strip(" ,.-")
        if len(mid) >= 8:
            mid_parts = _extract_address_parts(mid)
            if mid_parts.get("city") or mid_parts.get("ward") or re.search(r"\d", mid):
                addr = mid
    # Fallback addr after phone (không bắt buộc có số nhà nếu không trùng tên)
    if not addr and phone:
        after = raw
        after = re.sub(r".*?" + re.escape(phone), "", after, count=1, flags=re.IGNORECASE).strip(" ,.-")
        after = re.sub(r"^(?:địa\s*chỉ|dia\s*chi|dc|đ/c)\s*[:\-]?\s*", "", after, flags=re.IGNORECASE).strip(" ,.-")
        if len(after) >= 8 and after != name:
            addr = after
    return name, addr


def _try_mid_flow_edit(
    text: str,
    norm: str,
    state: dict[str, Any],
    promotions: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], str, None] | None:
    """Sửa nhanh số lượng / SĐT / tên tại bước name/phone/address mà không mất tiến độ."""
    step = state.get("step", "name")
    raw = text or ""
    if step not in {"name", "phone", "address"} or "?" in raw:
        return None

    # 1. Cập nhật số lượng giữa chừng (không đụng tin nhắn chứa liên hệ đầy đủ).
    if re.search(
        r"(?:đổi|doi|sửa|sua|chỉnh|chinh|thành|thanh|số\s+lượng|so\s+luong)\b[^0-9\-]{0,12}(?:-\s*\d+|\b0\b)",
        raw.lower(),
    ):
        return (
            state,
            "Dạ số lượng đặt cần từ 1 trở lên ạ.\n\n" + side_question_reminder(state),
            None,
        )
    qty = None if re.search(r"-\s*\d", raw) else _extract_qty_from_text(raw)
    cur_qty = int(state.get("quantity") or 1)
    raw_low = raw.lower()
    is_abs_set = bool(re.search(r"\b(?:doi|sua|chinh)\s+(?:thanh|sang|lai|ve)\s+\d{1,3}\b", norm))
    is_gift_tang = bool(re.search(r"(?:được\s+)?tặng\s+\d{1,3}\b", raw_low) or re.search(r"\bduoc\s+tang\s+\d{1,3}\b", norm))
    if qty is not None and not is_abs_set and (
        re.search(r"\b(?:lay\s+)?them\s+\d{1,3}\b", norm)
        or (re.search(r"\b(?:lay\s+)?tang\s+\d{1,3}\b", norm) and not is_gift_tang)
    ):
        # "thêm 1 gói" / "tăng 1 gói" là cộng tương đối, không nhầm "tặng 1" (khuyến mãi) hay "đổi thành 6".
        qty = min(500, cur_qty + qty)
    elif qty is not None and not is_abs_set and re.search(r"\b(?:bot|giam)\s+\d{1,3}\b", norm):
        qty = max(1, cur_qty - qty)
    if (
        state.get("product_sku")
        and qty is not None
        and 1 <= qty <= 500
        and re.search(
            r"\b(?:doi|sua|lay|thanh|tang|giam|them|bot|so luong)\b[^\d]{0,12}\d{1,3}\b",
            norm,
        )
        and not re.search(r"\b(?:ho ten|sdt|dien thoai|dia chi)\b", norm)
    ):
        state["quantity"] = qty
        items = state.get("items") or []
        if items:
            items[0]["quantity"] = qty
            state["items"] = items
        state["total_price"] = _state_total(state)
        unit_lbl = infer_product_unit(str(state.get("product_name") or ""))
        msg = (
            f"Dạ em đã cập nhật số lượng: {qty} {unit_lbl} "
            f"{state.get('product_name') or ''} "
            f"({format_vnd(int(state.get('unit_price') or 0))}/{unit_lbl}, "
            f"tạm tính {format_vnd(_state_total(state))})"
        )
        rule = get_sku_promo(str(state.get("product_sku") or ""), promotions)
        if rule:
            buy_qty = int(rule.get("buy_qty") or 0)
            free_qty = int(rule.get("free_qty") or 0)
            if buy_qty >= 1 and free_qty >= 1 and qty >= buy_qty:
                earned = (qty // buy_qty) * free_qty
                if str(rule.get("gift_type") or "same_sku").strip().lower() == "bonus_item":
                    gift_unit = str(rule.get("gift_unit") or "quà tặng").strip()
                else:
                    gift_unit = f"{unit_lbl} cùng loại"
                msg += f" (ưu đãi: tặng {earned} {gift_unit})"
        return state, msg + "\n\n" + side_question_reminder(state), None

    # 2. Sửa SĐT khi đang ở bước địa chỉ.
    if step == "address" and re.search(
        r"\b(?:sua|doi|cap nhat)\s+(?:sdt|so dien thoai|dien thoai|phone)\b", norm
    ):
        phone_new = _extract_phone(raw)
        if phone_new:
            ok, cleaned = validate_vn_phone(phone_new)
            if ok:
                state["phone"] = cleaned
                return (
                    state,
                    "Dạ em đã cập nhật SĐT mới ạ.\n\n" + side_question_reminder(state),
                    None,
                )
        state.pop("phone", None)
        state["step"] = "phone"
        return (
            state,
            "Dạ anh/chị nhập lại số điện thoại mới (đủ 10 số, bắt đầu bằng số 0) giúp em nhé!",
            None,
        )

    # 3. Sửa họ tên khi đang ở bước SĐT/địa chỉ.
    if step in {"phone", "address"}:
        m = re.search(
            r"(?:sửa|sua|đổi|doi|cập\s*nhật|cap\s*nhat)\s+(?:họ\s+|ho\s+)?(?:tên|ten)\b\s*[:\-]?\s*(.+)$",
            raw,
            re.IGNORECASE,
        )
        if m:
            cand = m.group(1).strip(" :,-")
            if cand and _looks_like_name(cand):
                state["customer_name"] = cand
                return (
                    state,
                    "Dạ em đã cập nhật tên người nhận ạ.\n\n"
                    + side_question_reminder(state),
                    None,
                )
    return None


_SHORT_UPSELL_AFFIRM = {
    "ok",
    "oke",
    "okie",
    "ok em",
    "ok nha",
    "co",
    "co em",
    "co chu",
    "duoc",
    "duoc em",
    "duoc day",
    "duoc nha",
    "chot luon",
    "u",
    "vang",
    "da co",
}
_UPSELL_HARD_CANCEL = {"huy", "huy don", "khong dat nua", "khong mua nua"}


def is_upsell_decline(norm: str, pending_upsell: dict[str, Any] | None = None) -> bool:
    """True khi khách từ chối ưu đãi (không phải hủy đơn)."""
    n = (norm or "").strip()
    if not n or n in _UPSELL_HARD_CANCEL:
        return False
    cur = int((pending_upsell or {}).get("current_qty") or 0)
    patterns = [
        r"\bthoi\s+giu\b",
        r"\bthoi\s+khong\s+can\b",
        r"\bthoi\s+ko\s+can\b",
        r"\bthoi\s+khoi\b",
        r"\bkhong\s+can\b",
        r"\bko\s+can\b",
        r"\bk\s+can\b",
        r"\bkhong\s+them\b",
        r"\bko\s+them\b",
        r"\bgiu\s+nguyen\b",
        r"\bkhong\s+len\b",
        r"\bko\s+len\b",
        r"\bkhoi\s+len\b",
        r"\bkhoi\s+them\b",
        r"\bkhong\s+lay\s+them\b",
    ]
    if cur > 0:
        patterns.extend([rf"\bthoi\s+lay\s+{cur}\b", rf"\bgiu\s+{cur}\b"])
    return any(re.search(p, n) for p in patterns)


def is_upsell_accept(
    norm: str, step: str, pending_upsell: dict[str, Any] | None = None
) -> int | None:
    """Trả số lượng đích khi khách nhận ưu đãi (1 chạm / tương đối / tuyệt đối), ngược lại None."""
    if not pending_upsell:
        return None
    n = (norm or "").strip()
    cur = int(pending_upsell.get("current_qty") or 0)
    target = int(pending_upsell.get("target_qty") or 0)
    m = re.search(r"\bthem\s+(\d{1,3})\b", n)
    if m:
        return cur + int(m.group(1))
    m = re.search(r"\blen(?:\s+luon)?\s+(\d{1,3})\b", n)
    if m:
        val = int(m.group(1))
        return val if val > cur else None
    if re.search(
        r"\b(?:len luon|len di|them di|ok len|co len|cho len|ap qua|nhan uu dai|len luon di)\b",
        n,
    ):
        return target
    if step in {"name", "phone", "address"} and n in _SHORT_UPSELL_AFFIRM:
        return target
    return None


def _try_handle_pending_upsell(
    text: str,
    norm: str,
    state: dict[str, Any],
    promotions: dict[str, Any] | None,
) -> tuple[dict[str, Any], str, None] | None:
    """Xử lý 1 chạm nhận / từ chối ưu đãi đang chờ; None để đi tiếp luồng thường."""
    pending = state.get("pending_upsell")
    if not isinstance(pending, dict):
        return None
    step = state.get("step", "name")
    unit_lbl = str(pending.get("unit_label") or "sản phẩm")
    if is_upsell_decline(norm, pending):
        state["upsell_declined"] = True
        state.pop("pending_upsell", None)
        qty = int(pending.get("current_qty") or state.get("quantity") or 0)
        msg = f"Dạ vâng em giữ nguyên {qty} {unit_lbl} cho anh/chị ạ!\n\n"
        tail = (
            _format_confirm_message(state, promotions=promotions)
            if step == "confirm"
            else side_question_reminder(state)
        )
        return state, msg + tail, None

    new_qty = is_upsell_accept(norm, step, pending)
    if new_qty:
        state["quantity"] = new_qty
        items = state.get("items") or []
        if items:
            items[0]["quantity"] = new_qty
            state["items"] = items
        state["total_price"] = _state_total(state)
        state.pop("pending_upsell", None)
        name = str(state.get("product_name") or "")
        gift_note = "chưa đạt mốc quà tặng"
        rule = get_sku_promo(str(state.get("product_sku") or ""), promotions)
        if rule:
            buy_qty = int(rule.get("buy_qty") or 0)
            free_qty = int(rule.get("free_qty") or 0)
            if buy_qty >= 1 and free_qty >= 1 and new_qty >= buy_qty:
                earned = (new_qty // buy_qty) * free_qty
                if str(rule.get("gift_type") or "same_sku").strip().lower() == "bonus_item":
                    gift_unit = str(rule.get("gift_unit") or "quà tặng").strip()
                else:
                    gift_unit = f"{unit_lbl} cùng loại"
                gift_note = f"tặng {earned} {gift_unit}"
        msg = (
            f"Dạ tuyệt vời ạ! Em đã lên {new_qty} {unit_lbl} {name} "
            f"(tổng {format_vnd(_state_total(state))}, {gift_note}) cho anh/chị rồi nhé!\n\n"
        )
        tail = (
            _format_confirm_message(state, promotions=promotions)
            if step == "confirm"
            else side_question_reminder(state)
        )
        return state, msg + tail, None

    state.pop("pending_upsell", None)
    return None


def handle_order_step(
    user_id: str,
    text: str,
    state: dict[str, Any],
    products: list[dict[str, Any]],
    db: Database,
    dry_run: bool = False,
    defer_sheet_sync: bool = False,
    promotions: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], str, dict[str, Any] | None]:
    """Xử lý lần lượt 6 bước đặt đơn: Tên -> SĐT -> Địa chỉ -> SP -> SL -> Xác nhận."""
    norm = normalize_text(text)
    if detect_proxy_order_signal(text):
        state["is_proxy_order"] = True

    address_skip = state.get("step") == "address" and norm in {"bo qua", "bo qua so nha"}
    # Ưu đãi upsell phải xử lý trước CANCEL_WORDS: "thôi không cần thêm" không phải hủy đơn.
    upsell_res = _try_handle_pending_upsell(text, norm, state, promotions)
    if upsell_res is not None:
        return upsell_res
    # Nếu đang có >= 2 món và khách chỉ đòi bỏ 1 món cụ thể ("thôi không lấy thạch thanh nữa"), không hủy cả đơn.
    _is_single_item_remove_in_multi = bool(
        len(state.get("items") or []) >= 2
        and not re.search(r"\b(?:huy don|huy het|khong dat nua|bo het)\b", norm)
        and parse_product_change(text, products) is not None
    )
    if (
        (norm in CANCEL_WORDS or any(w in norm for w in CANCEL_SUBSTRINGS))
        and not address_skip
        and not _is_single_item_remove_in_multi
    ):
        return {}, "Dạ em đã hủy thao tác đặt đơn ạ. Anh/chị cần hỗ trợ thêm cứ nhắn em nhé!", None

    if state.get("step") == "choose_product":
        by_sku = {p["sku"]: p for p in products}
        allowed = [by_sku[sku] for sku in state.get("candidate_skus", []) if sku in by_sku]
        num_idxs = parse_numeric_choices(text, len(allowed))
        if num_idxs:
            cart = [{"product": allowed[i], "qty": 1} for i in num_idxs]
        else:
            cart = pick_cart_by_brand(text, parse_cart_items(text, allowed), allowed)
            # Nếu khách nêu đích danh một sản phẩm khác hợp lệ ngoài danh sách candidate_skus
            # (vd đang hỏi chọn yến nhưng khách chuyển sang "6 gói rong nho tách nước Okinawa 100g"),
            # cho phép nhận sản phẩm đó từ toàn bộ catalog thay vì kẹt vòng lặp choose_product.
            if not cart:
                full_cart = parse_cart_items(text, products)
                if full_cart:
                    cart = full_cart
            # Chỉ nêu thương hiệu (vd "okinawa") mà nhiều SKU cùng khớp -> phải hỏi lại,
            # không tự chọn thay khách. Có quy cách (zip/hộp/gói...) thu hẹp còn 1 thì đi tiếp.
            user_toks = _content_tokens(norm)
            pack_toks = {
                t
                for t in user_toks
                if t in {"zip", "hop", "tui", "goi", "loc", "khay", "combo", "set", "qua"}
            }
            if cart and user_toks and not re.search(r"\d", norm):
                token_pool = {
                    p["sku"]: _content_tokens(
                        normalize_text(f"{p.get('name') or ''} {p.get('brand') or ''}")
                    )
                    for p in allowed
                }
                matching = [p for p in allowed if user_toks <= token_pool[p["sku"]]]
                narrowed = matching
                if pack_toks:
                    narrowed = [
                        p
                        for p in matching
                        if pack_toks
                        & _content_tokens(normalize_text(p.get("name") or ""))
                    ]
                if len(matching) >= 2 and len(narrowed) != 1:
                    choices = "\n".join(
                        f"{i}. {p['name']}: {format_vnd(int(p['retail_price']))}"
                        for i, p in enumerate(allowed, 1)
                    )
                    return (
                        state,
                        f"Dạ em thấy có {len(matching)} mẫu cùng khớp, anh/chị chọn giúp em ạ. "
                        f"Mình nhắn số (1–{len(allowed)}) hoặc tên mẫu cụ thể nhé:\n"
                        + choices,
                        None,
                    )
        if not cart:
            choices = "\n".join(
                f"{i}. {p['name']}: {format_vnd(int(p['retail_price']))}"
                for i, p in enumerate(allowed, 1)
            )
            return (
                state,
                f"Dạ em chưa rõ mẫu anh/chị chọn. Mình nhắn số (1–{len(allowed)}), tên hoặc mã sản phẩm trong danh sách nhé:\n"
                + choices,
                None,
            )
        _apply_cart_to_state(state, cart)
        state.pop("candidate_skus", None)
        state["step"] = "name"
        if len(cart) > 1:
            intro = _format_order_start_intro(state, promotions=promotions)
            return state, f"{intro}Anh/chị cho em xin họ tên người nhận nhé?", None
        selected = cart_display_name(state)
        return (
            state,
            f"Dạ em đã ghi nhận {selected} ạ.\n\nAnh/chị cho em xin họ tên người nhận nhé?",
            None,
        )

    # Hỗ trợ bỏ/xóa 1 món cụ thể khỏi giỏ nhiều món (vd: "thôi bỏ cái thạch thanh đi")
    if (
        len(state.get("items") or []) >= 2
        and re.search(r"\b(?:bo|xoa|huy|bot\s+lai|khong\s+lay)\b", norm)
        and not re.search(r"\bhuy\s+don\b", norm)
    ):
        cur_items = [dict(i) for i in (state.get("items") or [])]
        remove_targets = parse_product_change(text, products)
        if remove_targets:
            rm_skus = {str(c["product"]["sku"]) for c in remove_targets}
            kept_items = [i for i in cur_items if str(i["sku"]) not in rm_skus]
            if kept_items and len(kept_items) < len(cur_items):
                if len(kept_items) > 1:
                    state["items"] = kept_items
                else:
                    state.pop("items", None)
                first = kept_items[0]
                state["product_sku"] = first["sku"]
                state["product_name"] = first["name"]
                state["unit_price"] = first["unit_price"]
                state["quantity"] = first["quantity"]
                state["total_price"] = _state_total(state)
                if state.get("step") == "confirm":
                    return (
                        state,
                        "Dạ em đã bỏ món đó khỏi đơn hàng ạ.\n\n"
                        + _format_confirm_message(state, promotions=promotions),
                        None,
                    )
                return (
                    state,
                    f"Dạ em đã cập nhật lại đơn còn: {cart_display_name(state)} (tạm tính {format_vnd(_state_total(state))}).\n\n"
                    + side_question_reminder(state),
                    None,
                )

    # Allow changing or adding product mid-flow while keeping collected customer info.
    # parse_product_change đã chặn cụm trơ kiểu "5 hộp"/"-5 hộp" (không token sản phẩm)
    # để khi nhập số lượng không bị tự ý đổi sang SKU khác.
    cart = parse_product_change(text, products)
    add_other_intent = bool(re.search(r"\b(?:lay\s+)?them\b", norm))
    change_intent = bool(
        re.search(r"\b(doi y|doi san pham|doi lai|thoi lay|lay|chon|doi qua|doi sang|doi thanh|thay bang)\b", norm)
    )
    product_changed_this_turn = False
    if cart and (add_other_intent or change_intent or state.get("step") in {"product", "quantity", "confirm"}):
        cart = pick_cart_by_brand(text, cart, products)
        if add_other_intent and state.get("product_sku"):
            merge_cart_into_state(state, cart)
        else:
            _apply_cart_to_state(state, cart)
        product_changed_this_turn = True
        # if message also contains address/phone/name, capture them below by falling through

    # Multi-field capture at any step (name + phone + address in one message)
    name_guess, addr_guess = _extract_name_and_address(text)
    phone_guess = _extract_phone(text)

    if (
        product_changed_this_turn
        and state.get("step") in {"name", "phone", "address"}
        and not phone_guess
        and not addr_guess
        and not name_guess
    ):
        selected = cart_display_name(state)
        return (
            state,
            f"Dạ em đã cập nhật đơn hàng: {selected} (tạm tính {format_vnd(_state_total(state))}).\n\n"
            + side_question_reminder(state),
            None,
        )

    # Quick mid-flow edits (qty / phone / name) must run before contact capture so
    # an explicit "sửa sđt ..." is never swallowed as an address fragment.
    if not product_changed_this_turn and (
        (not phone_guess and not addr_guess)
        or (
            phone_guess
            and state.get("step") == "address"
            and re.search(r"\b(?:sua|doi|cap nhat)\s+(?:sdt|so dien thoai|dien thoai|phone)\b", norm)
        )
    ):
        edit_res = _try_mid_flow_edit(text, norm, state, promotions=promotions)
        if edit_res is not None:
            return edit_res

    has_new_contact = bool(
        phone_guess
        or addr_guess
        or (name_guess and not state.get("customer_name"))
        or (state.get("step") == "name" and _looks_like_name(text.strip()) and not phone_guess)
    )
    if state.get("step") in {"name", "phone", "address", "product"} and has_new_contact:
        # fill name
        if not state.get("customer_name"):
            raw_nm = name_guess or (
                text.strip()
                if state.get("step") == "name" and _looks_like_name(text.strip()) and not phone_guess and not addr_guess
                else ""
            )
            if raw_nm:
                raw_nm = re.sub(
                    r"(?:\s+(?:nha|nhé|nhe|ạ|em|shop|nhé\s+em|nha\s+em|ạ\s+em|đi|di))+$",
                    "",
                    raw_nm,
                    flags=re.IGNORECASE,
                ).strip(" ,.!?")
                state["customer_name"] = raw_nm
        # fill phone
        if not state.get("phone") and phone_guess:
            ok, cleaned = validate_vn_phone(phone_guess)
            if ok:
                state["phone"] = cleaned
        # fill address (thu thập tiệm tiến nếu thiếu phường/xã hoặc tỉnh/thành)
        address_prompt: str | None = None
        address_pending = False
        if not state.get("address") and addr_guess and len(addr_guess) >= 5:
            address_done, address_prompt = _merge_address_input(state, addr_guess)
            address_pending = not address_done
        # if user sent only phone while at name step
        if not state.get("customer_name") and not state.get("address") and phone_guess and state.get("step") == "name":
            # ask for name but keep phone
            state["step"] = "name"
            return state, f"Dạ em đã ghi nhận SĐT {phone_guess} ạ. Anh/chị cho em xin họ tên người nhận để em lên đơn đủ thông tin nhé?", None
        # decide next missing step
        if not state.get("customer_name"):
            state["step"] = "name"
            return state, "Dạ anh/chị cho em xin họ tên người nhận ạ?", None
        if not state.get("phone"):
            state["step"] = "phone"
            return state, f"Dạ em ghi nhận tên {state['customer_name']} ạ. Anh/chị cho em xin số điện thoại nhận hàng (đủ 10 số, bắt đầu bằng số 0) nhé?", None
        if address_pending:
            state["step"] = "address"
            return state, address_prompt or "", None
        if not state.get("address"):
            state["step"] = "address"
            return state, "Dạ em đã lưu SĐT ạ. Anh/chị gửi giúp em địa chỉ giao hàng (số nhà/đường hoặc thôn, phường/xã, tỉnh/thành phố) nhé! (Nếu không có số nhà cứ nhắn 'không có số nhà' kèm phường/xã và tỉnh/thành ạ)", None
        # all contact fields present
        if state.get("product_sku") and state.get("quantity"):
            state["step"] = "confirm"
            # if this message also asked to change product, mention it
            if cart and change_intent:
                return state, "Dạ em đã cập nhật sản phẩm mới và giữ nguyên thông tin nhận hàng ạ.\n\n" + _format_confirm_message(state, promotions=promotions), None
            return state, _format_confirm_message(state, promotions=promotions), None
        if state.get("product_sku"):
            state["step"] = "quantity"
            return state, f"Anh/chị muốn đặt số lượng bao nhiêu cho {state['product_name']} ({format_vnd(state['unit_price'])}) ạ?", None
        state["step"] = "product"
        hint = _sample_sku_hint(products)
        return state, f"Anh/chị muốn đặt sản phẩm nào ạ{hint}?", None

    step = state.get("step", "name")

    if step == "name":
        name = text.strip()
        if not _looks_like_name(name):
            # Khách bổ sung số lượng ("2 hũ nha", "3 hộp") ngay lúc bot đang hỏi họ tên -> cập nhật SL và hỏi lại tên
            if not phone_guess and not addr_guess:
                qty_only_m = re.fullmatch(
                    r"(?:cho\s+(?:anh|chi|em|minh)\s+|lay\s+|doi\s+(?:thanh|len|sang)\s+)?(\d{1,3})\s*(?:hu|hop|goi|loc|chai|lon|khay|chen|tho|cay|set)\b(?:\s*(?:nha|nhe|di|a|em|shop))?",
                    normalize_text(text),
                )
                if qty_only_m:
                    new_qty = int(qty_only_m.group(1))
                    if 1 <= new_qty <= 999:
                        state["quantity"] = new_qty
                        if state.get("items"):
                            state["items"][0]["quantity"] = new_qty
                        unit_p = int(state.get("unit_price") or 0)
                        prod_nm = state.get("product_name") or "sản phẩm"
                        total_txt = f" (tạm tính {format_vnd(unit_p * new_qty)})" if unit_p > 0 else ""
                        return (
                            state,
                            f"Dạ em đã cập nhật số lượng {new_qty} {infer_product_unit(prod_nm)} {prod_nm}{total_txt} ạ. "
                            "Anh/chị cho em xin họ tên người nhận nhé?",
                            None,
                        )
            rescue_cart = cart or parse_product_change(text, products)
            if rescue_cart and not phone_guess and not addr_guess:
                rescue_cart = pick_cart_by_brand(text, rescue_cart, products)
                # A quantity/promotion follow-up can contain enough generic product
                # words to fuzzy-match a different SKU. Keep the selected SKU when
                # its name is a better lexical fit for the customer's message.
                current_sku = str(state.get("product_sku") or "")
                current_product = next(
                    (p for p in products if str(p.get("sku") or "") == current_sku),
                    None,
                )
                if current_product and len(rescue_cart) == 1:
                    stop = {"yen", "chung", "duong", "phen", "loai", "san", "pham"}
                    msg_tokens = set(re.findall(r"\b[a-z0-9]{2,}\b", normalize_text(text))) - stop

                    def lexical_fit(product: dict[str, Any]) -> int:
                        product_tokens = set(
                            re.findall(r"\b[a-z0-9]{2,}\b", normalize_text(product.get("name", "")))
                        ) - stop
                        return len(msg_tokens & product_tokens)

                    if (
                        str(rescue_cart[0]["product"].get("sku") or "") != current_sku
                        and lexical_fit(current_product) > lexical_fit(rescue_cart[0]["product"])
                    ):
                        return (
                            state,
                            "Dạ em giữ đúng sản phẩm mình đang chọn ạ. Anh/chị cho em xin họ tên người nhận nhé?",
                            None,
                        )
                _apply_cart_to_state(state, rescue_cart)
                state["step"] = "name"
                return (
                    state,
                    f"Dạ em đã đổi sang {cart_display_name(state)} "
                    f"({format_vnd(state['unit_price'])}) ạ.\n\n"
                    "Anh/chị cho em xin họ tên người nhận nhé?",
                    None,
                )
            return state, "Dạ anh/chị vui lòng nhập lại họ tên người nhận giúp em nhé (ví dụ: Nguyễn Văn A).", None
        clean_name = re.sub(
            r"^(?:(?:anh|chị|chi|em|tôi|toi|mình|minh|cô|co|chú|chu|bác|bac)\s+)?(?:tên\s*(?:là|la)?\s+|là\s+|la\s+)",
            "",
            name,
            flags=re.IGNORECASE,
        ).strip()
        clean_name = re.sub(
            r"(?:\s+(?:nha|nhé|nhe|ạ|em|shop|nhé\s+em|nha\s+em|ạ\s+em|đi|di))+$",
            "",
            clean_name,
            flags=re.IGNORECASE,
        ).strip(" ,.!?")
        if clean_name:
            name = clean_name
        state["customer_name"] = name
        if detect_proxy_order_signal(name):
            state["is_proxy_order"] = True
        state["step"] = "phone"
        return state, f"Dạ em ghi nhận tên {name} ạ. Anh/chị cho em xin số điện thoại nhận hàng (đủ 10 số, bắt đầu bằng số 0) nhé?", None

    if step == "phone":
        ok, cleaned = validate_vn_phone(text)
        if not ok:
            # try extract
            pg = _extract_phone(text)
            if pg:
                ok, cleaned = validate_vn_phone(pg)
        if not ok:
            return (
                state,
                f"Dạ số '{text.strip()}' chưa hợp lệ (phải đủ 10 chữ số bắt đầu bằng số 0). Anh/chị nhập lại SĐT giúp em nhé!",
                None,
            )
        state["phone"] = cleaned
        state["step"] = "address"
        return state, "Dạ em đã lưu SĐT ạ. Anh/chị gửi giúp em địa chỉ giao hàng (số nhà/đường hoặc thôn, phường/xã, tỉnh/thành phố) nhé! (Nếu không có số nhà cứ nhắn 'không có số nhà' kèm phường/xã và tỉnh/thành ạ)", None

    if step == "address":
        if norm in STRICT_CONFIRM_EXACT or norm in PENDING_CART_CONFIRM_EXACT:
            return (
                state,
                "Dạ em cần thêm địa chỉ giao hàng chi tiết (số nhà/đường, phường/xã, tỉnh/thành phố) trước khi chốt đơn ạ!",
                None,
            )
        candidate = addr_guess if (addr_guess and len(addr_guess) >= 5) else text.strip()
        address_done, address_prompt = _merge_address_input(state, candidate)
        if not address_done:
            state["step"] = "address"
            return state, address_prompt or "", None
        if state.get("product_sku") and state.get("quantity"):
            state["step"] = "confirm"
            return state, _format_confirm_message(state, promotions=promotions), None
        if state.get("product_sku"):
            state["step"] = "quantity"
            return (
                state,
                f"Anh/chị muốn đặt số lượng bao nhiêu cho {state['product_name']} ({format_vnd(state['unit_price'])}) ạ?",
                None,
            )
        state["step"] = "product"
        hint = _sample_sku_hint(products)
        return state, f"Anh/chị muốn đặt sản phẩm nào ạ{hint}?", None
    if step == "product":
        cart = parse_cart_items(text, products)
        if not cart:
            # Khách chưa biết chọn món gì và hỏi xem gợi ý / vài sản phẩm ngay tại bước chọn sản phẩm
            if re.search(
                r"\b(?:vai\s+(?:san\s+pham|mau|sp|loai|mon)|xem\s+(?:san\s+pham|mau|sp|loai)|goi\s+y|tu\s+van|noi\s+bat|ban\s+chay|co\s+(?:gi|nhung\s+gi|san\s+pham\s+nao|mau\s+nao|loai\s+nao))\b",
                norm,
            ) and products:
                seen_cats: set[str] = set()
                sample: list[dict[str, Any]] = []
                for cand in products:
                    cat_k = str(cand.get("category") or "").strip().lower()
                    if cat_k and cat_k in seen_cats:
                        continue
                    if cat_k:
                        seen_cats.add(cat_k)
                    sample.append(cand)
                    if len(sample) >= 3:
                        break
                from app.matcher import detect_inferred_audiences

                req_auds = detect_inferred_audiences(normalize_text(text))
                if req_auds:
                    aud_sample = [
                        p for p in products
                        if req_auds & {normalize_text(str(t).replace("_", " ")) for t in (p.get("target_users") or [])}
                    ][:4]
                    if aud_sample:
                        sample = aud_sample
                if not req_auds and len(sample) < 3:
                    sample_skus = {p["sku"] for p in sample}
                    for cand in products:
                        if cand["sku"] not in sample_skus:
                            sample.append(cand)
                            sample_skus.add(cand["sku"])
                        if len(sample) >= 3:
                            break
                state["step"] = "choose_product"
                state["candidate_skus"] = [p["sku"] for p in sample]
                choices = "\n".join(
                    f"{i}. {p['name']}: {format_vnd(int(p['retail_price']))}"
                    for i, p in enumerate(sample, 1)
                )
                return (
                    state,
                    f"Dạ em gửi các mẫu phù hợp để anh/chị chọn ạ:\n{choices}\n\n"
                    f"Anh/chị nhắn số (1–{len(sample)}) hoặc tên mẫu muốn đặt để em lên đơn ngay nhé!",
                    None,
                )
            hint = _sample_sku_hint(products)
            return (
                state,
                f"Dạ em chưa tìm thấy sản phẩm khớp trong danh sách hiện có{hint}. Anh/chị nhập lại tên sản phẩm giúp em nhé!",
                None,
            )
        cart = pick_cart_by_brand(text, cart, products)
        p = cart[0]["product"]
        _apply_cart_to_state(state, cart)
        text_no_parens = normalize_text(re.sub(r"\([^)]*\)", " ", text))
        text_no_parens = strip_pack_spec_phrases(text_no_parens)
        explicit_unit_qty = bool(
            re.search(
                rf"\b\d{{1,3}}\s*(?:{QTY_UNITS_PATTERN}|x)\b",
                text_no_parens,
            )
        )
        if explicit_unit_qty and cart[0]["qty"] >= 1:
            if not state.get("customer_name"):
                state["step"] = "name"
                selected = cart_display_name(state)
                return (
                    state,
                    f"Dạ em đã ghi nhận {state['quantity']} {infer_product_unit(p['name'])} {selected} ạ.\n\nAnh/chị cho em xin họ tên người nhận nhé?",
                    None,
                )
            if not state.get("phone"):
                state["step"] = "phone"
                return state, "Dạ em đã ghi nhận sản phẩm ạ. Anh/chị cho em xin số điện thoại nhận hàng (đủ 10 số, bắt đầu bằng số 0) nhé?", None
            if not state.get("address"):
                state["step"] = "address"
                return state, "Dạ em đã ghi nhận sản phẩm ạ. Anh/chị gửi giúp em địa chỉ giao hàng nhé!", None
            state["step"] = "confirm"
            return state, _format_confirm_message(state, promotions=promotions), None
        state["step"] = "quantity"
        return (
            state,
            f"Dạ em chọn {p['name']} ({format_vnd(p['retail_price'])}). Anh/chị đặt số lượng bao nhiêu ạ?",
            None,
        )

    if step == "quantity":
        qty_prompt = "Dạ anh/chị nhập số lượng bằng số nguyên lớn hơn 0 giúp em nhé (ví dụ: 1, 2, 3)."
        if product_changed_this_turn:
            # Vừa đổi sản phẩm trong cùng tin nhắn: chưa chốt số lượng, hỏi lại số lượng của món mới.
            state["step"] = "quantity"
            return state, qty_prompt, None
        if re.search(r"-\s*\d", text or ""):
            # Số âm (vd '-5 hộp'): từ chối như số 0, giữ nguyên sản phẩm đang chọn.
            return state, qty_prompt, None
        m = re.search(r"\b(\d{1,4})\b", norm)
        if not m or int(m.group(1)) <= 0 or int(m.group(1)) > 999:
            return state, qty_prompt, None
        state["quantity"] = int(m.group(1))
        items = state.get("items") or []
        if items:
            items[0]["quantity"] = int(m.group(1))
            state["items"] = items
        state["total_price"] = _state_total(state)
        if not state.get("customer_name"):
            state["step"] = "name"
            return (
                state,
                f"Dạ em ghi nhận {state['quantity']} {infer_product_unit(str(state.get('product_name') or ''))} {cart_display_name(state)} ạ.\n\nAnh/chị cho em xin họ tên người nhận nhé?",
                None,
            )
        if not state.get("phone"):
            state["step"] = "phone"
            return state, "Dạ em đã ghi nhận số lượng ạ. Anh/chị cho em xin số điện thoại nhận hàng (đủ 10 số, bắt đầu bằng số 0) nhé?", None
        if not state.get("address"):
            state["step"] = "address"
            return state, "Dạ em đã ghi nhận số lượng ạ. Anh/chị gửi giúp em địa chỉ giao hàng nhé!", None
        state["step"] = "confirm"
        return state, _format_confirm_message(state, promotions=promotions), None

    if step == "confirm":
        if product_changed_this_turn:
            return (
                state,
                "Dạ em đã cập nhật sản phẩm mới và giữ nguyên thông tin nhận hàng ạ.\n\n"
                + _format_confirm_message(state, promotions=promotions),
                None,
            )
        edit_result = _try_edit_at_confirm(text, norm, state, products, promotions)
        if edit_result is not None:
            return edit_result
        has_negative_or_edit = bool(re.search(r"\b(?:khong|ko|chua|sua|doi|nham|sai|them|bot)\b", norm))
        is_confirmed = not has_negative_or_edit and (
            norm in STRICT_CONFIRM_EXACT
            or bool(re.search(r"\b(?:xac nhan|dong y|chot\s+(?:don|giup|gium|dum|luon|di|nha|nhe)|dat luon)\b", norm))
        )
        if is_confirmed:
            items = state.get("items") or []
            if len(items) > 1:
                total_price = _state_total(state)
                order_payload = {
                    "user_id": user_id,
                    "customer_name": state["customer_name"],
                    "phone": state["phone"],
                    "address": state["address"],
                    # Schema orders chỉ có 1 cột SKU: lưu item đầu làm khóa, liệt kê đủ danh sách trong product_name + items.
                    "product_sku": items[0]["sku"],
                    "product_name": cart_display_name(state),
                    "quantity": sum(int(i["quantity"]) for i in items),
                    "unit_price": int(items[0]["unit_price"]),
                    "total_price": total_price,
                    "items": items,
                    "status": "Mới",
                }
            else:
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
            if not defer_sheet_sync:
                sheet_res = sync_order_to_sheet(saved)
                if sheet_res.get("synced"):
                    db.mark_order_synced(saved["id"])
                    saved["sheet_synced"] = 1
            brand = load_bot_identity().get("brand_name") or "cửa hàng"
            if state.get("is_proxy_order"):
                recipient_line = (
                    f"Nhân viên {brand} sẽ sớm liên hệ số {saved['phone']} để xác nhận giao hàng "
                    f"cho người nhận ({saved['customer_name']}) ạ!"
                )
            else:
                recipient_line = (
                    f"Nhân viên {brand} sẽ sớm liên hệ số {saved['phone']} để xác nhận giao hàng cho anh/chị ạ!"
                )
            return (
                {},
                (
                    f"Dạ em đã tiếp nhận đơn hàng #{saved['id']} thành công (tổng tiền hàng {format_vnd(saved['total_price'])}).\n"
                    f"{recipient_line}"
                ),
                saved,
            )

        return (
            state,
            "Dạ anh/chị nhắn 'Xác nhận' để em lưu đơn, nhắn mục cần sửa (vd: 'sửa sđt ...', 'đổi 3 hộp', 'sửa địa chỉ ...') hoặc 'Hủy' nhé!",
            None,
        )

    return {}, "Dạ có lỗi nhỏ trong phiên đặt đơn, anh/chị nhắn 'Đặt hàng' để mình tạo lại nhé!", None
