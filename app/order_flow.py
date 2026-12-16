"""Máy trạng thái nhận đơn hàng 6 bước chuẩn (Kiểm tra SĐT 10 số + Xác nhận trước khi lưu)."""

from __future__ import annotations

import re
from typing import Any

from app.config import load_bot_identity
from app.database import Database
from app.pricing import (
    QTY_UNITS_PATTERN,
    format_vnd,
    get_sku_promo,
    infer_product_unit,
    normalize_text,
    parse_cart_items,
    strip_pack_spec_phrases,
)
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


def _format_confirm_message(
    state: dict[str, Any], promotions: dict[str, Any] | None = None
) -> str:
    total = _state_total(state)
    state["total_price"] = total
    product_lines = _format_order_item_lines(state, promotions=promotions)
    return (
        "Dạ em gửi lại thông tin đơn hàng để anh/chị kiểm tra trước khi chốt:\n\n"
        "Thông tin nhận hàng:\n"
        f"- Người nhận: {state['customer_name']}\n"
        f"- SĐT: {state['phone']}\n"
        f"- Địa chỉ: {state['address']}\n\n"
        "Sản phẩm đặt mua:\n"
        f"{product_lines}\n"
        f"- Tổng tiền hàng: {format_vnd(total)} (chưa gồm phí ship)\n\n"
        "Anh/chị nhắn 'Xác nhận' để chốt đơn hoặc 'Hủy' nếu cần chỉnh lại nhé!"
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


def _format_order_start_intro(state: dict[str, Any], show_sku: bool = False) -> str:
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
    price_part = (
        f"(mã {state['product_sku']}, {format_vnd(state['unit_price'])})"
        if show_sku
        else f"({format_vnd(state['unit_price'])})"
    )
    return f"Dạ em lên đơn {qty_str} {state['product_name']} {price_part} ạ.\n\n"


def start_order_flow(
    text: str,
    products: list[dict[str, Any]],
    last_products: list[str] | None = None,
    show_sku: bool = False,
    prefer_sku: str | None = None,
) -> tuple[dict[str, Any], str]:
    """Khởi tạo luồng đặt đơn 6 bước; tự điền sẵn sản phẩm & số lượng nếu khách đã nêu."""
    state: dict[str, Any] = {"active": True, "step": "name"}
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
            num_idx = parse_numeric_choice(text, len(candidates))
            if num_idx is not None:
                cart = [{"product": candidates[num_idx], "qty": 1}]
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
    intro = _format_order_start_intro(state, show_sku)
    return state, intro + "Anh/chị cho em xin họ tên người nhận nhé?"


def start_order_from_cart(
    cart_items: list[dict[str, Any]], show_sku: bool = False
) -> tuple[dict[str, Any], str]:
    """Khởi tạo luồng đặt đơn từ giỏ đã chốt giá (hard_pricing_cart)."""
    state: dict[str, Any] = {"active": True, "step": "name"}
    _apply_cart_to_state(state, cart_items)
    intro = _format_order_start_intro(state, show_sku)
    return state, intro + "Anh/chị cho em xin họ tên người nhận nhé?"


def _extract_phone(text: str) -> str | None:
    m = re.search(r"(?<!\d)(0\d{9})(?!\d)", re.sub(r"[\s\.\-\(\)]", "", text))
    return m.group(1) if m else None


_CONFIRM_AS_NAME_BLOCK = {
    "ok",
    "yes",
    "chot",
    "chot don",
    "xac nhan",
    "dong y",
    "dat luon",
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
    if not norm or norm in _CONFIRM_AS_NAME_BLOCK:
        return False
    if re.search(r"\b(xac nhan|dong y|dat luon|chot don|dat hang|dia chi|huy don)\b", norm):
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


def is_side_question(text: str, norm: str | None = None) -> bool:
    """Nhận diện tin nhắn hỏi ngang/rẽ nhánh khi đang đặt dở (câu hỏi hoặc mở đầu bằng từ dẫn hỏi)."""
    raw = text or ""
    n = normalize_text(raw) if norm is None else norm
    if n in STRICT_CONFIRM_EXACT or n in CANCEL_WORDS:
        return False
    if any(n.startswith(p) for p in _SIDE_QUESTION_LEADS):
        return True
    return "?" in raw


def has_contact_payload(text: str) -> bool:
    """True khi tin nhắn chứa sẵn dữ liệu liên hệ có nhãn (SĐT/họ tên/địa chỉ) — không phải câu hỏi ngang."""
    raw = text or ""
    if _extract_phone(raw):
        return True
    norm = normalize_text(raw)
    return any(
        k in norm
        for k in ("ho ten", "sdt", "dien thoai", "dia chi")
    ) and not (
        "?" in raw and not _extract_phone(raw) and "ho ten" not in norm and "dia chi" not in norm
    )


def side_question_reminder(state: dict[str, Any]) -> str:
    """Câu nhắc quay lại đúng bước đặt hàng đang dở sau khi trả lời câu hỏi ngang."""
    step = state.get("step", "name")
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
    m_name = re.search(r"(?:họ\s*tên|ho\s*ten|tên|ten)\s*[:\-]?\s*([A-Za-zÀ-ỹĐđ\s]{2,60})", raw, flags=re.IGNORECASE)
    if m_name:
        cand = m_name.group(1).strip(" ,.-")
        # stop at phone/address keywords
        cand = re.split(r"\b(?:sđt|sdt|phone|điện\s*thoại|dien\s*thoai|địa\s*chỉ|dia\s*chi|dc)\b", cand, maxsplit=1, flags=re.IGNORECASE)[0].strip(" ,.-")
        cand = re.sub(r"^(?:mình|minh|em|tôi|toi|anh|chị|chi)\s*(?:là|la)\s*", "", cand, flags=re.IGNORECASE).strip(" ,.-")
        if _looks_like_name(cand):
            name = cand
    if not name and "?" not in raw:
        # first segment before comma/phone (chỉ khi không phải câu hỏi ngang)
        first = re.split(r"[,|\n]", raw)[0].strip()
        first = re.split(r"\b(?:sđt|sdt|phone|điện\s*thoại|dien\s*thoai)\b", first, maxsplit=1, flags=re.IGNORECASE)[0].strip(" ,.-")
        if _looks_like_name(first) and len(first.split()) >= 2:
            name = first
    # if no explicit addr marker but there is a comma-separated chunk that looks like address
    if not addr:
        # try to take text after phone as address
        if phone:
            after = raw
            after = re.sub(r".*?" + re.escape(phone), "", after, count=1, flags=re.IGNORECASE).strip(" ,.-")
            after = re.sub(r"^(?:địa\s*chỉ|dia\s*chi|dc|đ/c)\s*[:\-]?\s*", "", after, flags=re.IGNORECASE).strip(" ,.-")
            if len(after) >= 8:
                addr = after
    return name, addr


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

    if norm in CANCEL_WORDS or any(w in norm for w in CANCEL_SUBSTRINGS):
        return {}, "Dạ em đã hủy thao tác đặt đơn ạ. Anh/chị cần hỗ trợ thêm cứ nhắn em nhé!", None

    if state.get("step") == "choose_product":
        by_sku = {p["sku"]: p for p in products}
        allowed = [by_sku[sku] for sku in state.get("candidate_skus", []) if sku in by_sku]
        num_idx = parse_numeric_choice(text, len(allowed))
        if num_idx is not None:
            cart = [{"product": allowed[num_idx], "qty": 1}]
        else:
            cart = pick_cart_by_brand(text, parse_cart_items(text, allowed), allowed)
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
        selected = cart_display_name(state)
        return (
            state,
            f"Dạ em đã ghi nhận {selected} ạ.\n\nAnh/chị cho em xin họ tên người nhận nhé?",
            None,
        )

    # Allow changing product mid-flow while keeping collected customer info.
    # parse_product_change đã chặn cụm trơ kiểu "5 hộp"/"-5 hộp" (không token sản phẩm)
    # để khi nhập số lượng không bị tự ý đổi sang SKU khác.
    cart = parse_product_change(text, products)
    change_intent = bool(re.search(r"\b(doi y|doi san pham|doi lai|thoi lay|lay|chon|doi qua|doi thanh|thay bang)\b", norm))
    product_changed_this_turn = False
    if cart and (change_intent or state.get("step") in {"product", "quantity", "confirm"}):
        cart = pick_cart_by_brand(text, cart, products)
        _apply_cart_to_state(state, cart)
        product_changed_this_turn = True
        # if message also contains address/phone/name, capture them below by falling through

    # Multi-field capture at any step (name + phone + address in one message)
    name_guess, addr_guess = _extract_name_and_address(text)
    phone_guess = _extract_phone(text)
    has_new_contact = bool(
        phone_guess
        or addr_guess
        or (name_guess and not state.get("customer_name"))
        or (state.get("step") == "name" and _looks_like_name(text.strip()) and not phone_guess)
    )
    if state.get("step") in {"name", "phone", "address"} and has_new_contact:
        # fill name
        if not state.get("customer_name"):
            if name_guess:
                state["customer_name"] = name_guess
            elif state.get("step") == "name" and _looks_like_name(text.strip()) and not phone_guess and not addr_guess:
                state["customer_name"] = text.strip()
        # fill phone
        if not state.get("phone") and phone_guess:
            ok, cleaned = validate_vn_phone(phone_guess)
            if ok:
                state["phone"] = cleaned
        # fill address
        if not state.get("address") and addr_guess and len(addr_guess) >= 5:
            state["address"] = addr_guess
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
        if not state.get("address"):
            state["step"] = "address"
            return state, "Dạ em đã lưu SĐT ạ. Anh/chị cho em xin địa chỉ giao hàng chi tiết (số nhà, phường/xã, tỉnh/thành) nhé?", None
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
            return state, "Dạ anh/chị vui lòng nhập lại họ tên người nhận giúp em nhé (ví dụ: Nguyễn Văn A).", None
        state["customer_name"] = name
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
        return state, "Dạ em đã lưu SĐT ạ. Anh/chị cho em xin địa chỉ giao hàng chi tiết (số nhà, phường/xã, tỉnh/thành) nhé?", None

    if step == "address":
        addr = text.strip()
        if addr_guess and len(addr_guess) >= 5:
            addr = addr_guess
        if len(addr) < 5:
            return state, "Dạ địa chỉ hơi ngắn, anh/chị ghi rõ hơn giúp bên giao hàng dễ tìm nhé!", None
        state["address"] = addr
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
        has_negative_or_edit = bool(re.search(r"\b(?:khong|ko|chua|sua|doi|nham|sai|them|bot)\b", norm))
        is_confirmed = not has_negative_or_edit and (
            norm in STRICT_CONFIRM_EXACT
            or bool(re.search(r"\b(?:xac nhan|dong y|chot don|dat luon)\b", norm))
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
            return (
                {},
                (
                    f"Dạ em đã tiếp nhận đơn hàng #{saved['id']} thành công (tổng tiền hàng {format_vnd(saved['total_price'])}).\n"
                    f"Nhân viên {brand} sẽ sớm liên hệ số {saved['phone']} để xác nhận giao hàng cho anh/chị ạ!"
                ),
                saved,
            )

        return (
            state,
            "Dạ anh/chị nhắn 'Xác nhận' để em lưu đơn, hoặc nhắn 'Hủy' nếu muốn chỉnh lại thông tin nhé!",
            None,
        )

    return {}, "Dạ có lỗi nhỏ trong phiên đặt đơn, anh/chị nhắn 'Đặt hàng' để mình tạo lại nhé!", None
