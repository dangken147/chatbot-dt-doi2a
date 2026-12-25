"""6 Deterministic Commerce Tools + OpenAI Function-Calling Schemas cho Enterprise Sales Agent."""

from __future__ import annotations

import re
from typing import Any

from rapidfuzz import fuzz

from app.database import Database
from app.guardrails import (
    answer_cert_question,
    answer_promo_claim,
    detect_policy_query,
    format_shipping_reply,
    is_cert_question,
    lookup_company_profile_answer,
)
from app.pricing import (
    calculate_cart,
    format_sku_promo_label,
    format_vnd,
    get_sku_promo,
    infer_product_unit,
    is_online_product,
    normalize_text,
)
from app.qa_rag import search_qa_hybrid

VN_PHONE_RE = re.compile(r"^0[35789]\d{8}$")
_ORDINAL_SKU_RE = re.compile(r"^(?:mau|so|sp|#)?\s*(\d{1,2})$", re.IGNORECASE)
_QUESTION_ADDR_RE = re.compile(
    r"(?:\?|\b(?:bao nhieu|gia sao|may ngay|co freeship|co giam|co khuyen mai|ship bao nhieu|thanh toan|la gi|nhu the nao)\b)",
    re.IGNORECASE,
)

_AUDIENCE_SYNONYMS: dict[str, tuple[str, ...]] = {
    "tre em": ("tre em", "be", "em be", "chau", "con nho", "nhi", "kid", "baby"),
    "nguoi lon tuoi": ("nguoi lon tuoi", "nguoi gia", "ong ba", "bo me", "ba me", "cao tuoi", "lon tuoi"),
    "nguoi an kieng": ("nguoi an kieng", "an kieng", "tieu duong", "khong duong", "it duong", "giam can", "eat clean"),
    "qua tang": ("qua tang", "bieu", "tang qua", "hop qua", "qua tet", "bieu tang"),
    "gia dinh": ("gia dinh", "ca nha", "moi nguoi"),
}

AGENT_TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "search_products",
            "description": (
                "Tìm sản phẩm DT Food trong bảng giá SQLite theo từ khóa, đối tượng (trẻ em, người lớn tuổi, "
                "người ăn kiêng, quà tặng, gia đình) hoặc tầm giá. Luôn gọi tool này trước khi giới thiệu sản phẩm hoặc báo giá."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Từ khóa tên sản phẩm, hương vị hoặc nhu cầu."},
                    "audience": {"type": "string", "description": "Nhóm đối tượng: tre em, nguoi lon tuoi, nguoi an kieng, qua tang, gia dinh."},
                    "max_price": {"type": "integer", "description": "Giá tối đa tính bằng VND (vd 100000)."},
                    "min_price": {"type": "integer", "description": "Giá tối thiểu tính bằng VND."},
                    "exclude_skus": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Danh sách mã SKU muốn loại trừ khi khách hỏi xem mẫu khác.",
                    },
                    "limit": {"type": "integer", "description": "Số sản phẩm tối đa muốn lấy (1-6, mặc định 5)."},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "quote_cart",
            "description": (
                "Tính chính xác tổng tiền hàng và quà tặng khuyến mãi cho 1 hoặc nhiều sản phẩm với số lượng cụ thể. "
                "TUYỆT ĐỐI không tự nhẩm tiền; luôn gọi tool này khi khách hỏi tính tổng, mua nhiều món hoặc hỏi ưu đãi theo số lượng."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "items": {
                        "type": "array",
                        "description": "Danh sách sản phẩm cần tính tiền.",
                        "items": {
                            "type": "object",
                            "properties": {
                                "sku": {"type": "string", "description": "Mã SKU thật trong catalog (hoặc số thứ tự 1..N từ danh sách vừa gửi)."},
                                "qty": {"type": "integer", "description": "Số lượng nguyên dương (>=1)."},
                            },
                            "required": ["sku", "qty"],
                        },
                    }
                },
                "required": ["items"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "lookup_knowledge",
            "description": (
                "Tra cứu thông tin chính thức của DT Food: chính sách giao hàng/phí ship, thanh toán (COD/QR/chuyển khoản), "
                "đổi trả, bảo quản, hạn sử dụng, chứng nhận, địa chỉ/chi nhánh công ty, chương trình khuyến mãi chung."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Câu hỏi hoặc chủ đề cần tra cứu."},
                    "topic": {
                        "type": "string",
                        "description": "Tùy chọn phân loại: shipping, payment, promo, company, policy, usage.",
                    },
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "prepare_order_summary",
            "description": (
                "Cập nhật đơn nháp và tạo bảng tóm tắt đơn hàng (chưa lưu đơn thật). "
                "Gọi khi khách muốn đặt hàng hoặc cung cấp/sửa sản phẩm, số lượng, tên người nhận, SĐT, địa chỉ. "
                "Tool sẽ báo thiếu trường nào hoặc trả bảng tóm tắt chuẩn để bạn gửi khách kiểm tra trước khi xác nhận."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "items": {
                        "type": "array",
                        "description": "Danh sách sản phẩm đặt mua (truyền khi khách chọn mới hoặc đổi món/số lượng).",
                        "items": {
                            "type": "object",
                            "properties": {
                                "sku": {"type": "string"},
                                "qty": {"type": "integer"},
                            },
                            "required": ["sku", "qty"],
                        },
                    },
                    "customer_name": {"type": "string", "description": "Tên người nhận hàng."},
                    "phone": {"type": "string", "description": "Số điện thoại Việt Nam 10 chữ số."},
                    "address": {"type": "string", "description": "Địa chỉ giao hàng chi tiết."},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "confirm_order",
            "description": (
                "Ghi đơn hàng chính thức vào hệ thống và đồng bộ Google Sheets. "
                "CHỈ gọi sau khi khách đã xem bảng tóm tắt ở lượt trước và nhắn xác nhận đồng ý chốt đơn."
            ),
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "cancel_order",
            "description": "Hủy đơn hàng nháp hoặc giỏ hàng tạm hiện tại khi khách không muốn đặt nữa.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "escalate_to_human",
            "description": (
                "Chuyển yêu cầu sang nhân viên hỗ trợ thật (tạo phiếu hỗ trợ + trả Hotline). "
                "Dùng khi khách yêu cầu gặp nhân viên, khiếu nại/bể vỡ, hỏi mua sỉ/đại lý/tuyển dụng, "
                "hỏi bệnh lý y khoa đặc thù hoặc câu hỏi ngoài dữ liệu sau khi tra cứu."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "reason": {"type": "string", "description": "Tóm tắt ngắn gọn lý do cần nhân viên hỗ trợ."},
                    "customer_phone": {"type": "string", "description": "SĐT khách để lại nếu có."},
                },
                "required": ["reason"],
            },
        },
    },
]


def validate_vn_phone(raw: str) -> tuple[bool, str]:
    """Kiểm tra SĐT di động Việt Nam hợp lệ đúng 10 chữ số (đầu 03/05/07/08/09)."""
    cleaned = re.sub(r"[\s.\-()]", "", (raw or "").strip())
    return bool(VN_PHONE_RE.match(cleaned)), cleaned


def _coerce_int(value: Any, default: int | None = None) -> int | None:
    if value is None or isinstance(value, bool):
        return default
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(round(value))
    s = str(value).strip()
    if not s:
        return default
    s_clean = re.sub(r"[.,_\s]", "", s)
    if re.fullmatch(r"-?\d+", s_clean):
        try:
            return int(s_clean)
        except ValueError:
            return default
    try:
        return int(round(float(s.replace(",", "."))))
    except ValueError:
        return default


def _is_question_like_address(raw: str) -> bool:
    s = (raw or "").strip()
    if len(s) < 6:
        return True
    norm = normalize_text(s)
    if _QUESTION_ADDR_RE.search(s) or _QUESTION_ADDR_RE.search(norm):
        return True
    return False


def _canonical_audiences(raw_text: str) -> set[str]:
    norm = normalize_text(raw_text)
    if not norm:
        return set()
    found: set[str] = set()
    for canon, aliases in _AUDIENCE_SYNONYMS.items():
        for alias in aliases:
            if re.search(rf"(?<![a-z0-9]){re.escape(alias)}(?![a-z0-9])", norm):
                found.add(canon)
                break
    return found


def _product_audiences(p: dict[str, Any]) -> set[str]:
    joined = " ".join(str(x).replace("_", " ") for x in (p.get("target_users") or []))
    out = _canonical_audiences(joined)
    for raw in p.get("target_users") or []:
        n = normalize_text(str(raw).replace("_", " "))
        if n:
            out.add(n)
    return out


def _sanitize_copy(text: str) -> str:
    return re.sub(r"\bquy\s+cách\b", "đóng gói", text or "", flags=re.IGNORECASE)


class AgentToolExecutor:
    """Thực thi 6 Commerce Tools tất định, gom sự thật đã xác minh cho Verifier và giữ rào chắn chốt đơn 2 bước."""

    def __init__(
        self,
        db: Database,
        user_id: str,
        channel: str,
        session: dict[str, Any],
        *,
        turn_id: int,
        identity: dict[str, Any],
        company_profile: dict[str, Any],
        promotions: dict[str, Any],
        policies_cfg: dict[str, Any],
        products: list[dict[str, Any]],
        qa_list: list[dict[str, Any]],
        known_customer_phone: str = "",
        raw_user_message: str = "",
        dry_run: bool = False,
    ) -> None:
        self.db = db
        self.user_id = user_id
        self.channel = channel
        self.session = session
        self.turn_id = int(turn_id)
        self.identity = identity
        self.company_profile = company_profile
        self.promotions = promotions
        self.policies_cfg = policies_cfg
        self.products = products
        self.qa_list = qa_list
        self.known_customer_phone = known_customer_phone
        self.raw_user_message = raw_user_message
        self.dry_run = dry_run

        self.by_sku: dict[str, dict[str, Any]] = {
            str(p.get("sku") or "").strip().upper(): p for p in products if p.get("sku")
        }
        self.verified_facts: list[str] = []
        self.cards: list[dict[str, Any]] = []
        self.order_saved: dict[str, Any] | None = None
        self.support_saved: dict[str, Any] | None = None
        self.last_intent: str = "general"
        self.fallback_render: str = ""

    def _resolve_sku(self, raw_sku: Any) -> dict[str, Any] | None:
        s = str(raw_sku or "").strip()
        if not s:
            return None
        upper = s.upper()
        if upper in self.by_sku:
            return self.by_sku[upper]
        # Cho phép giải mã số thứ tự "1", "mẫu 2" dựa trên last_products gần nhất
        m_ord = _ORDINAL_SKU_RE.match(normalize_text(s))
        if m_ord:
            idx = int(m_ord.group(1)) - 1
            last = self.session.get("last_products") or []
            if 0 <= idx < len(last):
                return self.by_sku.get(str(last[idx]).upper())
        # Khớp theo tên nếu model lỡ truyền tên sản phẩm thay vì SKU
        norm_s = normalize_text(s)
        if len(norm_s) >= 4:
            best_p: dict[str, Any] | None = None
            best_sc = 0.0
            for p in self.products:
                sc = fuzz.token_set_ratio(norm_s, normalize_text(p.get("name") or ""))
                if sc > best_sc:
                    best_sc = sc
                    best_p = p
            if best_p and best_sc >= 82.0:
                return best_p
        return None

    def _build_card(self, p: dict[str, Any]) -> dict[str, Any]:
        price = int(p.get("retail_price") or 0)
        return {
            "sku": p["sku"],
            "name": p["name"],
            "brand": p.get("brand") or "",
            "retail_price": price,
            "price_display": format_vnd(price) if price > 0 else "Liên hệ báo giá",
            "buy_url": p.get("buy_url") or "",
            "target_users": p.get("target_users") or [],
        }

    def execute(self, name: str, arguments: dict[str, Any] | None) -> dict[str, Any]:
        args = arguments if isinstance(arguments, dict) else {}
        handlers = {
            "search_products": self._tool_search_products,
            "quote_cart": self._tool_quote_cart,
            "lookup_knowledge": self._tool_lookup_knowledge,
            "prepare_order_summary": self._tool_prepare_order_summary,
            "confirm_order": self._tool_confirm_order,
            "cancel_order": self._tool_cancel_order,
            "escalate_to_human": self._tool_escalate_to_human,
        }
        fn = handlers.get(name)
        if fn is None:
            return {"ok": False, "error": f"unknown_tool:{name}"}
        return fn(args)

    def _tool_search_products(self, args: dict[str, Any]) -> dict[str, Any]:
        self.last_intent = "product_price_recommend"
        query = str(args.get("query") or "").strip()
        audience_raw = str(args.get("audience") or "").strip()
        max_price = _coerce_int(args.get("max_price"), None)
        min_price = _coerce_int(args.get("min_price"), None)
        limit = _coerce_int(args.get("limit"), 5) or 5
        limit = max(1, min(6, limit))

        excluded: set[str] = set()
        raw_excl = args.get("exclude_skus")
        if isinstance(raw_excl, list):
            for item in raw_excl:
                p_ex = self._resolve_sku(item)
                if p_ex:
                    excluded.add(p_ex["sku"].upper())
                elif str(item or "").strip():
                    excluded.add(str(item).strip().upper())

        aud_targets = _canonical_audiences(f"{audience_raw} {query}")
        norm_q = normalize_text(query)
        q_tokens = [t for t in norm_q.split() if len(t) >= 2]

        scored: list[tuple[float, dict[str, Any]]] = []
        for p in self.products:
            sku_up = str(p["sku"]).upper()
            if sku_up in excluded:
                continue
            price = int(p.get("retail_price") or 0)
            if max_price is not None and (price <= 0 or price > max_price):
                continue
            if min_price is not None and price < min_price:
                continue

            p_auds = _product_audiences(p)
            if audience_raw and aud_targets and not (aud_targets & p_auds):
                continue

            score = 0.0
            if aud_targets and (aud_targets & p_auds):
                score += 40.0
            if norm_q:
                hay = normalize_text(
                    " ".join(
                        [
                            str(p.get("sku") or ""),
                            str(p.get("name") or ""),
                            str(p.get("brand") or ""),
                            str(p.get("category") or ""),
                            " ".join(str(x) for x in (p.get("synonyms") or [])),
                            " ".join(str(x) for x in (p.get("target_users") or [])),
                            str(p.get("notes") or ""),
                        ]
                    )
                )
                if norm_q == normalize_text(p["sku"]):
                    score += 120.0
                elif norm_q in hay:
                    score += 55.0
                if q_tokens:
                    overlap = sum(1 for t in q_tokens if t in hay)
                    score += (overlap / len(q_tokens)) * 35.0
                score += fuzz.token_set_ratio(norm_q, normalize_text(p.get("name") or "")) * 0.35
                # Bỏ qua sản phẩm hoàn toàn không khớp query khi không lọc theo audience/giá
                if not aud_targets and max_price is None and min_price is None and score < 32.0:
                    continue
            else:
                score += 15.0

            if is_online_product(p):
                score += 6.0
            if price > 0:
                score += 3.0
            scored.append((score, p))

        scored.sort(key=lambda x: (-x[0], int(x[1].get("retail_price") or 999_999_999)))
        hits = [p for _, p in scored[:limit]]

        # Nếu lọc online + giá không ra nhưng không chỉ định audience, trả danh sách rỗng rõ ràng
        if not hits:
            return {
                "ok": True,
                "count": 0,
                "products": [],
                "message": "Không tìm thấy sản phẩm khớp trực tiếp trong danh mục hiện có.",
            }

        items_out: list[dict[str, Any]] = []
        fact_lines: list[str] = []
        render_lines: list[str] = []
        self.cards = []
        for idx, p in enumerate(hits, 1):
            price = int(p.get("retail_price") or 0)
            orderable = price > 0 and is_online_product(p)
            price_display = format_vnd(price) if price > 0 else "liên hệ báo giá"
            promo_rule = get_sku_promo(p["sku"], self.promotions)
            promo_label = format_sku_promo_label(promo_rule, p["name"]) if promo_rule else ""
            notes = _sanitize_copy(str(p.get("notes") or "").strip())
            items_out.append(
                {
                    "index": idx,
                    "sku": p["sku"],
                    "name": _sanitize_copy(p["name"]),
                    "brand": p.get("brand") or "",
                    "retail_price": price if price > 0 else None,
                    "price_display": price_display,
                    "orderable": orderable,
                    "sales_channel": p.get("sales_channel") or "online",
                    "target_users": p.get("target_users") or [],
                    "promo": promo_label,
                    "notes": notes,
                }
            )
            self.cards.append(self._build_card(p))
            line = f"{idx}. {_sanitize_copy(p['name'])}: {price_display}"
            if promo_label:
                fact_lines.append(f"{line} (Ưu đãi: {promo_label})")
            else:
                fact_lines.append(line)
            render_lines.append(line)

        self.session["last_products"] = [p["sku"] for p in hits]
        self.verified_facts.extend(fact_lines)
        self.fallback_render = (
            "Dạ em gửi các mẫu phù hợp để anh/chị tham khảo ạ:\n"
            + "\n".join(render_lines)
            + "\n\nAnh/chị nhắn số (1, 2...) hoặc tên mẫu muốn xem kỹ/đặt hàng nhé!"
        )
        return {"ok": True, "count": len(items_out), "products": items_out}

    def _parse_item_list(self, raw_items: Any) -> tuple[list[dict[str, Any]], list[str]]:
        if not isinstance(raw_items, list) or not raw_items:
            return [], ["Danh sách sản phẩm trống."]
        merged: dict[str, dict[str, Any]] = {}
        order_keys: list[str] = []
        errors: list[str] = []
        for entry in raw_items[:10]:
            if not isinstance(entry, dict):
                errors.append("Mục sản phẩm không hợp lệ.")
                continue
            p = self._resolve_sku(entry.get("sku"))
            if not p:
                errors.append(f"Không tìm thấy sản phẩm '{entry.get('sku')}' trong danh mục.")
                continue
            price = int(p.get("retail_price") or 0)
            if price <= 0:
                errors.append(f"Sản phẩm '{p['name']}' hiện chưa có giá bán lẻ niêm yết (vui lòng liên hệ báo giá).")
                continue
            qty = _coerce_int(entry.get("qty"), None)
            if qty is None or qty < 1 or qty > 999:
                errors.append(f"Số lượng cho '{p['name']}' phải là số nguyên dương (1-999).")
                continue
            sku_key = p["sku"].upper()
            if sku_key in merged:
                merged[sku_key]["qty"] += qty
            else:
                merged[sku_key] = {"product": p, "qty": qty}
                order_keys.append(sku_key)
        return [merged[k] for k in order_keys], errors

    def _tool_quote_cart(self, args: dict[str, Any]) -> dict[str, Any]:
        self.last_intent = "product_price_recommend"
        cart_items, errors = self._parse_item_list(args.get("items"))
        if errors or not cart_items:
            return {"ok": False, "error": "; ".join(errors) or "invalid_items"}

        calc = calculate_cart(cart_items, promotions=self.promotions)
        lines_out: list[dict[str, Any]] = []
        gifts_out: list[str] = list(calc.get("promo_gifts") or [])
        fact_lines: list[str] = []
        render_lines: list[str] = []
        for item in calc["lines"]:
            unit = item.get("unit_label") or infer_product_unit(item["name"])
            line_entry: dict[str, Any] = {
                "sku": item["sku"],
                "name": _sanitize_copy(item["name"]),
                "qty": item["qty"],
                "unit": unit,
                "unit_price": item["unit_price"],
                "unit_price_display": format_vnd(item["unit_price"]),
                "subtotal": item["line_total"],
                "subtotal_display": format_vnd(item["line_total"]),
            }
            line_txt = (
                f"- {item['qty']} {unit} {_sanitize_copy(item['name'])} "
                f"({format_vnd(item['unit_price'])}/{unit}): {format_vnd(item['line_total'])}"
            )
            promo_gift = str(item.get("promo_gift") or "").strip()
            if promo_gift:
                line_entry["gift"] = promo_gift
                line_txt += f" | Ưu đãi: {promo_gift}"
            else:
                promo_rule = get_sku_promo(item["sku"], self.promotions)
                if promo_rule:
                    line_entry["available_promo"] = format_sku_promo_label(promo_rule, item["name"])
            if item.get("promo_hint"):
                line_entry["promo_hint"] = str(item["promo_hint"])
            lines_out.append(line_entry)
            fact_lines.append(line_txt)
            render_lines.append(line_txt)

        total_price = int(calc["subtotal"])
        total_display = format_vnd(total_price)
        fact_lines.append(f"Tổng tiền hàng: {total_display} (chưa gồm phí ship).")
        for g in gifts_out:
            fact_lines.append(g)

        order_state = self.session.setdefault("order_state", {})
        order_state["draft_cart"] = [{"sku": it["sku"], "qty": it["qty"]} for it in calc["lines"]]
        self.verified_facts.extend(fact_lines)
        self.fallback_render = (
            "Dạ em tính tổng tiền hàng cho anh/chị ạ:\n"
            + "\n".join(render_lines)
            + f"\nTổng tiền hàng: {total_display} (chưa gồm phí ship).\n"
            + "Anh/chị muốn em lên đơn hay điều chỉnh thêm gì không ạ?"
        )
        return {
            "ok": True,
            "items": lines_out,
            "gifts": gifts_out,
            "total_price": total_price,
            "total_display": total_display,
            "shipping_note": "chưa gồm phí ship",
        }

    def _tool_lookup_knowledge(self, args: dict[str, Any]) -> dict[str, Any]:
        self.last_intent = "company_qa"
        query = str(args.get("query") or "").strip()
        topic = normalize_text(str(args.get("topic") or ""))
        norm = normalize_text(query)
        hotline = str(self.identity.get("hotline") or "").strip()

        parts: list[str] = []
        sources: list[str] = []

        # 1. Chính sách giao hàng / ship
        if topic == "shipping" or any(k in norm for k in ("ship", "giao hang", "van chuyen", "phi giao")):
            ship_txt = format_shipping_reply(self.promotions, hotline)
            if ship_txt:
                parts.append(ship_txt)
                sources.append("shipping_policy")

        # 2. Khuyến mãi chung
        if topic == "promo" or any(k in norm for k in ("khuyen mai", "uu dai", "giam gia", "tang kem", "mua may tang")):
            promo_txt = answer_promo_claim(
                norm, self.promotions, self.identity, raw_text=query, keep_all_categories=True
            )
            if promo_txt:
                parts.append(promo_txt)
                sources.append("promotions")
                self.last_intent = "promo_policy"

        # 3. Chính sách cửa hàng (thanh toán, đổi trả, bảo hành, giao hàng...)
        pol = detect_policy_query(query, norm, self.policies_cfg, self.identity)
        if pol:
            content = str(pol.get("content") or pol.get("draft") or pol.get("reply") or "").strip()
            if content:
                parts.append(f"[{pol.get('title') or pol.get('key')}] {content}")
                sources.append(f"policy:{pol.get('key')}")
                self.last_intent = f"policy_{pol.get('key')}"

        # 4. Hồ sơ công ty & chứng nhận
        if is_cert_question(norm):
            cert_txt = answer_cert_question(norm, self.company_profile)
            if cert_txt:
                parts.append(cert_txt)
                sources.append("company_cert")
        prof_txt = lookup_company_profile_answer(query, self.company_profile)
        if prof_txt:
            parts.append(prof_txt)
            sources.append("company_profile")

        # 5. Exact keyword Q&A + Hybrid RAG Q&A
        seen_qids: set[str] = set()
        if norm:
            for qa in self.qa_list:
                if qa.get("is_trap") or qa.get("category") == "cau_bay":
                    continue
                exact_kws = [
                    normalize_text(k)
                    for k in str(qa.get("exact_keywords") or "").split("|")
                    if normalize_text(k)
                ]
                if any(kw and kw in norm for kw in exact_kws):
                    qid = str(qa.get("id") or "")
                    if qid not in seen_qids:
                        seen_qids.add(qid)
                        parts.append(str(qa.get("answer") or "").strip())
                        sources.append(f"qa_exact:{qid}")
                        if len(seen_qids) >= 2:
                            break

        rag_hits = search_qa_hybrid(query, self.qa_list, db_path=self.db.db_path, top_k=3)
        for qa, _sc in rag_hits:
            if qa.get("is_trap") or qa.get("category") == "cau_bay":
                continue
            qid = str(qa.get("id") or "")
            if qid not in seen_qids:
                seen_qids.add(qid)
                ans = str(qa.get("answer") or "").strip()
                if ans:
                    parts.append(ans)
                    sources.append(f"qa_rag:{qid}")

        # Khử trùng lặp nội dung
        dedup_parts: list[str] = []
        seen_norm: set[str] = set()
        for p in parts:
            cleaned = _sanitize_copy(p.strip())
            nk = normalize_text(cleaned)[:120]
            if cleaned and nk not in seen_norm:
                seen_norm.add(nk)
                dedup_parts.append(cleaned)

        if not dedup_parts:
            return {
                "ok": True,
                "found": False,
                "facts": "",
                "sources": [],
                "message": "Không có thông tin chính thức khớp với câu hỏi này trong tài liệu công ty.",
            }

        facts_text = "\n".join(dedup_parts[:3])
        self.verified_facts.append(facts_text)
        self.fallback_render = facts_text
        return {"ok": True, "found": True, "facts": facts_text, "sources": sources[:4]}

    def _tool_prepare_order_summary(self, args: dict[str, Any]) -> dict[str, Any]:
        self.last_intent = "order_flow"
        order_state = self.session.setdefault("order_state", {})
        draft: dict[str, Any] = dict(order_state.get("draft_order") or {})
        invalid_fields: list[str] = []

        # 1. Cập nhật sản phẩm
        if "items" in args and args.get("items") is not None:
            parsed_items, errs = self._parse_item_list(args.get("items"))
            if errs:
                invalid_fields.extend(errs)
            elif parsed_items:
                draft["items"] = [{"sku": it["product"]["sku"], "qty": it["qty"]} for it in parsed_items]
        elif not draft.get("items") and order_state.get("draft_cart"):
            draft["items"] = list(order_state["draft_cart"])

        # 2. Cập nhật tên người nhận
        if args.get("customer_name") is not None:
            cname = str(args.get("customer_name") or "").strip()
            if len(cname) >= 2:
                draft["customer_name"] = cname
            elif cname:
                invalid_fields.append("Tên người nhận quá ngắn.")

        # 3. Cập nhật SĐT
        if args.get("phone") is not None:
            raw_phone = str(args.get("phone") or "").strip()
            if raw_phone:
                ok_phone, cleaned_phone = validate_vn_phone(raw_phone)
                if ok_phone:
                    draft["phone"] = cleaned_phone
                else:
                    draft.pop("phone", None)
                    invalid_fields.append(f"Số điện thoại '{raw_phone}' chưa đúng 10 số di động Việt Nam.")
        elif not draft.get("phone") and self.known_customer_phone:
            ok_p, cleaned_p = validate_vn_phone(self.known_customer_phone)
            if ok_p:
                draft["phone"] = cleaned_p

        # 4. Cập nhật địa chỉ
        if args.get("address") is not None:
            raw_addr = str(args.get("address") or "").strip()
            if raw_addr:
                if _is_question_like_address(raw_addr):
                    draft.pop("address", None)
                    invalid_fields.append("Địa chỉ giao hàng chưa rõ ràng (cần số nhà/đường, phường/xã, quận/huyện, tỉnh/TP).")
                else:
                    draft["address"] = raw_addr

        # Kiểm tra đủ 4 trường bắt buộc
        missing: list[str] = []
        valid_cart_items: list[dict[str, Any]] = []
        if draft.get("items"):
            valid_cart_items, item_errs = self._parse_item_list(draft["items"])
            if item_errs or not valid_cart_items:
                missing.append("items")
                invalid_fields.extend(item_errs)
        else:
            missing.append("items")

        if not draft.get("customer_name"):
            missing.append("customer_name")
        if not draft.get("phone"):
            missing.append("phone")
        if not draft.get("address"):
            missing.append("address")

        if missing or invalid_fields:
            draft["awaiting_confirmation"] = False
            draft.pop("summary_turn_id", None)
            order_state["draft_order"] = draft
            return {
                "ok": True,
                "status": "incomplete",
                "missing_fields": missing,
                "invalid_fields": invalid_fields,
                "draft": {
                    "items": draft.get("items") or [],
                    "customer_name": draft.get("customer_name") or "",
                    "phone": draft.get("phone") or "",
                    "address": draft.get("address") or "",
                },
            }

        calc = calculate_cart(valid_cart_items, promotions=self.promotions)
        total_price = int(calc["subtotal"])
        product_lines: list[str] = []
        for it in calc["lines"]:
            unit = it.get("unit_label") or infer_product_unit(it["name"])
            line = f"- {it['qty']} {unit} {_sanitize_copy(it['name'])}: {format_vnd(it['line_total'])}"
            promo_gift = str(it.get("promo_gift") or "").strip()
            if promo_gift:
                line += f"\n  + Ưu đãi: {promo_gift}"
            product_lines.append(line)

        summary_text = (
            "Dạ em gửi lại thông tin đơn hàng để anh/chị kiểm tra trước khi chốt:\n\n"
            "Thông tin nhận hàng:\n"
            f"- Người nhận: {draft['customer_name']}\n"
            f"- SĐT: {draft['phone']}\n"
            f"- Địa chỉ: {draft['address']}\n\n"
            "Sản phẩm đặt mua:\n"
            + "\n".join(product_lines)
            + f"\n- Tổng tiền hàng: {format_vnd(total_price)} (chưa gồm phí ship)\n\n"
            "Anh/chị kiểm tra lại giúp em rồi nhắn Xác nhận để em lên đơn ngay nhé!"
        )

        draft["total_price"] = total_price
        draft["summary_text"] = summary_text
        draft["awaiting_confirmation"] = True
        draft["summary_turn_id"] = self.turn_id
        order_state["draft_order"] = draft
        order_state["draft_cart"] = list(draft["items"])
        self.verified_facts.append(summary_text)
        self.fallback_render = summary_text

        return {
            "ok": True,
            "status": "ready_for_confirmation",
            "total_price": total_price,
            "total_display": format_vnd(total_price),
            "summary_text": summary_text,
            "instruction": "Hãy gửi bảng tóm tắt này cho khách kiểm tra và mời khách xác nhận. KHÔNG gọi confirm_order trong lượt này.",
        }

    def _tool_confirm_order(self, _args: dict[str, Any]) -> dict[str, Any]:
        self.last_intent = "order_flow"
        order_state = self.session.setdefault("order_state", {})
        draft = order_state.get("draft_order")
        if not isinstance(draft, dict) or not draft.get("awaiting_confirmation"):
            return {
                "ok": False,
                "error": "MUST_PRESENT_SUMMARY_FIRST",
                "message": "Chưa có bảng tóm tắt đơn hợp lệ. Hãy gọi prepare_order_summary và gửi khách xác nhận trước.",
            }
        # Chốt chặn cứng chống đơn ảo trong cùng 1 lượt tool-loop
        summary_turn = int(draft.get("summary_turn_id") or 0)
        if summary_turn >= self.turn_id:
            return {
                "ok": False,
                "error": "MUST_PRESENT_SUMMARY_FIRST",
                "message": "Không được gọi confirm_order trong cùng lượt với prepare_order_summary. Hãy gửi bảng tóm tắt để khách xác nhận ở lượt tiếp theo.",
            }

        valid_cart_items, errs = self._parse_item_list(draft.get("items"))
        ok_phone, cleaned_phone = validate_vn_phone(str(draft.get("phone") or ""))
        cname = str(draft.get("customer_name") or "").strip()
        addr = str(draft.get("address") or "").strip()
        if errs or not valid_cart_items or not ok_phone or len(cname) < 2 or _is_question_like_address(addr):
            draft["awaiting_confirmation"] = False
            return {
                "ok": False,
                "error": "INVALID_DRAFT_ORDER",
                "message": "Thông tin đơn nháp chưa hợp lệ, vui lòng kiểm tra lại với prepare_order_summary.",
            }

        calc = calculate_cart(valid_cart_items, promotions=self.promotions)
        total_price = int(calc["subtotal"])
        calc_items = calc["lines"]
        if len(calc_items) == 1:
            one = calc_items[0]
            order_payload = {
                "user_id": self.user_id,
                "customer_name": cname,
                "phone": cleaned_phone,
                "address": addr,
                "product_sku": one["sku"],
                "product_name": one["name"],
                "quantity": int(one["qty"]),
                "unit_price": int(one["unit_price"]),
                "total_price": total_price,
                "status": "Mới",
            }
        else:
            sku_joined = ", ".join(f"{it['sku']}x{it['qty']}" for it in calc_items)
            name_joined = " + ".join(f"{it['qty']} {it['name']}" for it in calc_items)
            total_qty = sum(int(it["qty"]) for it in calc_items)
            order_payload = {
                "user_id": self.user_id,
                "customer_name": cname,
                "phone": cleaned_phone,
                "address": addr,
                "product_sku": sku_joined,
                "product_name": name_joined,
                "quantity": total_qty,
                "unit_price": total_price // max(total_qty, 1),
                "total_price": total_price,
                "status": "Mới",
            }

        if self.dry_run:
            saved = {"id": 0, "sheet_synced": 0, **order_payload}
        else:
            saved = self.db.create_order(order_payload)

        self.order_saved = saved
        order_state.pop("draft_order", None)
        order_state.pop("draft_cart", None)
        order_state["active"] = False

        brand = str(self.identity.get("brand_name") or "DT Food — DT Group").strip()
        confirm_msg = (
            f"Dạ em đã tiếp nhận đơn hàng #{saved['id']} thành công "
            f"(tổng tiền hàng {format_vnd(total_price)}, chưa gồm phí ship).\n"
            f"Nhân viên {brand} sẽ sớm liên hệ số {cleaned_phone} để xác nhận giao hàng cho anh/chị ạ!"
        )
        self.verified_facts.append(confirm_msg)
        self.fallback_render = confirm_msg
        return {
            "ok": True,
            "order_id": saved["id"],
            "total_price": total_price,
            "total_display": format_vnd(total_price),
            "phone": cleaned_phone,
            "message": confirm_msg,
        }

    def _tool_cancel_order(self, _args: dict[str, Any]) -> dict[str, Any]:
        self.last_intent = "order_flow"
        order_state = self.session.setdefault("order_state", {})
        order_state.pop("draft_order", None)
        order_state.pop("draft_cart", None)
        order_state["active"] = False
        msg = "Dạ em đã hủy đơn nháp rồi ạ. Khi nào anh/chị cần tư vấn hoặc đặt mẫu khác cứ nhắn em nhé!"
        self.fallback_render = msg
        return {"ok": True, "message": msg}

    def _tool_escalate_to_human(self, args: dict[str, Any]) -> dict[str, Any]:
        self.last_intent = "handoff"
        reason = str(args.get("reason") or "Khách cần nhân viên hỗ trợ trực tiếp").strip()[:240]
        raw_phone = str(args.get("customer_phone") or "").strip()
        ok_p, cleaned_p = validate_vn_phone(raw_phone) if raw_phone else (False, "")
        if not ok_p and self.known_customer_phone:
            ok_p, cleaned_p = validate_vn_phone(self.known_customer_phone)
        phone_val = cleaned_p if ok_p else ""

        hotline = str(self.identity.get("hotline") or self.company_profile.get("hotline") or "").strip()
        email = str(self.identity.get("email") or self.company_profile.get("email") or "").strip()
        brand = str(self.identity.get("brand_name") or "DT Food — DT Group").strip()

        order_state = self.session.setdefault("order_state", {})
        last_ht = int(order_state.get("last_handoff_turn_id") or 0)
        reused = False
        if last_ht > 0 and (self.turn_id - last_ht) <= 2:
            reused = True
            if phone_val and not self.dry_run:
                self.db.update_latest_support_ticket_phone(self.user_id, phone_val)
        else:
            ticket_payload = {
                "user_id": self.user_id,
                "reason": reason,
                "original_message": self.raw_user_message or reason,
                "phone": phone_val,
                "status": "Chờ xử lý",
            }
            if not self.dry_run:
                self.support_saved = self.db.create_support_ticket(ticket_payload)
            order_state["last_handoff_turn_id"] = self.turn_id

        contact_bits: list[str] = []
        if hotline:
            contact_bits.append(f"Hotline {hotline}")
        if email:
            contact_bits.append(f"email {email}")
        contact_str = " hoặc ".join(contact_bits) or "bộ phận CSKH"
        msg = (
            f"Dạ em đã chuyển yêu cầu này cho nhân viên hỗ trợ {brand} rồi ạ. "
            f"Anh/chị có thể để lại SĐT hoặc liên hệ {contact_str} để nhân viên hỗ trợ nhanh nhất nhé!"
        )
        self.verified_facts.append(msg)
        self.fallback_render = msg
        return {
            "ok": True,
            "reused_ticket": reused,
            "hotline": hotline,
            "email": email,
            "phone_recorded": phone_val,
            "message": msg,
        }
