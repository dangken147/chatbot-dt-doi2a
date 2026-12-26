"""Tests for Task 2: 6 deterministic commerce tools and hard 2-step order confirmation guard."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from app.agent_tools import AGENT_TOOL_SCHEMAS, AgentToolExecutor
from app.database import Database


def _sample_products() -> list[dict[str, Any]]:
    return [
        {
            "sku": "KN-YDP70",
            "name": "KhaNest - Yến chưng đường phèn 70ml",
            "brand": "KhaNest",
            "category": "Yến hũ lẻ 70ml",
            "retail_price": 41000,
            "target_users": ["gia đình", "người lớn"],
            "synonyms": ["yến đường phèn", "yến hũ lẻ"],
            "notes": "Hũ yến chưng sẵn vị thanh ngọt nhẹ",
            "sales_channel": "online",
        },
        {
            "sku": "KN-YKT70",
            "name": "Khanest - Yến chưng dành cho trẻ em Taurine + Lysine",
            "brand": "KhaNest",
            "category": "Yến hũ lẻ 70ml",
            "retail_price": 42000,
            "target_users": ["trẻ em"],
            "synonyms": ["yến trẻ em", "yến cho bé"],
            "notes": "Bổ sung Taurine và Lysine phù hợp cho bé từ 1 tuổi",
            "sales_channel": "online",
        },
        {
            "sku": "DT-YK70",
            "name": "DTNest - Yến chưng dành cho trẻ em 70ml",
            "brand": "DTNest",
            "category": "Yến hũ lẻ 70ml",
            "retail_price": 51000,
            "target_users": ["trẻ em"],
            "synonyms": ["yến trẻ em dtnest"],
            "notes": "Yến chưng sẵn nhẹ nhàng cho bé",
            "sales_channel": "online",
        },
        {
            "sku": "DT-YK70HQ",
            "name": "DTNest - Hộp quà yến chưng cho trẻ em (6 hũ)",
            "brand": "DTNest",
            "category": "Hộp quà yến 6 hũ",
            "retail_price": 0,
            "target_users": ["trẻ em", "quà tặng"],
            "synonyms": ["hộp quà yến trẻ em"],
            "notes": "Hộp quà biếu sang trọng",
            "sales_channel": "online",
        },
        {
            "sku": "DT-YKD70",
            "name": "DTNest - Yến chưng không đường 70ml",
            "brand": "DTNest",
            "category": "Yến hũ lẻ 70ml",
            "retail_price": 50000,
            "target_users": ["người lớn tuổi", "người ăn kiêng"],
            "synonyms": ["yến không đường", "yến cho người già"],
            "notes": "Không đường tinh luyện, nhẹ nhàng cho người lớn tuổi",
            "sales_channel": "online",
        },
        {
            "sku": "BJVD",
            "name": "Baby Joy - Nước trái cây yến sào rong nho (vị dâu)",
            "brand": "Baby Joy",
            "category": "Nước trái cây yến sào rong nho",
            "retail_price": 330000,
            "target_users": ["trẻ em"],
            "synonyms": ["baby joy dâu", "nước trái cây yến"],
            "notes": "Hương dâu dễ uống, mát dịu",
            "sales_channel": "online",
        },
    ]


def _sample_promotions() -> dict[str, Any]:
    return {
        "sku_promos": [
            {
                "enabled": True,
                "name": "Yến hũ lẻ 70ml: Mua 7 tặng 1",
                "skus": ["KN-YDP70", "KN-YKT70", "DT-YK70", "DT-YKD70"],
                "buy_qty": 7,
                "free_qty": 1,
                "gift_type": "same_sku",
                "gift_unit": "hũ cùng loại",
            },
            {
                "enabled": True,
                "name": "Baby Joy: Mua 1 hộp tặng 2 gói",
                "skus": ["BJVD"],
                "buy_qty": 1,
                "free_qty": 2,
                "gift_type": "bonus_item",
                "gift_unit": "gói cùng loại",
            },
        ],
        "shipping_policy": {
            "enabled": True,
            "note": "Phí ship tính theo khu vực và đơn vị vận chuyển, nhân viên báo rõ khi gọi xác nhận đơn.",
        },
    }


def _sample_identity() -> dict[str, Any]:
    return {
        "brand_name": "DT Food — DT Group",
        "hotline": "0833 83 11 83",
        "email": "info@dtvietnam.com",
    }


def _sample_profile() -> dict[str, Any]:
    return {
        "company_name": "DT Group — DT Food",
        "hotline": "0833 83 11 83",
        "email": "info@dtvietnam.com",
        "headquarters": "Khu công nghiệp Đắc Lộc, Vĩnh Phương, Nha Trang, Khánh Hòa",
        "branches": "Hiện công ty có trụ sở nhà máy tại Nha Trang và kênh phân phối đại lý toàn quốc.",
    }


def _sample_policies() -> dict[str, Any]:
    return {
        "policies": {
            "thanh_toan": {
                "enabled": True,
                "title": "Thanh toán",
                "content": "Hỗ trợ thanh toán COD khi nhận hàng, chuyển khoản ngân hàng (có mã QR) và ví điện tử.",
            },
            "giao_hang": {
                "enabled": True,
                "title": "Giao hàng",
                "content": "Giao hàng toàn quốc 2-4 ngày, nội thành Nha Trang giao nhanh trong ngày.",
            },
        }
    }


def _sample_qa() -> list[dict[str, Any]]:
    return [
        {
            "id": "QA01",
            "category": "cach_dung_bao_quan",
            "question": "Yến chưng bảo quản thế nào và hạn sử dụng bao lâu?",
            "answer": "Yến chưng để nơi khô ráo thoáng mát, ngon hơn khi uống lạnh, hạn sử dụng 24 tháng từ ngày sản xuất.",
            "exact_keywords": "bao quan yen|han su dung yen",
            "expanded_keywords": "de tu lanh|uong lanh",
            "related_tags": "bao_quan|hsd",
            "is_trap": 0,
        }
    ]


def _make_executor(
    tmp_path: Path,
    *,
    db: Database | None = None,
    session: dict[str, Any] | None = None,
    turn_id: int = 1,
    dry_run: bool = False,
) -> tuple[Database, dict[str, Any], AgentToolExecutor]:
    if db is None:
        db = Database(tmp_path / "tools_test.db")
        db.upsert_products(_sample_products())
        for q in _sample_qa():
            db.upsert_qa(q)
    if session is None:
        session = db.get_session("u_test")
    ex = AgentToolExecutor(
        db=db,
        user_id="u_test",
        channel="messenger",
        session=session,
        turn_id=turn_id,
        identity=_sample_identity(),
        company_profile=_sample_profile(),
        promotions=_sample_promotions(),
        policies_cfg=_sample_policies(),
        products=db.get_all_products(),
        qa_list=db.get_all_qa(),
        known_customer_phone="",
        dry_run=dry_run,
    )
    return db, session, ex


def test_tool_schemas_define_all_seven_functions() -> None:
    names = {t["function"]["name"] for t in AGENT_TOOL_SCHEMAS}
    assert names == {
        "search_products",
        "get_product_images",
        "quote_cart",
        "lookup_knowledge",
        "prepare_order_summary",
        "confirm_order",
        "cancel_order",
        "escalate_to_human",
    }


def test_search_products_filters_by_audience_budget_and_excludes_last(tmp_path: Path) -> None:
    _db, session, ex = _make_executor(tmp_path)
    res = ex.execute("search_products", {"audience": "trẻ em", "max_price": 100000})
    assert res["ok"] is True
    skus = [p["sku"] for p in res["products"]]
    assert "KN-YKT70" in skus
    assert "DT-YK70" in skus
    assert "BJVD" not in skus  # 330k > 100k
    assert "DT-YKD70" not in skus  # elderly, not kids
    assert session["last_products"] == skus
    assert "quy cách" not in str(res).lower()

    res2 = ex.execute("search_products", {"audience": "trẻ em", "exclude_skus": ["KN-YKT70", "DT-YK70"]})
    skus2 = [p["sku"] for p in res2["products"]]
    assert "KN-YKT70" not in skus2
    assert "BJVD" in skus2


def test_search_products_marks_zero_price_sku_contact_for_price(tmp_path: Path) -> None:
    _db, _session, ex = _make_executor(tmp_path)
    res = ex.execute("search_products", {"query": "hộp quà yến chưng cho trẻ em"})
    zero_hits = [p for p in res["products"] if p["sku"] == "DT-YK70HQ"]
    assert len(zero_hits) == 1
    assert zero_hits[0]["orderable"] is False
    assert "liên hệ" in zero_hits[0]["price_display"].lower()
    assert "0đ" not in zero_hits[0]["price_display"]


def test_quote_cart_coerces_string_qty_and_rejects_invalid_sku(tmp_path: Path) -> None:
    _db, session, ex = _make_executor(tmp_path)
    res = ex.execute("quote_cart", {"items": [{"sku": "KN-YDP70", "qty": "7"}]})
    assert res["ok"] is True
    assert res["total_price"] == 287000
    assert any("tặng 1" in g.lower() for g in res["gifts"])
    assert session["order_state"]["draft_cart"] == [{"sku": "KN-YDP70", "qty": 7}]
    assert any("287.000đ" in f for f in ex.verified_facts)

    bad = ex.execute("quote_cart", {"items": [{"sku": "NO-SUCH-SKU", "qty": 1}]})
    assert bad["ok"] is False

    bad_qty = ex.execute("quote_cart", {"items": [{"sku": "KN-YDP70", "qty": 0}]})
    assert bad_qty["ok"] is False


def test_lookup_knowledge_combines_qa_rag_profile_policies_and_shipping(tmp_path: Path) -> None:
    _db, _session, ex = _make_executor(tmp_path)

    qr = ex.execute("lookup_knowledge", {"query": "bên mình có thanh toán mã QR không"})
    assert qr["found"] is True
    assert "qr" in qr["facts"].lower()

    ship = ex.execute("lookup_knowledge", {"query": "phí ship tính sao", "topic": "shipping"})
    assert ship["found"] is True
    assert "ship" in ship["facts"].lower()

    qa = ex.execute("lookup_knowledge", {"query": "yến chưng bảo quản thế nào hạn sử dụng bao lâu"})
    assert qa["found"] is True
    assert "24 tháng" in qa["facts"]

    miss = ex.execute("lookup_knowledge", {"query": "lịch thi đấu bóng đá world cup tối nay"})
    assert miss["found"] is False


def test_prepare_order_summary_validates_phone_and_sets_awaiting_confirmation(tmp_path: Path) -> None:
    db, session, ex = _make_executor(tmp_path, turn_id=1)

    bad_phone = ex.execute(
        "prepare_order_summary",
        {
            "items": [{"sku": "KN-YKT70", "qty": 2}],
            "customer_name": "Anh Nam",
            "phone": "0123",
            "address": "12 Trần Phú, Nha Trang",
        },
    )
    assert bad_phone["status"] == "incomplete"
    assert "phone" in bad_phone["missing_fields"]
    assert db.list_orders() == []

    bad_addr = ex.execute(
        "prepare_order_summary",
        {
            "phone": "0901234567",
            "address": "ship bao nhiêu tiền em?",
        },
    )
    assert bad_addr["status"] == "incomplete"
    assert "address" in bad_addr["missing_fields"]

    ready = ex.execute(
        "prepare_order_summary",
        {"address": "12 Trần Phú, Nha Trang, Khánh Hòa"},
    )
    assert ready["status"] == "ready_for_confirmation"
    assert ready["total_price"] == 84000
    assert session["order_state"]["draft_order"]["awaiting_confirmation"] is True
    assert session["order_state"]["draft_order"]["summary_turn_id"] == 1
    assert db.list_orders() == []  # NEVER persists before confirm_order


def test_confirm_order_rejected_in_same_turn_as_prepare(tmp_path: Path) -> None:
    db, session, ex = _make_executor(tmp_path, turn_id=1)
    ready = ex.execute(
        "prepare_order_summary",
        {
            "items": [{"sku": "BJVD", "qty": 1}],
            "customer_name": "Chị Lan",
            "phone": "0905123456",
            "address": "45 Lê Thánh Tôn, Nha Trang",
        },
    )
    assert ready["status"] == "ready_for_confirmation"

    same_turn = ex.execute("confirm_order", {})
    assert same_turn["ok"] is False
    assert same_turn["error"] == "MUST_PRESENT_SUMMARY_FIRST"
    assert db.list_orders() == []


def test_confirm_order_succeeds_on_next_turn_and_clears_draft(tmp_path: Path) -> None:
    db, session, ex1 = _make_executor(tmp_path, turn_id=1)
    ready = ex1.execute(
        "prepare_order_summary",
        {
            "items": [{"sku": "BJVD", "qty": 1}, {"sku": "KN-YKT70", "qty": 2}],
            "customer_name": "Chị Lan",
            "phone": "0905123456",
            "address": "45 Lê Thánh Tôn, Nha Trang",
        },
    )
    assert ready["status"] == "ready_for_confirmation"
    assert ready["total_price"] == 414000

    _db2, _s2, ex2 = _make_executor(tmp_path, db=db, session=session, turn_id=2)
    confirmed = ex2.execute("confirm_order", {})
    assert confirmed["ok"] is True
    assert ex2.order_saved is not None
    assert ex2.order_saved["total_price"] == 414000
    orders = db.list_orders()
    assert len(orders) == 1
    assert orders[0]["phone"] == "0905123456"
    assert "draft_order" not in session["order_state"]
    assert "draft_cart" not in session["order_state"]


def test_cancel_order_clears_draft_and_escalate_dedups_ticket(tmp_path: Path) -> None:
    db, session, ex1 = _make_executor(tmp_path, turn_id=1)
    ex1.execute("quote_cart", {"items": [{"sku": "KN-YDP70", "qty": 2}]})
    cancelled = ex1.execute("cancel_order", {})
    assert cancelled["ok"] is True
    assert "draft_cart" not in session["order_state"]
    assert "draft_order" not in session["order_state"]

    esc1 = ex1.execute("escalate_to_human", {"reason": "Khách hỏi gặp nhân viên"})
    assert esc1["ok"] is True
    assert "0833 83 11 83" in esc1["hotline"]
    assert len(db.list_support_tickets()) == 1

    # Next turn consecutive escalate updates phone instead of creating duplicate ticket & exposes support_saved
    _db2, _s2, ex2 = _make_executor(tmp_path, db=db, session=session, turn_id=2)
    esc2 = ex2.execute("escalate_to_human", {"reason": "Khách để lại SĐT", "customer_phone": "0909888777"})
    assert esc2["ok"] is True
    assert ex2.support_saved is not None
    assert ex2.support_saved["phone"] == "0909888777"
    tickets = db.list_support_tickets()
    assert len(tickets) == 1
    assert tickets[0]["phone"] == "0909888777"


def test_placeholder_name_address_offline_sku_and_nonfinite_qty_rejected(tmp_path: Path) -> None:
    db, session, ex = _make_executor(tmp_path, turn_id=1)
    db.upsert_product(
        {
            "sku": "OFF-100",
            "name": "Hộp Quà Offline",
            "retail_price": 250000,
            "sales_channel": "offline_only",
        }
    )
    _db, _s, ex_off = _make_executor(tmp_path, db=db, session=session, turn_id=1)
    assert ex_off.execute("quote_cart", {"items": [{"sku": "OFF-100", "qty": 1}]})["ok"] is False
    assert ex_off.execute("quote_cart", {"items": [{"sku": "KN-YDP70", "qty": float("inf")}]})["ok"] is False

    bad_ph = ex_off.execute(
        "prepare_order_summary",
        {
            "items": [{"sku": "KN-YDP70", "qty": 1}],
            "customer_name": "chưa có",
            "phone": "0901234567",
            "address": "chưa cung cấp",
        },
    )
    assert bad_ph["status"] == "incomplete"
    assert "customer_name" in bad_ph["missing_fields"]
    assert "address" in bad_ph["missing_fields"]
    assert session["order_state"]["active"] is True
    assert session["order_state"]["step"] == "đang điền"
