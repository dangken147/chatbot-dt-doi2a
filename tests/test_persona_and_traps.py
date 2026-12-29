"""TDD tests for Multi-Persona routing, anti-AI-slop brevity rules, buy_url grounding, and Anh Nhật's 3 demo traps."""

from __future__ import annotations

from typing import Any

from app.agent_core import (
    _build_dynamic_state_prompt,
    _build_static_system_prompt,
    _infer_customer_persona,
)
from tests.test_agent_tools import _sample_identity, _sample_products, _sample_promotions


def _sample_products_map() -> dict[str, dict[str, Any]]:
    extra = [
        {
            "sku": "TTRN",
            "name": "Thạch thanh rong nho 3 vị (15 cây/Hộp)",
            "brand": "Okinawa",
            "category": "Thạch rong nho",
            "retail_price": 77000,
            "target_users": ["gia đình"],
            "buy_url": "https://sieuthidt.com",
            "sales_channel": "online",
        },
        {
            "sku": "KN-YDP70HQ",
            "name": "KhaNest - Hộp quà yến chưng đường phèn (6 hũ)",
            "brand": "KhaNest",
            "category": "Yến sào",
            "retail_price": 264000,
            "target_users": ["quà tặng", "gia đình"],
            "buy_url": "https://sieuthidt.com",
            "sales_channel": "online",
        },
    ]
    out: dict[str, dict[str, Any]] = {}
    for p in _sample_products() + extra:
        cp = dict(p)
        cp.setdefault("buy_url", "https://sieuthidt.com")
        out[str(cp["sku"]).upper()] = cp
    return out


def test_infer_customer_persona_routes_four_segments_and_priority():
    pmap = _sample_products_map()

    # 1. Elder via pronoun or message/audience
    k_elder, rule_elder = _infer_customer_persona(
        {"compact_state": {"customer_pronoun": "cô"}}, pmap, "cho cô hỏi yến không đường"
    )
    assert k_elder == "elder"
    assert "lễ phép" in rule_elder.lower() or "dễ đọc" in rule_elder.lower()

    # 2. Priority: elder beats gift_buyer & casual_snack when overlapping ("hộp quà biếu ông bà")
    k_prio, _ = _infer_customer_persona(
        {"compact_state": {"audience": "quà tặng"}}, pmap, "mua hộp quà biếu ông bà lớn tuổi"
    )
    assert k_prio == "elder"

    # 3. Gift buyer via message or HQ SKU in last_products
    k_gift, rule_gift = _infer_customer_persona(
        {"compact_state": {}, "last_products": ["KN-YDP70HQ"]}, pmap, "tư vấn hộp quà biếu sếp dịp Tết"
    )
    assert k_gift == "gift_buyer"
    assert "quà" in rule_gift.lower()

    # 4. Parent buying for kids via audience or child SKU in last_products
    k_parent, rule_parent = _infer_customer_persona(
        {"compact_state": {"audience": "trẻ em"}, "last_products": ["KN-YKT70"]}, pmap, "mẫu nào tốt cho bé 5 tuổi"
    )
    assert k_parent == "parent_kids"
    assert "nhanh gọn" in rule_parent.lower() or "bé" in rule_parent.lower()

    # 5. Casual snack via snack product/query
    k_snack, rule_snack = _infer_customer_persona(
        {"compact_state": {}, "last_products": ["TTRN"]}, pmap, "cho anh xem thạch rong nho ăn vặt"
    )
    assert k_snack == "casual_snack"
    assert "gần gũi" in rule_snack.lower() or "vui vẻ" in rule_snack.lower()


def test_dynamic_prompt_injects_persona_while_static_prompt_stays_cache_invariant():
    prods = list(_sample_products_map().values())
    identity = _sample_identity()

    static_a = _build_static_system_prompt(identity, prods)
    static_b = _build_static_system_prompt(identity, prods)
    assert static_a == static_b  # Cache invariance
    assert "2–4 câu" in static_a or "2-4 câu" in static_a
    assert "Cảm ơn anh/chị đã quan tâm" in static_a or "mở đầu sáo rỗng" in static_a
    assert "buy_url" in static_a

    pmap = _sample_products_map()
    dyn_elder = _build_dynamic_state_prompt(
        {"compact_state": {"customer_pronoun": "cô", "customer_region": "bac"}},
        pmap,
        "",
        promotions=_sample_promotions(),
        raw_user_message="cho cô hỏi yến không đường",
    )
    dyn_snack = _build_dynamic_state_prompt(
        {"compact_state": {"customer_pronoun": "anh", "customer_region": "nam"}, "last_products": ["TTRN"]},
        pmap,
        "",
        promotions=_sample_promotions(),
        raw_user_message="thạch ăn vặt có vị gì ngon em",
    )
    assert "Sắc thái tư vấn" in dyn_elder
    assert "Sắc thái tư vấn" in dyn_snack
    assert dyn_elder != dyn_snack


def test_search_products_and_quote_cart_expose_buy_url_without_browse_spam(tmp_path):
    from app.agent_tools import AgentToolExecutor
    from app.database import Database
    from tests.test_agent_tools import _sample_policies, _sample_profile, _sample_qa

    db = Database(db_path=tmp_path / "buy_url.db")
    prods = list(_sample_products_map().values())

    # 1. Browse list (>=2 items) must NOT spam buy_url into fallback_render
    ex_browse = AgentToolExecutor(
        db=db,
        user_id="u_url",
        channel="web",
        session={},
        turn_id=1,
        identity=_sample_identity(),
        company_profile=_sample_profile(),
        promotions=_sample_promotions(),
        policies_cfg=_sample_policies(),
        products=prods,
        qa_list=_sample_qa(),
        raw_user_message="cho anh vài sản phẩm nổi bật",
        dry_run=True,
    )
    res_browse = ex_browse.execute("search_products", {"query": "", "limit": 3})
    assert res_browse["count"] >= 2
    assert "https://sieuthidt.com" not in ex_browse.fallback_render

    # 2. Single-item detail or explicit link request MUST expose buy_url in item & verified_facts
    ex_single = AgentToolExecutor(
        db=db,
        user_id="u_url",
        channel="web",
        session={},
        turn_id=2,
        identity=_sample_identity(),
        company_profile=_sample_profile(),
        promotions=_sample_promotions(),
        policies_cfg=_sample_policies(),
        products=prods,
        qa_list=_sample_qa(),
        raw_user_message="gửi link mua KN-YDP70 cho anh",
        dry_run=True,
    )
    res_single = ex_single.execute("search_products", {"query": "KN-YDP70"})
    assert res_single["count"] >= 1
    assert res_single["products"][0]["sku"] == "KN-YDP70"
    assert res_single["products"][0].get("buy_url") == "https://sieuthidt.com"
    assert any("https://sieuthidt.com" in f for f in ex_single.verified_facts)

    # 3. quote_cart MUST expose buy_url on items and in verified_facts
    res_quote = ex_single.execute("quote_cart", {"items": [{"sku": "KN-YDP70", "qty": 2}]})
    assert res_quote["ok"] is True
    assert res_quote["items"][0].get("buy_url") == "https://sieuthidt.com"
    assert any("https://sieuthidt.com" in f for f in ex_single.verified_facts)


def test_verify_agent_reply_allows_grounded_buy_url_and_blocks_fabricated_url():
    from app.llm_client import verify_agent_reply

    facts = "1. KhaNest - Yến chưng đường phèn 70ml: 41.000đ\nLink mua hàng: https://sieuthidt.com"
    ok_real, reason_real = verify_agent_reply(
        "Dạ giá 41.000đ/hũ, anh đặt trực tiếp tại https://sieuthidt.com nhé!",
        facts,
    )
    assert ok_real is True and reason_real == "ok"

    # Trailing punctuation after URL must not cause false positive
    ok_punct, _ = verify_agent_reply(
        "Dạ giá 41.000đ/hũ (https://sieuthidt.com).",
        facts,
    )
    assert ok_punct is True

    # Fabricated external store URL must be rejected
    ok_fake, reason_fake = verify_agent_reply(
        "Dạ anh mua ở https://shopee.vn/yen-sao-gia-re chỉ 41.000đ nhé!",
        facts,
    )
    assert ok_fake is False
    assert reason_fake.startswith("unverified_url:")

