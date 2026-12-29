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
