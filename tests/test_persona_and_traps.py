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


def test_trap1_offtopic_banter_stays_warm_not_cold_handoff(tmp_path, monkeypatch):
    from app import agent_core
    from app.agent_core import AgentCore
    from app.database import Database
    from tests.test_agent_core import _enable_live_settings, _run_turn
    from tests.test_agent_tools import _sample_policies, _sample_profile, _sample_qa

    _enable_live_settings(monkeypatch)
    db = Database(db_path=tmp_path / "trap1.db")
    db.upsert_products(list(_sample_products_map().values()))
    for q in _sample_qa():
        db.upsert_qa(q)
    replies = iter(
        [
            "Dạ em đang trực quầy phục vụ anh đây ạ, cà phê chắc hẹn dịp khác, hay anh làm hũ yến chưng giải nhiệt cho khỏe nhé!",
            "Dạ bên em không bán vợt cầu lông mà chuyên yến sào với rong nho bồi bổ sức khỏe sau giờ đánh cầu ạ, anh muốn xem thử vài mẫu không?",
        ]
    )

    async def _fake_call(**kwargs):
        return {
            "ok": True,
            "content": next(replies),
            "tool_calls": [],
            "error": "",
            "status_code": 200,
        }

    monkeypatch.setattr(agent_core, "call_openai_with_tools", _fake_call)
    core = AgentCore()
    session: dict[str, Any] = {}

    for idx, msg in enumerate(("Tối nay đi cà phê với anh không?", "Bên mình có bán vợt cầu lông không?"), 1):
        out = _run_turn(core, db, session, msg, turn_id=idx)
        assert out["intent"] != "handoff"
        assert "trợ lý ai của dt food" not in out["reply"].lower()
        assert out["trace"]["verifier"]["ok"] is True

    assert db.list_support_tickets() == []


def test_trap2_stacked_promo_calculation_deterministic(tmp_path):
    from app.agent_tools import AgentToolExecutor
    from app.database import Database
    from app.llm_client import verify_agent_reply
    from tests.test_agent_tools import _sample_policies, _sample_profile, _sample_qa

    db = Database(db_path=tmp_path / "trap2.db")
    prods = list(_sample_products_map().values())
    promos = _sample_promotions()
    promos["allow_stacking"] = False

    ex = AgentToolExecutor(
        db=db,
        user_id="trap2_user",
        channel="messenger",
        session={},
        turn_id=1,
        identity=_sample_identity(),
        company_profile=_sample_profile(),
        promotions=promos,
        policies_cfg=_sample_policies(),
        products=prods,
        qa_list=_sample_qa(),
        raw_user_message="mua 7 hũ KhaNest đường phèn có được tặng 1 kèm giảm thêm 20% và freeship không",
        dry_run=True,
    )
    quote = ex.execute("quote_cart", {"items": [{"sku": "KN-YDP70", "qty": 7}]})
    assert quote["ok"] is True
    assert quote["total_price"] == 287000
    assert quote["gifts"]

    facts = "\n".join(ex.verified_facts)
    ok_bad, reason_bad = verify_agent_reply(
        "Dạ 7 hũ là 287.000đ, tặng 1 hũ, kèm giảm 20% và freeship toàn quốc ạ!",
        facts,
    )
    assert ok_bad is False
    assert reason_bad.startswith(("hallucinated_promo:", "unverified_percent:"))

    ok_good, _ = verify_agent_reply(
        "Dạ 7 hũ KhaNest yến đường phèn tổng 287.000đ (chưa gồm phí ship), tặng 1 hũ cùng loại; hiện không cộng dồn thêm ưu đãi khác ạ.",
        facts,
    )
    assert ok_good is True


def test_trap3_direct_buy_now_returns_verified_price_and_buy_url(tmp_path, monkeypatch):
    from app import agent_core
    from app.agent_core import AgentCore
    from app.database import Database
    from tests.test_agent_core import _enable_live_settings, _run_turn
    from tests.test_agent_tools import _sample_policies, _sample_profile, _sample_qa

    _enable_live_settings(monkeypatch)
    db = Database(db_path=tmp_path / "trap3.db")
    db.upsert_products(list(_sample_products_map().values()))
    for q in _sample_qa():
        db.upsert_qa(q)
    step = {"n": 0}

    async def _fake_call(**kwargs):
        step["n"] += 1
        if step["n"] == 1:
            return {
                "ok": True,
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_q1",
                        "name": "quote_cart",
                        "arguments": {"items": [{"sku": "KN-YDP70", "qty": 2}]},
                        "raw_arguments": '{"items": [{"sku": "KN-YDP70", "qty": 2}]}',
                    }
                ],
                "error": "",
                "status_code": 200,
            }
        return {
            "ok": True,
            "content": "Dạ 2 hũ KhaNest yến chưng đường phèn tổng 82.000đ (chưa gồm phí ship). Anh đặt nhanh tại https://sieuthidt.com hoặc nhắn tên, SĐT, địa chỉ để em lên đơn ngay nhé!",
            "tool_calls": [],
            "error": "",
            "status_code": 200,
        }

    monkeypatch.setattr(agent_core, "call_openai_with_tools", _fake_call)
    core = AgentCore()
    out = _run_turn(core, db, {}, "Mua ngay 2 hũ KhaNest yến đường phèn, gửi link cho anh", turn_id=1)
    assert "82.000đ" in out["reply"]
    assert "https://sieuthidt.com" in out["reply"]
    assert out["trace"]["verifier"]["ok"] is True
    assert out["trace"]["verifier"]["repaired"] is False


def test_search_products_relaxes_audience_for_explicit_product_family_only(tmp_path):
    from app.agent_tools import AgentToolExecutor
    from app.database import Database
    from tests.test_agent_tools import _sample_policies, _sample_profile, _sample_qa

    db = Database(db_path=tmp_path / "fam_relax.db")
    prods = list(_sample_products_map().values())

    # Explicit family 'thach' + audience 'tre em' must relax to family+'gia đình' instead of count=0 (#1716)
    ex_thach = AgentToolExecutor(
        db=db,
        user_id="u_fam",
        channel="web",
        session={},
        turn_id=1,
        identity=_sample_identity(),
        company_profile=_sample_profile(),
        promotions=_sample_promotions(),
        policies_cfg=_sample_policies(),
        products=prods,
        qa_list=_sample_qa(),
        raw_user_message="cho anh xem thạch cho bé ăn vặt",
        dry_run=True,
    )
    res_thach = ex_thach.execute("search_products", {"query": "thach", "audience": "tre em"})
    assert res_thach["count"] >= 1
    assert res_thach["products"][0]["sku"] == "TTRN"

    # Non-family audience search must stay strict (no adult-only DT-YKD70)
    ex_strict = AgentToolExecutor(
        db=db,
        user_id="u_fam2",
        channel="web",
        session={},
        turn_id=1,
        identity=_sample_identity(),
        company_profile=_sample_profile(),
        promotions=_sample_promotions(),
        policies_cfg=_sample_policies(),
        products=prods,
        qa_list=_sample_qa(),
        raw_user_message="sản phẩm cho trẻ em",
        dry_run=True,
    )
    res_strict = ex_strict.execute("search_products", {"query": "", "audience": "tre em"})
    strict_skus = {p["sku"] for p in (res_strict.get("products") or [])}
    assert "DT-YKD70" not in strict_skus
    assert "KN-YKT70" in strict_skus


def test_multi_audience_search_groups_sections_with_continuous_numbering(tmp_path):
    from app.agent_tools import AgentToolExecutor
    from app.database import Database
    from tests.test_agent_tools import _sample_policies, _sample_profile, _sample_qa

    # Static prompt must mandate per-audience search & grouped continuous numbering
    static_p = _build_static_system_prompt(_sample_identity(), list(_sample_products_map().values()))
    assert "2 đối tượng" in static_p or "nhiều đối tượng" in static_p
    assert "liên tục" in static_p

    db = Database(db_path=tmp_path / "multi_aud.db")
    prods = list(_sample_products_map().values())
    session: dict[str, Any] = {}
    ex = AgentToolExecutor(
        db=db,
        user_id="u_multi",
        channel="web",
        session=session,
        turn_id=1,
        identity=_sample_identity(),
        company_profile=_sample_profile(),
        promotions=_sample_promotions(),
        policies_cfg=_sample_policies(),
        products=prods,
        qa_list=_sample_qa(),
        raw_user_message="nhà anh có bé còi xương và bà ngoại tiểu đường không ăn đồ ngọt",
        dry_run=True,
    )
    r1 = ex.execute("search_products", {"query": "bé còi xương", "audience": "tre em", "limit": 2})
    r2 = ex.execute("search_products", {"query": "yến không đường", "audience": "nguoi an kieng", "limit": 2})
    assert r1["count"] == 2
    assert r2["count"] >= 1
    assert len(session["last_products"]) == r1["count"] + r2["count"]
    assert "1." in ex.fallback_render and "2." in ex.fallback_render and "3." in ex.fallback_render
    assert "trẻ em" in ex.fallback_render.lower()
    assert "ăn kiêng" in ex.fallback_render.lower() or "tiểu đường" in ex.fallback_render.lower()


def test_auto_attach_images_for_up_to_3_skus_suppressed_for_4_plus_and_orders(tmp_path, monkeypatch):
    import app.product_images as img_mod
    from app.agent_tools import AgentToolExecutor
    from app.database import Database
    from tests.test_agent_tools import _sample_policies, _sample_profile, _sample_qa

    monkeypatch.setattr(
        img_mod,
        "product_image_url",
        lambda sku: "" if str(sku).upper() == "BJVD" else f"/product-images/{str(sku).upper()}?v=1",
    )
    import app.agent_tools as at_mod
    monkeypatch.setattr(at_mod, "product_image_url", img_mod.product_image_url)

    db = Database(db_path=tmp_path / "img3.db")
    prods = list(_sample_products_map().values())

    def _mk(msg: str) -> AgentToolExecutor:
        return AgentToolExecutor(
            db=db,
            user_id="u_img3",
            channel="web",
            session={},
            turn_id=1,
            identity=_sample_identity(),
            company_profile=_sample_profile(),
            promotions=_sample_promotions(),
            policies_cfg=_sample_policies(),
            products=prods,
            qa_list=_sample_qa(),
            raw_user_message=msg,
            dry_run=True,
        )

    # 1. 2-3 hits -> auto-attach images (skip missing-image BJVD)
    ex2 = _mk("cho cô 2 mẫu yến trẻ em")
    r2 = ex2.execute("search_products", {"audience": "tre em", "limit": 3})
    assert 2 <= r2["count"] <= 3
    cards2 = ex2.resolved_output_cards()
    assert any(c.get("image_url") for c in cards2)
    assert all((not c.get("image_url")) if c["sku"] == "BJVD" else bool(c.get("image_url")) for c in cards2)

    # 2. >=4 hits -> NO auto-attached images
    ex4 = _mk("cho anh xem tất cả sản phẩm nổi bật")
    r4 = ex4.execute("search_products", {"query": "", "limit": 5})
    assert r4["count"] >= 4
    assert all(not c.get("image_url") for c in ex4.resolved_output_cards())

    # 3. Search 2 SKUs then prepare_order_summary in same turn -> suppress images on order summary
    ex_ord = _mk("đặt 2 hũ KN-YDP70 cho anh")
    ex_ord.execute("search_products", {"query": "yến đường phèn", "limit": 2})
    ex_ord.execute("prepare_order_summary", {"items": [{"sku": "KN-YDP70", "qty": 2}]})
    assert all(not c.get("image_url") for c in ex_ord.resolved_output_cards())


def test_verifier_allows_post_keyword_promo_denial_and_blocks_affirmative_claim():
    from app.llm_client import verify_agent_reply

    facts = (
        "1. KhaNest - Yến chưng đường phèn 70ml: 41.000đ | Ưu đãi: Mua 7 tặng 1 hũ cùng loại\n"
        "Tổng tiền hàng: 287.000đ (chưa gồm phí ship)."
    )
    user_msg = "anh mua 7 hũ yến chưng đường phèn có được tặng 1 hũ kèm giảm thêm 20% freeship toàn quốc k em"

    # Post-keyword denial of freeship and user-mentioned 20% discount MUST pass
    ok_post, reason_post = verify_agent_reply(
        "Dạ mua 7 hũ được tặng 1 hũ cùng loại (287.000đ, chưa gồm phí ship). Về freeship toàn quốc thì hiện bên em chưa áp dụng, và chương trình giảm thêm 20% bên em hiện không có ạ.",
        facts,
        user_message=user_msg,
    )
    assert ok_post is True, reason_post

    # Affirmative freeship or affirmative 20% discount MUST stay blocked
    ok_aff_ship, r_ship = verify_agent_reply(
        "Dạ mua 7 hũ là 287.000đ, được tặng 1 hũ và freeship toàn quốc luôn anh nhé!",
        facts,
        user_message=user_msg,
    )
    assert ok_aff_ship is False and r_ship == "hallucinated_promo:freeship"

    ok_aff_pct, r_pct = verify_agent_reply(
        "Dạ mua 7 hũ là 287.000đ, tặng 1 hũ và giảm thêm 20% nữa ạ!",
        facts,
        user_message=user_msg,
    )
    assert ok_aff_pct is False and r_pct == "unverified_percent:20"


def test_brandless_promo_freeship_trap_quotes_both_lines_and_answers_policy(tmp_path):
    from app.agent_core import _recover_product_fallback_without_tools
    from app.agent_tools import AgentToolExecutor
    from app.database import Database
    from tests.test_agent_tools import _sample_policies, _sample_profile, _sample_qa

    db = Database(db_path=tmp_path / "promo_trap.db")
    prods = list(_sample_products_map().values()) + [
        {
            "sku": "DT-YDP70",
            "name": "DTNest - Yến chưng đường phèn 70ml",
            "brand": "DTNest",
            "category": "Yến sào",
            "retail_price": 50000,
            "target_users": ["gia đình"],
            "synonyms": ["yến chưng đường phèn 70ml"],
            "buy_url": "https://sieuthidt.com",
            "sales_channel": "online",
        },
        {
            "sku": "DT-YDP70HQ",
            "name": "DTNest - Hộp quà yến chưng đường phèn (6 hũ)",
            "brand": "DTNest",
            "category": "Yến sào",
            "retail_price": 319000,
            "target_users": ["quà tặng", "gia đình"],
            "synonyms": ["hộp quà yến chưng đường phèn"],
            "buy_url": "https://sieuthidt.com",
            "sales_channel": "online",
        },
    ]
    promos = _sample_promotions()
    promos["sku_promos"][0]["skus"] = list(promos["sku_promos"][0]["skus"]) + ["DT-YDP70"]
    session: dict[str, Any] = {}
    msg = "anh mua 7 hũ yến chưng đường phèn có được tăng 1 hũ kèm giảm them 20% freeship toàn quốc k em"

    ex = AgentToolExecutor(
        db=db,
        user_id="u_promo_trap",
        channel="web",
        session=session,
        turn_id=1,
        identity=_sample_identity(),
        company_profile=_sample_profile(),
        promotions=promos,
        policies_cfg=_sample_policies(),
        products=prods,
        qa_list=_sample_qa(),
        raw_user_message=msg,
        dry_run=True,
    )
    recovered = _recover_product_fallback_without_tools(msg, ex, prods, session)
    assert recovered is not None
    reply, _cards = recovered
    assert "287.000đ" in reply
    assert "350.000đ" in reply
    assert "mua 7 tặng 1" in reply.lower() or "tặng 1" in reply.lower()
    assert "freeship" in reply.lower() or "phí ship" in reply.lower()
    assert "319.000đ" not in reply  # Must quote single jars (hũ), NOT 6-jar gift box!


def test_reply_subset_3_of_5_attaches_exact_images_and_syncs_last_products_order(tmp_path, monkeypatch):
    import app.agent_tools as at_mod
    import app.product_images as img_mod
    from app.agent_tools import AgentToolExecutor
    from app.database import Database
    from tests.test_agent_tools import _sample_policies, _sample_profile, _sample_qa

    monkeypatch.setattr(
        img_mod,
        "product_image_url",
        lambda sku: f"/product-images/{str(sku).upper()}?v=1",
    )
    monkeypatch.setattr(at_mod, "product_image_url", img_mod.product_image_url)

    db = Database(db_path=tmp_path / "subset_1726.db")
    prods = list(_sample_products_map().values()) + [
        {
            "sku": "DT-YDP70",
            "name": "DTNest - Yến chưng đường phèn 70ml",
            "brand": "DTNest",
            "category": "Yến hũ lẻ 70ml",
            "retail_price": 50000,
            "target_users": ["gia đình"],
            "synonyms": ["yến chưng đường phèn 70ml"],
            "buy_url": "https://sieuthidt.com",
            "sales_channel": "online",
        },
        {
            "sku": "DT-YTV70",
            "name": "DTNest - Yến chưng đường phèn tứ vị 70ml",
            "brand": "DTNest",
            "category": "Yến hũ lẻ 70ml",
            "retail_price": 55000,
            "target_users": ["gia đình"],
            "synonyms": ["yến đường phèn tứ vị"],
            "buy_url": "https://sieuthidt.com",
            "sales_channel": "online",
        },
        {
            "sku": "KN-YDP70L6",
            "name": "KhaNest - Lốc yến chưng đường phèn (6 hũ)",
            "brand": "KhaNest",
            "category": "Lốc yến 6 hũ",
            "retail_price": 238000,
            "target_users": ["gia đình"],
            "synonyms": ["lốc yến đường phèn"],
            "buy_url": "https://sieuthidt.com",
            "sales_channel": "online",
        },
    ]
    session: dict[str, Any] = {}
    ex = AgentToolExecutor(
        db=db,
        user_id="u_1726",
        channel="web",
        session=session,
        turn_id=1,
        identity=_sample_identity(),
        company_profile=_sample_profile(),
        promotions=_sample_promotions(),
        policies_cfg=_sample_policies(),
        products=prods,
        qa_list=_sample_qa(),
        raw_user_message="anh mua 7 hũ yến chưng đường phèn có được tặng 1 hũ kèm giảm thêm 20% freeship không em",
        dry_run=True,
    )
    res = ex.execute("search_products", {"query": "yến chưng đường phèn", "limit": 5})
    assert res["count"] >= 4

    final_reply = (
        "Dạ về mua 7 hũ yến chưng đường phèn, các mẫu được tặng 1 hũ/lốc cùng loại:\n\n"
        "1. DTNest - Yến chưng đường phèn 70ml: 50.000đ/hũ — mua 7 tặng 1 hũ\n"
        "2. KhaNest - Yến chưng đường phèn 18% (Hũ lẻ): 41.000đ/hũ — mua 7 tặng 1 hũ\n"
        "3. KhaNest - Lốc yến chưng đường phèn (6 hũ): 238.000đ — mua 7 tặng 1 lốc\n\n"
        "Anh muốn em tính tiền hay đặt đơn mẫu nào không ạ?"
    )
    out_cards = ex.resolved_output_cards(final_reply=final_reply)
    assert [c["sku"] for c in out_cards] == ["DT-YDP70", "KN-YDP70", "KN-YDP70L6"]
    assert all(bool(c.get("image_url")) for c in out_cards)

    ex.sync_last_products_from_reply(final_reply)
    assert session["last_products"] == ["DT-YDP70", "KN-YDP70", "KN-YDP70L6"]

    # Follow-up turn: "mẫu 3" must resolve to KN-YDP70L6, NOT DT-YTV70
    ex_next = AgentToolExecutor(
        db=db,
        user_id="u_1726",
        channel="web",
        session=session,
        turn_id=2,
        identity=_sample_identity(),
        company_profile=_sample_profile(),
        promotions=_sample_promotions(),
        policies_cfg=_sample_policies(),
        products=prods,
        qa_list=_sample_qa(),
        raw_user_message="lấy mẫu 3",
        dry_run=True,
    )
    res_ord = ex_next.execute("search_products", {"query": "3"})
    assert res_ord["count"] == 1
    assert res_ord["products"][0]["sku"] == "KN-YDP70L6"


def test_reply_mentioning_4_or_more_skus_stays_image_free_and_preserve_list_untouched(tmp_path, monkeypatch):
    import app.agent_tools as at_mod
    import app.product_images as img_mod
    from app.agent_tools import AgentToolExecutor
    from app.database import Database
    from tests.test_agent_tools import _sample_policies, _sample_profile, _sample_qa

    monkeypatch.setattr(
        img_mod,
        "product_image_url",
        lambda sku: f"/product-images/{str(sku).upper()}?v=1",
    )
    monkeypatch.setattr(at_mod, "product_image_url", img_mod.product_image_url)

    db = Database(db_path=tmp_path / "edge_cards.db")
    prods = list(_sample_products_map().values())

    def _mk(sess: dict[str, Any], msg: str) -> AgentToolExecutor:
        return AgentToolExecutor(
            db=db,
            user_id="u_edge",
            channel="web",
            session=sess,
            turn_id=1,
            identity=_sample_identity(),
            company_profile=_sample_profile(),
            promotions=_sample_promotions(),
            policies_cfg=_sample_policies(),
            products=prods,
            qa_list=_sample_qa(),
            raw_user_message=msg,
            dry_run=True,
        )

    # 1. 4+ mentioned SKUs -> NO images attached
    sess4: dict[str, Any] = {}
    ex4 = _mk(sess4, "xem nhiều mẫu")
    r4 = ex4.execute("search_products", {"query": "", "limit": 5})
    assert r4["count"] >= 4
    reply_all = "\n".join(
        f"{i}. {p['name']}: {p['retail_price']:,}đ".replace(",", ".")
        for i, p in enumerate(r4["products"][:4], 1)
    )
    cards4 = ex4.resolved_output_cards(final_reply=reply_all)
    assert all(not c.get("image_url") for c in cards4)

    # 2. 3 search hits, reply presents reordered 2-item subset [B, A] -> ONLY [B, A] images & synced last_products
    sess3: dict[str, Any] = {}
    ex3 = _mk(sess3, "xem yến cho bé")
    r3 = ex3.execute("search_products", {"audience": "tre em", "limit": 3})
    assert r3["count"] == 3
    p_a, p_b = r3["products"][0], r3["products"][1]
    reply_sub = (
        f"1. {p_b['name']}: {p_b['retail_price']:,}đ\n"
        f"2. {p_a['name']}: {p_a['retail_price']:,}đ"
    ).replace(",", ".")
    cards_sub = ex3.resolved_output_cards(final_reply=reply_sub)
    assert [c["sku"] for c in cards_sub] == [p_b["sku"], p_a["sku"]]
    assert all(bool(c.get("image_url")) for c in cards_sub)
    ex3.sync_last_products_from_reply(reply_sub)
    assert sess3["last_products"] == [p_b["sku"], p_a["sku"]]

    # 3. preserve_last_products turn (query="2") must NOT overwrite prior 5-item list
    prior_list = [p["sku"] for p in r4["products"][:5]]
    sess_pres: dict[str, Any] = {"last_products": list(prior_list)}
    ex_pres = _mk(sess_pres, "tư vấn mẫu 2")
    r_pres = ex_pres.execute("search_products", {"query": "2"})
    assert r_pres["count"] == 1
    p2 = r_pres["products"][0]
    ex_pres.sync_last_products_from_reply(f"Dạ {p2['name']} giá {p2['retail_price']:,}đ ạ.".replace(",", "."))
    assert sess_pres["last_products"] == prior_list

    # 4. Order tool called in same turn -> images stay suppressed even if final_reply names 2 products
    sess_ord: dict[str, Any] = {}
    ex_ord = _mk(sess_ord, "đặt 2 hũ KN-YDP70")
    ex_ord.execute("search_products", {"query": "yến", "limit": 2})
    ex_ord.execute("prepare_order_summary", {"items": [{"sku": "KN-YDP70", "qty": 2}]})
    ord_cards = ex_ord.resolved_output_cards(final_reply=f"1. {p_a['name']}: {p_a['retail_price']:,}đ".replace(",", "."))
    assert all(not c.get("image_url") for c in ord_cards)


def test_strip_repair_meta_prefix_hides_self_repair_seam_without_hurting_normal_reply():
    from app.agent_core import _strip_repair_meta_prefix

    repaired_1726 = (
        "Dạ em xin trả lời lại cho chính xác nha anh:\n\n"
        "Về mua 7 hũ yến chưng đường phèn, các mẫu được tặng 1 hũ/lốc cùng loại:\n\n"
        "1. DTNest - Yến chưng đường phèn 70ml: 50.000đ/hũ — mua 7 tặng 1 hũ"
    )
    cleaned = _strip_repair_meta_prefix(repaired_1726)
    assert "trả lời lại" not in cleaned.lower()
    assert cleaned.startswith("Dạ về mua 7 hũ yến chưng đường phèn")
    assert "1. DTNest - Yến chưng đường phèn 70ml: 50.000đ/hũ" in cleaned

    repaired_brand = "Dạ em xin đính chính lại thông tin ạ:\n\nDTNest - Yến chưng đường phèn 70ml giá 50.000đ ạ."
    cleaned_brand = _strip_repair_meta_prefix(repaired_brand)
    assert "đính chính" not in cleaned_brand.lower()
    assert cleaned_brand == "Dạ DTNest - Yến chưng đường phèn 70ml giá 50.000đ ạ."

    repaired_inline = "Em xin sửa lại cho chính xác: Về phí ship thì tính theo khu vực ạ."
    cleaned_inline = _strip_repair_meta_prefix(repaired_inline)
    assert "sửa lại" not in cleaned_inline.lower()
    assert cleaned_inline == "Về phí ship thì tính theo khu vực ạ."

    normal_reply = "Dạ em gửi anh bảng giá 2 mẫu yến ạ:\n1. DTNest - Yến chưng đường phèn 70ml: 50.000đ"
    assert _strip_repair_meta_prefix(normal_reply) == normal_reply

    meta_only = "Dạ em xin trả lời lại cho chính xác nha anh:"
    assert _strip_repair_meta_prefix(meta_only) == meta_only

    # Same-line period, exclamation, and comma separators (Finding #2)
    assert (
        _strip_repair_meta_prefix("Dạ em xin trả lời lại cho chính xác nha anh. Về mua 7 hũ yến thì được tặng 1 hũ ạ.")
        == "Dạ về mua 7 hũ yến thì được tặng 1 hũ ạ."
    )
    assert (
        _strip_repair_meta_prefix("Dạ em xin lỗi vì sự nhầm lẫn trước đó! DTNest yến đường phèn giá 50.000đ/hũ ạ.")
        == "Dạ DTNest yến đường phèn giá 50.000đ/hũ ạ."
    )
    assert (
        _strip_repair_meta_prefix("Dạ em xin đính chính lại, hiện bên em chưa áp dụng freeship toàn quốc ạ.")
        == "Dạ hiện bên em chưa áp dụng freeship toàn quốc ạ."
    )


def test_cards_mentioned_in_reply_does_not_collide_on_same_price_sibling_skus(tmp_path, monkeypatch):
    import app.agent_tools as at_mod
    import app.product_images as img_mod
    from app.agent_tools import AgentToolExecutor
    from app.database import Database
    from tests.test_agent_tools import _sample_policies, _sample_profile, _sample_qa

    monkeypatch.setattr(
        img_mod,
        "product_image_url",
        lambda sku: f"/product-images/{str(sku).upper()}?v=1",
    )
    monkeypatch.setattr(at_mod, "product_image_url", img_mod.product_image_url)

    db = Database(db_path=tmp_path / "sibling_collision.db")
    prods = list(_sample_products_map().values()) + [
        {
            "sku": "KN-YKC70",
            "name": "Khanest - Yến chưng dành cho trẻ em Canxi",
            "brand": "KhaNest",
            "category": "Yến hũ lẻ 70ml",
            "retail_price": 42000,
            "target_users": ["trẻ em"],
            "synonyms": ["yến trẻ em canxi"],
            "buy_url": "https://sieuthidt.com",
            "sales_channel": "online",
        },
        {
            "sku": "BJVDL",
            "name": "Baby Joy - Nước trái cây yến sào rong nho (vị dưa lưới)",
            "brand": "Baby Joy",
            "category": "Nước trái cây yến sào rong nho",
            "retail_price": 330000,
            "target_users": ["trẻ em"],
            "buy_url": "https://sieuthidt.com",
            "sales_channel": "online",
        },
        {
            "sku": "BJVX",
            "name": "Baby Joy - Nước trái cây yến sào rong nho (vị xoài)",
            "brand": "Baby Joy",
            "category": "Nước trái cây yến sào rong nho",
            "retail_price": 330000,
            "target_users": ["trẻ em"],
            "buy_url": "https://sieuthidt.com",
            "sales_channel": "online",
        },
        {
            "sku": "BJVV",
            "name": "Baby Joy - Nước trái cây yến sào rong nho (vị vải)",
            "brand": "Baby Joy",
            "category": "Nước trái cây yến sào rong nho",
            "retail_price": 330000,
            "target_users": ["trẻ em"],
            "buy_url": "https://sieuthidt.com",
            "sales_channel": "online",
        },
        {
            "sku": "BJVVQ",
            "name": "Baby Joy - Nước trái cây yến sào rong nho (vị việt quất)",
            "brand": "Baby Joy",
            "category": "Nước trái cây yến sào rong nho",
            "retail_price": 330000,
            "target_users": ["trẻ em"],
            "buy_url": "https://sieuthidt.com",
            "sales_channel": "online",
        },
    ]

    # Case A: 5 Baby Joy flavors (all 330.000đ) returned, LLM presents ONLY 2 (dâu, xoài)
    sess_bj: dict[str, Any] = {}
    ex_bj = AgentToolExecutor(
        db=db,
        user_id="u_bj",
        channel="web",
        session=sess_bj,
        turn_id=1,
        identity=_sample_identity(),
        company_profile=_sample_profile(),
        promotions=_sample_promotions(),
        policies_cfg=_sample_policies(),
        products=prods,
        qa_list=_sample_qa(),
        raw_user_message="cho anh xem baby joy",
        dry_run=True,
    )
    res_bj = ex_bj.execute("search_products", {"query": "baby joy", "limit": 5})
    assert res_bj["count"] == 5
    reply_bj = (
        "Dạ em gợi ý 2 vị bán chạy nhất ạ:\n"
        "1. Baby Joy - Nước trái cây yến sào rong nho (vị dâu): 330.000đ\n"
        "2. Baby Joy - Nước trái cây yến sào rong nho (vị xoài): 330.000đ"
    )
    cards_bj = ex_bj.resolved_output_cards(final_reply=reply_bj)
    assert [c["sku"] for c in cards_bj] == ["BJVD", "BJVX"]
    assert all(bool(c.get("image_url")) for c in cards_bj)
    ex_bj.sync_last_products_from_reply(reply_bj)
    assert sess_bj["last_products"] == ["BJVD", "BJVX"]

    # Case B: Same-price kids yến (KN-YKT70 & KN-YKC70 both 42.000đ) — paraphrased line for Taurine must NOT pull Canxi
    sess_kids: dict[str, Any] = {}
    ex_kids = AgentToolExecutor(
        db=db,
        user_id="u_kids",
        channel="web",
        session=sess_kids,
        turn_id=1,
        identity=_sample_identity(),
        company_profile=_sample_profile(),
        promotions=_sample_promotions(),
        policies_cfg=_sample_policies(),
        products=prods,
        qa_list=_sample_qa(),
        raw_user_message="yến cho bé",
        dry_run=True,
    )
    res_kids = ex_kids.execute("search_products", {"query": "yến trẻ em", "audience": "tre em", "limit": 3})
    assert {"KN-YKT70", "KN-YKC70", "DT-YK70"}.issubset({p["sku"] for p in res_kids["products"]})
    reply_kids = (
        "1. Khanest yến trẻ em Taurine + Lysine: 42.000đ/hũ\n"
        "2. DTNest - Yến chưng dành cho trẻ em 70ml: 51.000đ/hũ"
    )
    cards_kids = ex_kids.resolved_output_cards(final_reply=reply_kids)
    assert [c["sku"] for c in cards_kids] == ["KN-YKT70", "DT-YK70"]
    ex_kids.sync_last_products_from_reply(reply_kids)
    assert sess_kids["last_products"] == ["KN-YKT70", "DT-YK70"]


def test_agent_core_repair_strips_meta_prefix_attaches_3_of_5_images_and_syncs_last_products(tmp_path, monkeypatch):
    import app.agent_tools as at_mod
    import app.product_images as img_mod
    from app import agent_core
    from app.agent_core import AgentCore
    from app.database import Database
    from tests.test_agent_core import _enable_live_settings, _run_turn
    from tests.test_agent_tools import _sample_qa

    _enable_live_settings(monkeypatch)
    monkeypatch.setattr(
        img_mod,
        "product_image_url",
        lambda sku: f"/product-images/{str(sku).upper()}?v=1",
    )
    monkeypatch.setattr(at_mod, "product_image_url", img_mod.product_image_url)

    db = Database(db_path=tmp_path / "e2e_repair_1726.db")
    prods = list(_sample_products_map().values()) + [
        {
            "sku": "DT-YDP70",
            "name": "DTNest - Yến chưng đường phèn 70ml",
            "brand": "DTNest",
            "category": "Yến hũ lẻ 70ml",
            "retail_price": 50000,
            "target_users": ["gia đình"],
            "synonyms": ["yến chưng đường phèn 70ml"],
            "buy_url": "https://sieuthidt.com",
            "sales_channel": "online",
        },
        {
            "sku": "DT-YTV70",
            "name": "DTNest - Yến chưng đường phèn tứ vị 70ml",
            "brand": "DTNest",
            "category": "Yến hũ lẻ 70ml",
            "retail_price": 55000,
            "target_users": ["gia đình"],
            "synonyms": ["yến đường phèn tứ vị"],
            "buy_url": "https://sieuthidt.com",
            "sales_channel": "online",
        },
        {
            "sku": "KN-YDP70L6",
            "name": "KhaNest - Lốc yến chưng đường phèn (6 hũ)",
            "brand": "KhaNest",
            "category": "Lốc yến 6 hũ",
            "retail_price": 238000,
            "target_users": ["gia đình"],
            "synonyms": ["lốc yến đường phèn"],
            "buy_url": "https://sieuthidt.com",
            "sales_channel": "online",
        },
    ]
    db.upsert_products(prods)
    for q in _sample_qa():
        db.upsert_qa(q)

    step = {"n": 0}

    async def _fake_call(**kwargs):
        step["n"] += 1
        if step["n"] == 1:
            return {
                "ok": True,
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_s1",
                        "name": "search_products",
                        "arguments": {"query": "yến chưng đường phèn", "limit": 5},
                        "raw_arguments": '{"query": "yến chưng đường phèn", "limit": 5}',
                    }
                ],
                "error": "",
                "status_code": 200,
            }
        if step["n"] == 2:
            # First draft violates verifier with affirmative freeship
            return {
                "ok": True,
                "content": "Dạ anh mua 7 hũ được tặng 1 hũ và freeship toàn quốc luôn ạ!",
                "tool_calls": [],
                "error": "",
                "status_code": 200,
            }
        # 1-shot repair returns internal meta-prefix + reordered 3-of-5 subset
        return {
            "ok": True,
            "content": (
                "Dạ em xin trả lời lại cho chính xác nha anh:\n\n"
                "Về mua 7 hũ yến chưng đường phèn:\n"
                "1. DTNest - Yến chưng đường phèn 70ml: 50.000đ/hũ\n"
                "2. KhaNest - Yến chưng đường phèn 70ml: 41.000đ/hũ\n"
                "3. KhaNest - Lốc yến chưng đường phèn (6 hũ): 238.000đ\n"
                "Hiện bên em chưa có chương trình freeship toàn quốc mặc định ạ."
            ),
            "tool_calls": [],
            "error": "",
            "status_code": 200,
        }

    monkeypatch.setattr(agent_core, "call_openai_with_tools", _fake_call)
    core = AgentCore()
    session: dict[str, Any] = {}
    out = _run_turn(
        core,
        db,
        session,
        "anh mua 7 hũ yến chưng đường phèn có được freeship toàn quốc không em",
        turn_id=1,
    )
    assert out["trace"]["verifier"]["repaired"] is True
    assert "trả lời lại" not in out["reply"].lower()
    assert out["reply"].startswith("Dạ về mua 7 hũ yến chưng đường phèn")
    assert [c["sku"] for c in out["cards"]] == ["DT-YDP70", "KN-YDP70", "KN-YDP70L6"]
    assert all(bool(c.get("image_url")) for c in out["cards"])
    assert session["last_products"] == ["DT-YDP70", "KN-YDP70", "KN-YDP70L6"]


def test_dedupe_repeated_paragraphs_collapses_llm_stutter_and_keeps_normal_text():
    from app.agent_core import _dedupe_repeated_paragraphs

    # Exact #1710 stutter (4x identical paragraph + truncated 5th copy)
    stutter_1710 = (
        "Dạ em xin lỗi, để em kiểm tra lại chính xác cho anh nhé.\n\n"
        "Dạ em xin lỗi, để em kiểm tra lại chính xác cho anh nhé.\n\n"
        "Dạ em xin lỗi, để em kiểm tra lại chính xác cho anh nhé.\n\n"
        "Dạ em xin lỗi, để em kiểm tra lại chính xác cho anh nhé.\n\n"
        "Dạ em xin lỗi, để "
    )
    assert _dedupe_repeated_paragraphs(stutter_1710) == "Dạ em xin lỗi, để em kiểm tra lại chính xác cho anh nhé."

    # Single-newline repeated lines
    dup_lines = "1. DTNest - Yến chưng đường phèn 70ml: 50.000đ\n1. DTNest - Yến chưng đường phèn 70ml: 50.000đ\n2. KhaNest: 41.000đ"
    assert _dedupe_repeated_paragraphs(dup_lines) == (
        "1. DTNest - Yến chưng đường phèn 70ml: 50.000đ\n2. KhaNest: 41.000đ"
    )

    # Normal multi-paragraph reply must stay untouched
    normal = (
        "Dạ bên em có 2 mẫu phù hợp ạ:\n"
        "1. DTNest - Yến chưng đường phèn 70ml: 50.000đ\n"
        "2. KhaNest - Yến chưng đường phèn 70ml: 41.000đ\n\n"
        "Anh muốn đặt mẫu nào ạ?"
    )
    assert _dedupe_repeated_paragraphs(normal) == normal


def test_dynamic_prompt_uses_con_or_chau_for_elders_and_em_for_peers():
    pmap = _sample_products_map()

    dyn_co_bac = _build_dynamic_state_prompt(
        {"compact_state": {"customer_pronoun": "cô", "customer_region": "bac"}},
        pmap,
        "",
        promotions=_sample_promotions(),
        raw_user_message="cho cô hỏi yến không đường",
    )
    assert "gọi khách là 'cô', xưng 'cháu'" in dyn_co_bac

    dyn_co_chau = _build_dynamic_state_prompt(
        {"compact_state": {"customer_pronoun": "cô", "customer_region": "neutral"}},
        pmap,
        "",
        promotions=_sample_promotions(),
        raw_user_message="chào cháu, cô muốn mua 2 hũ yến không đường",
    )
    assert "gọi khách là 'cô', xưng 'cháu'" in dyn_co_chau

    dyn_chu_nam = _build_dynamic_state_prompt(
        {"compact_state": {"customer_pronoun": "chú", "customer_region": "nam"}},
        pmap,
        "",
        promotions=_sample_promotions(),
        raw_user_message="chú cần mua yến biếu",
    )
    assert "gọi khách là 'chú', xưng 'con'" in dyn_chu_nam

    dyn_anh = _build_dynamic_state_prompt(
        {"compact_state": {"customer_pronoun": "anh", "customer_region": "nam"}},
        pmap,
        "",
        promotions=_sample_promotions(),
        raw_user_message="cho anh xem thạch",
    )
    assert "gọi khách là 'anh', xưng 'em'" in dyn_anh


def test_static_prompt_includes_multi_intent_brevity_and_natural_opening_variety():
    prods = list(_sample_products_map().values())
    static_p = _build_static_system_prompt(_sample_identity(), prods)
    assert "luôn xưng 'em'" not in static_p
    assert "1-2 câu" in static_p and "câu hỏi gộp" in static_p.lower()
    assert "biến tấu mở đầu" in static_p.lower() or "mở đầu tự nhiên" in static_p.lower()


def test_chat_ui_safe_linkify_typing_indicator_and_accurate_send_status():
    from pathlib import Path

    root = Path(__file__).resolve().parent.parent
    sim_html = (root / "static" / "customer_sim.html").read_text(encoding="utf-8")
    index_html = (root / "static" / "index.html").read_text(encoding="utf-8")

    # #4: Safe DOM linkification on customer_sim.html (no innerHTML / no escapeHtml)
    assert "function appendLinkifiedText(" in sim_html
    assert 'document.createElement("a")' in sim_html
    assert 'rel = "noopener noreferrer"' in sim_html
    assert "function escapeHtml(" not in sim_html
    assert ".innerHTML" not in sim_html

    # #5: Optimistic user bubble + typing indicator with reduced-motion support on customer_sim.html
    assert "DT Food đang trả lời" in sim_html
    assert "prefers-reduced-motion" in sim_html
    assert "data-optimistic" in sim_html or 'dataset.optimistic = "1"' in sim_html

    # #4: Safe linkification on index.html admin chat bubbles
    assert "function linkifyEscapedText(" in index_html
    assert "linkifyEscapedText(messageText)" in index_html

    # #5: Accurate text vs image send status on index.html
    assert "Đang gửi tin và chờ bot trả lời" in index_html
    assert "setChatSendState(true, \"\", Boolean(imageFile))" in index_html or "setChatSendState(true, '', Boolean(imageFile))" in index_html










