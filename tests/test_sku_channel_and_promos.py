"""Kiểm thử kiến trúc SKU đa kênh (sales_channel: online / offline_only) và Khuyến mãi theo nhóm SKU (sku_promos)."""

from __future__ import annotations

import asyncio
import re
from pathlib import Path

from tests.test_end_to_end import isolated_env  # noqa: F401


def _seed_mixed_catalog(db):
    db.upsert_products(
        [
            {
                "sku": "KN-YDP70",
                "stt": 1,
                "name": "KhaNest - Yến chưng đường phèn 70ml",
                "brand": "KhaNest",
                "category": "Yến sào",
                "retail_price": 41000,
                "sales_channel": "online",
            },
            {
                "sku": "DT-YK70L6",
                "stt": 2,
                "name": "DTNest - Lốc yến chưng dành cho trẻ em (6 hũ)",
                "brand": "DTNest",
                "category": "Yến sào",
                "retail_price": 304000,
                "target_users": ["tre_em"],
                "sales_channel": "online",
            },
            {
                "sku": "DT-YK70C",
                "stt": 3,
                "name": "DTNest - Khay màng co yến chưng dành cho trẻ em (6 hũ)",
                "brand": "DTNest",
                "category": "Yến sào",
                "retail_price": 293000,
                "target_users": ["tre_em"],
                "sales_channel": "online",
            },
            {
                "sku": "DT-YT800",
                "stt": 4,
                "name": "DTNest - Yến tươi thố 800g",
                "brand": "DTNest",
                "category": "Yến sào",
                "retail_price": 1320000,
                "sales_channel": "online",
            },
            {
                "sku": "HCYTT",
                "stt": 5,
                "name": "Hộp chè yến cao cấp Premium (2 rong nho, 2 ngũ vị)",
                "brand": "DTNest",
                "category": "Chè yến",
                "retail_price": 660000,
                "target_users": ["qua_tang"],
                "sales_channel": "online",
            },
            {
                "sku": "TM4V",
                "stt": 6,
                "name": "Thạch mềm rong nho 4 vị",
                "brand": "DTNest",
                "category": "Thạch",
                "retail_price": 238000,
                "sales_channel": "online",
            },
            {
                "sku": "DT-YK70HQ",
                "stt": 7,
                "name": "DTNest - Hộp quà yến chưng cho trẻ em (6 hũ)",
                "brand": "DTNest",
                "category": "Yến sào",
                "retail_price": 0,
                "target_users": ["tre_em", "qua_tang"],
                "synonyms": ["hộp quà yến chưng cho trẻ em", "hộp quà yến trẻ em"],
                "notes": "Chỉ bán tại cửa hàng.",
                "sales_channel": "offline_only",
            },
            {
                "sku": "CYH4",
                "stt": 8,
                "name": "Hộp chè yến cao cấp (2 rong nho, 2 ngũ vị)",
                "brand": "DTNest",
                "category": "Chè yến",
                "retail_price": 0,
                "target_users": ["qua_tang"],
                "synonyms": ["hộp chè yến cao cấp 2 rong 2 ngũ vị", "hộp 4 chè yến"],
                "notes": "Chỉ bán tại cửa hàng.",
                "sales_channel": "offline_only",
            },
        ]
    )


def test_offline_only_skus_never_leak_into_budget_catalog_or_online_orders(isolated_env):
    from app.agent_tools import AgentToolExecutor
    import app.config as cfg

    client, db, _eng = isolated_env
    _seed_mixed_catalog(db)
    client.put("/api/context/identity", json={"brand_name": "DT Food", "hotline": "0833 83 11 83"})
    client.put(
        "/api/promotions",
        json={
            "allow_stacking": False,
            "sku_promos": [
                {
                    "id": "hq_5_1",
                    "title": "Hộp quà — Mua 5 tặng 1 cùng mã",
                    "enabled": True,
                    "skus": ["DT-YK70HQ", "CYH4", "HCYTT"],
                    "buy_qty": 5,
                    "free_qty": 1,
                    "gift_type": "same_sku",
                }
            ],
        },
    )

    def _ex():
        return AgentToolExecutor(
            db=db, user_id="u_sku", channel="web", session=db.get_session("u_sku"), turn_id=1,
            identity=cfg.load_bot_identity(), company_profile={}, promotions=cfg.load_promotions(),
            policies_cfg={}, products=db.get_all_products(), qa_list=[], dry_run=True,
        )

    r_bud = _ex().execute("search_products", {"audience": "trẻ em", "max_price": 300000})
    bud_skus = [p["sku"] for p in r_bud["products"]]
    assert "DT-YK70HQ" not in bud_skus
    assert all(p["orderable"] for p in r_bud["products"])

    r_off = _ex().execute("search_products", {"query": "DT-YK70HQ"})
    hit_off = [p for p in r_off["products"] if p["sku"] == "DT-YK70HQ"][0]
    assert hit_off["orderable"] is False
    assert "0đ" not in hit_off["price_display"]
    assert "Mua 5 tặng 1" in hit_off["promo"]
    assert _ex().execute("quote_cart", {"items": [{"sku": "DT-YK70HQ", "qty": 1}]})["ok"] is False

    upd = client.put(
        "/api/products/DT-YK70HQ",
        json={
            "sku": "DT-YK70HQ",
            "name": "DTNest - Hộp quà yến chưng cho trẻ em (6 hũ)",
            "brand": "DTNest",
            "category": "Yến sào",
            "retail_price": 325000,
            "sales_channel": "online",
        },
    )
    assert upd.status_code == 200
    r_now = _ex().execute("quote_cart", {"items": [{"sku": "DT-YK70HQ", "qty": 1}]})
    assert r_now["ok"] is True and r_now["total_price"] == 325000

    bad = client.post(
        "/api/products",
        json={"sku": "BAD-CH", "name": "Test", "retail_price": 10000, "sales_channel": "mars"},
    )
    assert bad.status_code == 400


def test_sku_promos_cart_calculation_query_and_policy_sync_preservation(isolated_env):
    from app.agent_tools import AgentToolExecutor
    import app.config as cfg

    client, db, _eng = isolated_env
    _seed_mixed_catalog(db)

    res = client.put(
        "/api/promotions",
        json={
            "allow_stacking": False,
            "shipping_policy": {"status": "active", "note": "Giao 3-5 ngày"},
            "sku_promos": [
                {
                    "id": "p_7_1",
                    "title": "Yến hũ lẻ 70ml — Mua 7 tặng 1 cùng mã",
                    "enabled": True,
                    "skus": ["KN-YDP70"],
                    "buy_qty": 7,
                    "free_qty": 1,
                    "gift_type": "same_sku",
                },
                {
                    "id": "p_3_1",
                    "title": "Yến tươi thố 800g — Mua 3 tặng 1 cùng mã",
                    "enabled": True,
                    "skus": ["DT-YT800"],
                    "buy_qty": 3,
                    "free_qty": 1,
                    "gift_type": "same_sku",
                },
                {
                    "id": "p_1_2g",
                    "title": "Thạch mềm 4 vị — Mua 1 hộp tặng 2 gói cùng loại",
                    "enabled": True,
                    "skus": ["TM4V"],
                    "buy_qty": 1,
                    "free_qty": 2,
                    "gift_type": "bonus_item",
                    "gift_unit": "gói cùng loại",
                },
            ],
        },
    )
    assert res.status_code == 200
    assert len(res.json()["sku_promos"]) == 3

    pol_res = client.put(
        "/api/policies",
        json={
            "policies": {
                "van_chuyen": {
                    "enabled": True,
                    "content": "Xử lý đơn trong 24h, giao hàng 3-5 ngày; phí ship theo đơn vị vận chuyển.",
                }
            }
        },
    )
    assert pol_res.status_code == 200
    assert len(client.get("/api/promotions").json()["sku_promos"]) == 3

    def _ex():
        return AgentToolExecutor(
            db=db, user_id="u_promo", channel="web", session=db.get_session("u_promo"), turn_id=1,
            identity=cfg.load_bot_identity(), company_profile={}, promotions=cfg.load_promotions(),
            policies_cfg=cfg.load_policies(), products=db.get_all_products(), qa_list=[], dry_run=True,
        )

    r_cart1 = _ex().execute("quote_cart", {"items": [{"sku": "KN-YDP70", "qty": 7}]})
    assert r_cart1["total_price"] == 287000
    assert any("tặng 1 hũ cùng loại" in g for g in r_cart1["gifts"])

    r_cart_hint = _ex().execute("quote_cart", {"items": [{"sku": "KN-YDP70", "qty": 5}]})
    assert r_cart_hint["total_price"] == 205000
    assert "lấy thêm 2 hũ" in r_cart_hint["items"][0]["promo_hint"]

    r_cart2 = _ex().execute("quote_cart", {"items": [{"sku": "TM4V", "qty": 2}]})
    assert r_cart2["total_price"] == 476000
    assert any("tặng 4 gói cùng loại" in g for g in r_cart2["gifts"])

    r_all = _ex().execute("lookup_knowledge", {"query": "shop đang có khuyến mãi gì?", "topic": "promo"})
    assert r_all["found"] is True
    assert "Mua 7 tặng 1" in r_all["facts"]
    assert "Mua 1 hộp tặng 2 gói" in r_all["facts"]


def test_index_html_has_sales_channel_and_sku_promos_controls_without_xss():
    html = (Path(__file__).resolve().parent.parent / "static" / "index.html").read_text(encoding="utf-8")
    for marker in (
        "skuChannelFilter",
        "mSkuChannelOnline",
        "mSkuChannelOffline",
        "skuPromoList",
        "btnAddSkuPromo",
        "promoDirtyBadge",
        "promoAdvancedDetails",
        "promoSkuSearch",
        "promoTestDirtyWarn",
        "promo-acc-summary",
    ):
        assert marker in html
    dangerous = re.findall(r"""(?:onclick|onchange|oninput|ontoggle)="[^"]*\$\{esc\(""", html)
    assert dangerous == []
