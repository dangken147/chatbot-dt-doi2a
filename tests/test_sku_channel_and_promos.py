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
    client, db, eng = isolated_env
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

    # 1. Gợi ý ngân sách không bao giờ trả về mã offline giá 0đ
    r_bud = asyncio.run(eng.chat("u_bud", "tầm 300k mua cho bé loại nào?", dry_run=True))
    assert "DT-YK70HQ" not in r_bud["reply"]
    assert not re.search(r"(?<!\d)0đ", r_bud["reply"])
    assert "293.000đ" in r_bud["reply"] or "41.000đ" in r_bud["reply"]

    # 2. Bộ đếm danh mục chỉ đếm 6 SKU online (không gộp 2 SKU offline)
    r_cat = asyncio.run(eng.chat("u_cat", "shop có tổng bao nhiêu sản phẩm?", dry_run=True))
    assert "6 SKU" in r_cat["reply"]

    # 3. Hỏi mã / đặt mua mã offline -> chặn mở phiên đặt đơn online, không báo 0đ, báo CTKM offline & gợi ý mẫu online
    for msg in ("DT-YK70HQ giá bao nhiêu?", "đặt mua DT- YK70HQ", "cho xem hộp quà yến chưng cho trẻ em"):
        r_off = asyncio.run(eng.chat("u_off", msg, dry_run=True))
        assert r_off["intent"] == "product_offline_only"
        assert r_off["order_active"] is False
        assert not re.search(r"(?<!\d)0đ", r_off["reply"])
        assert "offline" in r_off["reply"].lower()
        assert "Mua 5 tặng 1" in r_off["reply"]
        assert any(c["sku"] in {"DT-YK70L6", "DT-YK70C"} for c in r_off["cards"])

    r_cyh4 = asyncio.run(eng.chat("u_off2", "đặt 1 hộp CYH4", dry_run=True))
    assert r_cyh4["intent"] == "product_offline_only"
    assert r_cyh4["order_active"] is False
    assert any(c["sku"] == "HCYTT" for c in r_cyh4["cards"])

    # 4. Hỏi bản Premium online vẫn khớp đúng HCYTT (660.000đ), không bị cướp sang CYH4 offline
    r_prem = asyncio.run(eng.chat("u_prem", "Hộp chè yến cao cấp Premium giá bao nhiêu?", dry_run=True))
    assert r_prem["intent"] != "product_offline_only"
    assert "660.000đ" in r_prem["reply"]

    # 5. Đổi trạng thái DT-YK70HQ sang online + điền giá -> đặt mua & báo giá online ngay lập tức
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
    r_now = asyncio.run(eng.chat("u_now", "DT-YK70HQ giá bao nhiêu?", dry_run=True))
    assert r_now["intent"] != "product_offline_only"
    assert "325.000đ" in r_now["reply"]

    # API reject invalid sales_channel
    bad = client.post(
        "/api/products",
        json={"sku": "BAD-CH", "name": "Test", "retail_price": 10000, "sales_channel": "mars"},
    )
    assert bad.status_code == 400


def test_sku_promos_cart_calculation_query_and_policy_sync_preservation(isolated_env):
    client, db, eng = isolated_env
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

    # Đồng bộ phí ship từ PUT /api/policies KHÔNG được làm mất sku_promos đã lưu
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

    # Tính giỏ 7 hũ KN-YDP70 -> 287.000đ + tặng 1 hũ cùng loại
    r_cart1 = asyncio.run(eng.chat("u_c1", "tính giúp 7 hũ KN-YDP70", dry_run=True))
    assert "287.000đ" in r_cart1["reply"]
    assert "tặng 1 hũ cùng loại" in r_cart1["reply"]

    # Tính giỏ 5 hũ KN-YDP70 -> gợi ý rõ số lượng còn thiếu (lấy thêm 2 hũ)
    r_cart_hint = asyncio.run(eng.chat("u_c1h", "tính giúp 5 hũ KN-YDP70", dry_run=True))
    assert "205.000đ" in r_cart_hint["reply"]
    assert "lấy thêm 2 hũ" in r_cart_hint["reply"]

    # Tính giỏ 2 hộp TM4V -> 476.000đ + tặng 4 gói cùng loại (không nhân nhầm thành hộp)
    r_cart2 = asyncio.run(eng.chat("u_c2", "tính giúp 2 hộp TM4V", dry_run=True))
    assert "476.000đ" in r_cart2["reply"]
    assert "tặng 4 gói cùng loại" in r_cart2["reply"]

    # Hỏi CTKM sản phẩm cụ thể
    r_p1 = asyncio.run(eng.chat("u_p1", "Yến tươi thố 800g có khuyến mãi gì không?", dry_run=True))
    assert r_p1["intent"] == "promo_policy"
    assert "Mua 3 tặng 1" in r_p1["reply"]

    # Hỏi CTKM chung của shop
    r_all = asyncio.run(eng.chat("u_all", "shop đang có khuyến mãi gì?", dry_run=True))
    assert r_all["intent"] == "promo_policy"
    assert "Mua 7 tặng 1" in r_all["reply"]
    assert "Mua 1 hộp tặng 2 gói" in r_all["reply"]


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
