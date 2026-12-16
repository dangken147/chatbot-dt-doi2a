"""Hồi quy Luồng 2: làm rõ SKU khi hỏi tổng tiền theo số lượng & trả lời ưu đãi %/tặng quà không bật đặt đơn."""

from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

import app.config as cfg
import app.engine as engine_mod
import app.main as main_mod
from app.database import Database
from app.engine import ChatEngine


def _seed_catalog(db: Database) -> None:
    products = [
        {
            "sku": "DT-RT100",
            "name": "Okinawa - Rong nho tách nước (Gói zip 100g)",
            "category": "Rong nho tách nước Okinawa",
            "brand": "Okinawa",
            "retail_price": 77000,
            "retail_price_no_vat": 70000,
            "unit": "gói",
            "active": 1,
        },
        {
            "sku": "DT-RH100",
            "name": "Okinawa - Rong nho tách nước 100gr (Hộp 5 gói)",
            "category": "Rong nho tách nước Okinawa",
            "brand": "Okinawa",
            "retail_price": 94000,
            "retail_price_no_vat": 85455,
            "unit": "hộp",
            "active": 1,
        },
        {
            "sku": "DT-RH240",
            "name": "Okinawa - Rong nho tách nước 240gr (Hộp 12 gói)",
            "category": "Rong nho tách nước Okinawa",
            "brand": "Okinawa",
            "retail_price": 209000,
            "retail_price_no_vat": 190000,
            "unit": "hộp",
            "active": 1,
        },
        {
            "sku": "KN-YDP70",
            "name": "KhaNest - Yến chưng đường phèn 70ml",
            "category": "Yến chưng đường phèn",
            "brand": "KhaNest",
            "retail_price": 41000,
            "retail_price_no_vat": 37273,
            "unit": "hũ",
            "active": 1,
        },
        {
            "sku": "KN-YDP70HQ",
            "name": "KhaNest - Hộp quà yến chưng đường phèn (6 hũ)",
            "category": "Hộp quà yến chưng cao cấp",
            "brand": "KhaNest",
            "retail_price": 264000,
            "retail_price_no_vat": 240000,
            "unit": "hộp",
            "active": 1,
        },
    ]
    for p in products:
        db.upsert_product(p)


@pytest.fixture
def luong2_client(tmp_path, monkeypatch):
    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    (data_dir / "bot_identity.json").write_text(
        json.dumps(
            {
                "brand_name": "DT Food — DT Group",
                "hotline": "0833 83 11 83",
                "greeting_text": "",
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    (data_dir / "company_profile.json").write_text("{}", encoding="utf-8")
    (data_dir / "promotions.json").write_text(
        json.dumps(
            cfg.normalize_promotions_payload(
                {
                    "sku_promos": [
                        {
                            "id": "ctkm_mua6_tang1_rong_nho",
                            "title": "Rong nho tách nước Okinawa — Mua 6 tặng 1 cùng mã",
                            "enabled": True,
                            "skus": ["DT-RT100", "DT-RH100", "DT-RH240"],
                            "buy_qty": 6,
                            "free_qty": 1,
                            "gift_type": "same_sku",
                            "gift_unit": "",
                            "gift_label": "1 sản phẩm cùng mã hàng",
                        },
                        {
                            "id": "ctkm_mua5_tang1_hop_qua",
                            "title": "Hộp quà yến 6 hũ — Mua 5 tặng 1 cùng mã",
                            "enabled": True,
                            "skus": ["KN-YDP70HQ"],
                            "buy_qty": 5,
                            "free_qty": 1,
                            "gift_type": "same_sku",
                            "gift_unit": "",
                            "gift_label": "1 sản phẩm cùng mã hàng",
                        },
                    ]
                }
            ),
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(cfg, "DATA_DIR", data_dir)

    db = Database(db_path=tmp_path / "luong2.db")
    _seed_catalog(db)
    monkeypatch.setattr(main_mod, "db", db)
    monkeypatch.setattr(main_mod, "engine", ChatEngine(db))
    monkeypatch.setattr(cfg.settings, "admin_password", "")
    monkeypatch.setattr(cfg.settings, "meta_app_secret", "")

    llm_calls: list[str] = []

    async def fake_llm(user_text: str, *args, **kwargs):
        llm_calls.append(user_text)
        return "[LLM_FALLBACK]", "live_llm_fallback"

    monkeypatch.setattr(engine_mod, "generate_llm_reply", fake_llm)

    client = TestClient(main_mod.app)
    try:
        yield client, data_dir, llm_calls
    finally:
        client.close()


def test_ambiguous_qty_price_query_filters_unit_clarifies_and_calculates_on_turn_2(luong2_client):
    client, _, llm_calls = luong2_client

    # Lượt 1: hỏi tổng tiền 3 hộp rong nho nhưng chưa chọn 100gr hay 240gr
    r1 = client.post(
        "/api/chat",
        json={
            "user_id": "u_ambig_3hop",
            "message": "Mua 3 hộp rong nho  thì tổng cộng bao nhiêu tiền?",
            "dry_run": False,
        },
    ).json()
    assert r1["mode_used"] == "deterministic_pricing"
    assert r1["order_active"] is False
    assert "94.000đ" in r1["reply"]
    assert "209.000đ" in r1["reply"]
    assert "Gói zip 100g" not in r1["reply"]
    assert "3 hộp" in r1["reply"]
    assert llm_calls == []

    # Lượt 2: khách chọn quy cách 240g -> tính thẳng tổng 3 hộp = 627.000đ
    r2 = client.post(
        "/api/chat",
        json={
            "user_id": "u_ambig_3hop",
            "message": "240g",
            "dry_run": False,
        },
    ).json()
    assert r2["intent"] == "hard_pricing_cart"
    assert r2["mode_used"] == "deterministic_pricing"
    assert r2["order_active"] is False
    assert "627.000đ" in r2["reply"]
    assert "lấy thêm 3 hộp" in r2["reply"]
    assert llm_calls == []


def test_unambiguous_unit_or_size_qty_price_query_calculates_directly(luong2_client):
    client, _, llm_calls = luong2_client

    r_goi = client.post(
        "/api/chat",
        json={
            "user_id": "u_3goi",
            "message": "Mua 3 gói rong nho thì tổng cộng bao nhiêu tiền?",
            "dry_run": True,
        },
    ).json()
    assert r_goi["intent"] == "hard_pricing_cart"
    assert r_goi["mode_used"] == "deterministic_pricing"
    assert "231.000đ" in r_goi["reply"]

    r_240 = client.post(
        "/api/chat",
        json={
            "user_id": "u_3hop_240",
            "message": "Mua 3 hộp rong nho 240g thì bao nhiêu tiền?",
            "dry_run": True,
        },
    ).json()
    assert r_240["intent"] == "hard_pricing_cart"
    assert r_240["mode_used"] == "deterministic_pricing"
    assert "627.000đ" in r_240["reply"]
    assert llm_calls == []


def test_qty_percent_discount_and_gift_inquiry_answers_truthfully_without_order_flow(luong2_client):
    client, _, llm_calls = luong2_client

    r1 = client.post(
        "/api/chat",
        json={
            "user_id": "u_promo_5hop",
            "message": "Mình mua 5 hộp rong nho tách nước thì được giảm bao nhiêu phần trăm? Mua bao nhiêu mới được tặng quà",
            "dry_run": True,
        },
    ).json()
    low1 = r1["reply"].lower()
    assert r1["intent"] == "promo_policy"
    assert r1["mode_used"] == "deterministic_guardrail"
    assert r1["order_active"] is False
    assert "chưa áp dụng giảm theo phần trăm" in low1
    assert "mua 6 tặng 1" in low1
    assert "thêm 1 hộp" in low1
    assert "Gói zip 100g" not in r1["reply"]
    assert "Hộp quà yến" not in r1["reply"]
    assert "họ tên" not in low1
    assert llm_calls == []

    # Có chữ "đặt" nhưng là câu hỏi giảm giá -> không được bật order_flow
    r2 = client.post(
        "/api/chat",
        json={
            "user_id": "u_promo_dat",
            "message": "Mình muốn đặt 5 hộp rong nho có được giảm giá không?",
            "dry_run": True,
        },
    ).json()
    assert r2["intent"] == "promo_policy"
    assert r2["order_active"] is False
    assert "họ tên" not in r2["reply"].lower()


def test_promo_inquiry_with_no_configured_promo_reports_truthfully_with_hotline(luong2_client):
    client, data_dir, llm_calls = luong2_client
    (data_dir / "promotions.json").write_text(
        json.dumps(cfg.normalize_promotions_payload({"sku_promos": []}), ensure_ascii=False),
        encoding="utf-8",
    )

    r = client.post(
        "/api/chat",
        json={
            "user_id": "u_no_promo",
            "message": "Mình mua 5 hộp rong nho tách nước thì được giảm bao nhiêu phần trăm? Mua bao nhiêu mới được tặng quà",
            "dry_run": True,
        },
    ).json()
    low = r["reply"].lower()
    assert r["intent"] == "promo_policy"
    assert r["order_active"] is False
    assert "chưa có dữ liệu" in low
    assert "0833 83 11 83" in r["reply"]
    assert "họ tên" not in low
    assert llm_calls == []


def test_guards_preserved_for_birdnest_percent_dosage_and_wholesale(luong2_client):
    client, _, _ = luong2_client

    r_pct_yen = client.post(
        "/api/chat",
        json={
            "user_id": "u_pct_yen",
            "message": "yến chưng đường phèn bao nhiêu phần trăm yến?",
            "dry_run": True,
        },
    ).json()
    assert r_pct_yen["intent"] != "promo_policy"

    r_dosage = client.post(
        "/api/chat",
        json={
            "user_id": "u_dosage",
            "message": "uống 2 hũ yến 1 ngày được không",
            "dry_run": True,
        },
    ).json()
    assert r_dosage["intent"] != "hard_pricing_cart"
    assert r_dosage["order_active"] is False

    r_wholesale = client.post(
        "/api/chat",
        json={
            "user_id": "u_wholesale",
            "message": "mua sỉ chiết khấu bao nhiêu phần trăm?",
            "dry_run": True,
        },
    ).json()
    assert r_wholesale["intent"] == "handoff"
