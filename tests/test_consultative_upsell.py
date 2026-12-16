"""Hồi quy upsell tư vấn: toán giá trị ưu đãi, 1 chạm nhận, từ chối an toàn, confirm an toàn, giỏ pending."""

from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

import app.config as cfg
import app.engine as engine_mod
import app.main as main_mod
from app.database import Database
from app.engine import ChatEngine
from app.pricing import build_sku_upsell_offer


def _seed_products(db: Database) -> None:
    for p in (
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
            "sku": "YT-70",
            "name": "Yến chưng tươi DTNest hũ 70ml",
            "category": "Yến chưng tươi",
            "brand": "DTNest",
            "retail_price": 120000,
            "retail_price_no_vat": 109091,
            "unit": "hũ",
            "active": 1,
        },
    ):
        db.upsert_product(p)


def _promotions() -> dict:
    return cfg.normalize_promotions_payload(
        {
            "sku_promos": [
                {
                    "id": "rt100_buy6_get1",
                    "enabled": True,
                    "skus": ["DT-RT100"],
                    "buy_qty": 6,
                    "free_qty": 1,
                },
                {
                    "id": "yt70_buy7_get1",
                    "enabled": True,
                    "skus": ["YT-70"],
                    "buy_qty": 7,
                    "free_qty": 1,
                },
            ]
        }
    )


@pytest.fixture
def upsell_client(tmp_path, monkeypatch):
    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    (data_dir / "bot_identity.json").write_text(
        json.dumps(
            {"brand_name": "DT Food", "hotline": "0833 83 11 83", "greeting_text": ""},
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    (data_dir / "company_profile.json").write_text("{}", encoding="utf-8")
    (data_dir / "promotions.json").write_text(
        json.dumps(_promotions(), ensure_ascii=False), encoding="utf-8"
    )
    (data_dir / "policies.json").write_text(
        json.dumps(cfg.normalize_policies_payload({}), ensure_ascii=False),
        encoding="utf-8",
    )
    monkeypatch.setattr(cfg, "DATA_DIR", data_dir)
    monkeypatch.setattr(cfg, "PROMPTS_DIR", data_dir / "prompts")

    db = Database(db_path=tmp_path / "consultative_upsell.db")
    _seed_products(db)
    monkeypatch.setattr(main_mod, "db", db)
    monkeypatch.setattr(main_mod, "engine", ChatEngine(db))
    monkeypatch.setattr(cfg.settings, "admin_password", "")
    monkeypatch.setattr(cfg.settings, "meta_app_secret", "")

    async def fake_llm(user_text: str, *args, **kwargs):
        draft = args[2] if len(args) >= 3 else "[LLM]"
        return draft, "offline_hybrid"

    monkeypatch.setattr(engine_mod, "generate_llm_reply", fake_llm)

    client = TestClient(main_mod.app)
    try:
        yield client, db
    finally:
        client.close()


def _chat(client: TestClient, user_id: str, message: str) -> dict:
    res = client.post(
        "/api/chat",
        json={"user_id": user_id, "message": message, "channel": "web", "dry_run": False},
    )
    assert res.status_code == 200, res.text
    return res.json()


def _state(db: Database, user_id: str) -> dict:
    return db.get_session(user_id)["order_state"]


def test_upsell_value_math_tier1_and_next_tier_and_far_threshold():
    promos = _promotions()
    rong_nho = {
        "sku": "DT-RT100",
        "name": "Okinawa - Rong nho tách nước (Gói zip 100g)",
        "retail_price": 77000,
    }

    o5 = build_sku_upsell_offer(rong_nho, 5, promos)
    assert o5 is not None
    assert o5["is_hot"] is True
    assert o5["is_next_tier"] is False
    assert o5["need"] == 1
    assert o5["extra_cost"] == 77000
    assert o5["target_subtotal"] == 462000
    assert o5["gift_value"] == 77000
    assert o5["total_received"] == 7
    assert o5["effective_unit_price"] == 66000

    o11 = build_sku_upsell_offer(rong_nho, 11, promos)
    assert o11 is not None
    assert o11["is_next_tier"] is True
    assert o11["need"] == 1
    assert o11["target_qty"] == 12
    assert o11["target_earned_gifts"] == 2
    assert o11["total_received"] == 14
    assert o11["effective_unit_price"] == 66000
    assert o11["is_hot"] is True

    assert build_sku_upsell_offer(rong_nho, 6, promos) is None

    yen = {
        "sku": "YT-70",
        "name": "Yến chưng tươi DTNest hũ 70ml",
        "retail_price": 120000,
    }
    o1 = build_sku_upsell_offer(yen, 1, promos)
    assert o1 is not None
    assert o1["need"] == 6
    assert o1["is_hot"] is False


def test_mid_order_side_question_upsell_and_one_tap_accept(upsell_client):
    client, db = upsell_client
    uid = "upsell_tap"

    _chat(client, uid, "cho anh đặt 5 gói rong nho")
    r_total = _chat(client, uid, "tổng của anh bao nhiêu anh được nhận ưu đãi gì kh")
    assert "462.000" in r_total["reply"], r_total["reply"]
    assert "66.000" in r_total["reply"], r_total["reply"]
    assert "7 gói" in r_total["reply"], r_total["reply"]

    r_ok = _chat(client, uid, "ok em")
    state = _state(db, uid)
    assert state["quantity"] == 6, r_ok["reply"]
    assert state["step"] == "name", r_ok["reply"]
    assert "462.000đ" in r_ok["reply"], r_ok["reply"]
    assert "tặng 1 gói" in r_ok["reply"].lower(), r_ok["reply"]

    uid2 = "upsell_relative"
    _chat(client, uid2, "cho anh đặt 5 gói rong nho")
    r_rel = _chat(client, uid2, "thêm 1 gói")
    state2 = _state(db, uid2)
    assert state2["quantity"] == 6, r_rel["reply"]
    assert state2["quantity"] != 1


def test_upsell_decline_does_not_cancel_order_and_stops_nagging(upsell_client):
    client, db = upsell_client
    uid = "upsell_decline"

    r_open = _chat(client, uid, "cho anh đặt 5 gói rong nho")
    assert r_open["order_active"] is True
    assert _state(db, uid).get("pending_upsell")

    r_decline = _chat(client, uid, "thôi giữ 5 gói thôi không cần thêm")
    state = _state(db, uid)
    assert r_decline["order_active"] is True, r_decline["reply"]
    assert state.get("active") is True, r_decline["reply"]
    assert state["quantity"] == 5, r_decline["reply"]
    assert state.get("upsell_declined") is True, r_decline["reply"]
    assert not state.get("pending_upsell"), r_decline["reply"]

    # Hỏi lại tổng sau khi đã từ chối cũng không mời lại ưu đãi nữa
    r_recheck = _chat(client, uid, "tổng của anh bao nhiêu")
    assert "lấy thêm 1" not in r_recheck["reply"].lower(), r_recheck["reply"]
    assert "462.000" not in r_recheck["reply"], r_recheck["reply"]

    _chat(client, uid, "Trần Văn Nam")
    _chat(client, uid, "0912345678")
    r_confirm = _chat(client, uid, "12 Lê Lợi, P. Vĩnh Phước, Nha Trang")
    assert _state(db, uid)["step"] == "confirm", r_confirm["reply"]
    assert "462.000" not in r_confirm["reply"], r_confirm["reply"]
    assert "lên 6" not in r_confirm["reply"], r_confirm["reply"]


def test_confirm_step_upsell_distinguishes_upgrade_vs_confirm(upsell_client):
    client, db = upsell_client

    uid_up = "upsell_confirm_up"
    _chat(client, uid_up, "cho anh đặt 5 gói rong nho")
    _chat(client, uid_up, "Trần Văn Nam")
    _chat(client, uid_up, "0912345678")
    r_confirm = _chat(client, uid_up, "12 Lê Lợi, P. Vĩnh Phước, Nha Trang")
    assert _state(db, uid_up)["step"] == "confirm", r_confirm["reply"]
    assert "462.000" in r_confirm["reply"], r_confirm["reply"]

    r_up = _chat(client, uid_up, "lên 6 gói")
    state_up = _state(db, uid_up)
    assert state_up["quantity"] == 6, r_up["reply"]
    assert state_up["step"] == "confirm", r_up["reply"]
    assert "462.000đ" in r_up["reply"], r_up["reply"]
    assert "tặng 1 gói" in r_up["reply"].lower(), r_up["reply"]

    uid_ok = "upsell_confirm_ok"
    _chat(client, uid_ok, "cho anh đặt 5 gói rong nho")
    _chat(client, uid_ok, "Trần Văn Nam")
    _chat(client, uid_ok, "0912345678")
    _chat(client, uid_ok, "12 Lê Lợi, P. Vĩnh Phước, Nha Trang")
    r_ok = _chat(client, uid_ok, "Xác nhận")
    saved = r_ok["order_saved"]
    assert saved is not None, r_ok["reply"]
    assert int(saved["quantity"]) == 5
    assert int(saved["total_price"]) == 385000


def test_cart_quote_upsell_and_one_tap_upgrade_before_checkout(upsell_client):
    client, db = upsell_client
    uid = "upsell_cart"

    r_cart = _chat(client, uid, "tính giúp anh 5 gói rong nho")
    assert "462.000" in r_cart["reply"], r_cart["reply"]
    assert "66.000" in r_cart["reply"], r_cart["reply"]
    assert "lên luôn 6 gói" in r_cart["reply"], r_cart["reply"]

    r_up = _chat(client, uid, "lên luôn")
    assert r_up["order_active"] is False, r_up["reply"]
    assert "462.000đ" in r_up["reply"], r_up["reply"]
    assert "tặng 1 gói" in r_up["reply"].lower(), r_up["reply"]
    state = _state(db, uid)
    assert state["pending_cart"][0]["qty"] == 6, r_up["reply"]

    # Tầng nối tiếp (11 -> 12 gói): hiển thị cả quà hiện tại lẫn lời mời mốc tiếp theo
    r_next = _chat(client, "upsell_cart_11", "tính giúp anh 11 gói rong nho")
    assert "tặng 1 gói" in r_next["reply"].lower(), r_next["reply"]
    assert "12 gói" in r_next["reply"], r_next["reply"]
    assert "14 gói" in r_next["reply"], r_next["reply"]
