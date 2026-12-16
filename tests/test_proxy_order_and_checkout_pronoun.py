"""Hồi quy đặt hộ/mua biếu (không lây giới tính người nhận) và làm mềm "Anh/chị" nối tiếp."""

from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

import app.config as cfg
import app.engine as engine_mod
import app.main as main_mod
from app.database import Database
from app.engine import ChatEngine
from app.pronoun import detect_pronoun_from_text, detect_proxy_order_signal


def _seed_products(db: Database) -> None:
    items = [
        {
            "sku": "SP-01",
            "name": "Yến chưng tươi SP-01 hũ 70ml",
            "category": "Yến chưng tươi",
            "brand": "DTNest",
            "retail_price": 120000,
            "retail_price_no_vat": 109091,
            "unit": "hũ",
            "active": 1,
        },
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
    ]
    for p in items:
        db.upsert_product(p)


@pytest.fixture
def proxy_client(tmp_path, monkeypatch):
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
        json.dumps(cfg.normalize_promotions_payload({}), ensure_ascii=False),
        encoding="utf-8",
    )
    (data_dir / "policies.json").write_text(
        json.dumps(cfg.normalize_policies_payload({}), ensure_ascii=False),
        encoding="utf-8",
    )
    monkeypatch.setattr(cfg, "DATA_DIR", data_dir)
    monkeypatch.setattr(cfg, "PROMPTS_DIR", data_dir / "prompts")

    db = Database(db_path=tmp_path / "proxy_order.db")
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


def test_third_person_recipient_phrases_do_not_hijack_buyer_pronoun():
    for phrase in (
        "Ship cho chú Hùng ở Nha Trang",
        "Giao cho chị Lan sđt 0912345678",
        "Đặt hộ bác mình 2 hộp",
        "Mua tặng cô ruột",
    ):
        assert detect_pronoun_from_text(phrase) == "", f"Nhầm giới tính cho '{phrase}'"

    assert detect_pronoun_from_text("Ship cho chị nhé") == "chị"
    assert detect_pronoun_from_text("Giao cho anh ở Nha Trang") == "anh"
    # Lỗi thực tế Zalo: "Cho anh vài sp...", "Anh quan tâm...", "Gửi cho anh vài mẫu..." không được bị nuốt nhầm.
    assert detect_pronoun_from_text("Cho anh vài sp nổi bật bên e nha") == "anh"
    assert detect_pronoun_from_text("Anh quan tâm chè yến , e tư vấn thêm") == "anh"
    assert detect_pronoun_from_text("Cho chị bảng giá yến chưng nhé") == "chị"
    assert detect_pronoun_from_text("Gửi cho anh vài mẫu bán chạy") == "anh"
    assert detect_pronoun_from_text("Tổng đơn của anh bao nhiêu e") == "anh"
    assert detect_pronoun_from_text("Chị cảm ơn em nhiều") == "chị"
    assert detect_pronoun_from_text("cho anh vai sp noi bat") == "anh"
    assert detect_pronoun_from_text("anh quan tam che yen") == "anh"

    assert detect_proxy_order_signal("Mình muốn mua yến biếu mẹ") is True
    assert detect_proxy_order_signal("Ship cho chị nhé") is False


def test_proxy_gift_order_does_not_adopt_recipient_gender_or_region(proxy_client):
    client, db = proxy_client
    uid = "proxy_gift_buyer"

    r_intro = _chat(client, uid, "Mình ở Sài Gòn, muốn mua yến biếu mẹ")
    assert r_intro["customer_region"] == "nam", r_intro
    assert r_intro["customer_pronoun"] == "anh/chị", r_intro

    r_start = _chat(client, uid, "đặt 1 hũ yến chưng tươi")
    assert r_start["order_active"] is True, r_start
    assert _state(db, uid).get("is_proxy_order") is True

    r_name = _chat(client, uid, "Nguyễn Thị Lan")
    assert r_name["customer_pronoun"] != "chị", r_name
    assert r_name["customer_region"] == "nam", r_name
    _chat(client, uid, "0912345678")
    _chat(client, uid, "15 Cầu Giấy, Hà Nội")

    session = db.get_session(uid)
    assert session["customer_pronoun"] != "chị"
    assert session["customer_region"] == "nam"

    r_confirm = _chat(client, uid, "Xác nhận")
    assert r_confirm["order_saved"] is not None, r_confirm
    assert r_confirm["customer_pronoun"] != "chị"
    assert "cho người nhận (Nguyễn Thị Lan)" in r_confirm["reply"], r_confirm["reply"]


def test_formal_toi_proxy_order_keeps_quy_khach_despite_female_recipient_name(
    proxy_client,
):
    client, db = proxy_client
    uid = "proxy_formal_toi"

    r_open = _chat(client, uid, "Tôi muốn đặt 1 hộp SP-01 tặng mẹ")
    assert r_open["customer_pronoun"] == "quý khách", r_open
    assert _state(db, uid).get("is_proxy_order") is True

    r_name = _chat(client, uid, "Nguyễn Thị Lan")
    assert r_name["customer_pronoun"] == "quý khách", r_name
    assert db.get_session(uid)["customer_pronoun"] == "quý khách"
    # Người mua tự đính chính xưng hô giữa đơn đặt hộ vẫn phải được tôn trọng.
    r_override = _chat(client, uid, "Gọi anh nhé, sđt mẹ là 0912345678")
    assert r_override["customer_pronoun"] == "anh", r_override


def test_cross_turn_checkout_softens_consecutive_anh_chi_to_minh(proxy_client):
    client, db = proxy_client
    uid = "soften_checkout"

    r_open = _chat(client, uid, "đặt 2 hũ yến chưng tươi")
    assert r_open["order_active"] is True, r_open
    assert "Anh/chị cho em xin họ tên người nhận" in r_open["reply"], r_open["reply"]

    r_name = _chat(client, uid, "Nguyễn Gia Huy")
    assert _state(db, uid)["step"] == "phone"
    assert "Mình cho em xin số điện thoại" in r_name["reply"], r_name["reply"]
    assert "Anh/chị cho em xin số điện thoại" not in r_name["reply"]

    r_phone = _chat(client, uid, "0912345678")
    assert _state(db, uid)["step"] == "address"
    assert "Mình gửi giúp em địa chỉ" in r_phone["reply"], r_phone["reply"]

    r_skip = _chat(client, uid, "không có số nhà")
    assert _state(db, uid)["step"] == "address"
    assert "Mình" in r_skip["reply"], r_skip["reply"]

    r_ward = _chat(client, uid, "xã Diên An")
    assert _state(db, uid)["step"] == "address"
    assert "Mình" in r_ward["reply"], r_ward["reply"]

    r_city = _chat(client, uid, "Khánh Hòa")
    assert _state(db, uid)["step"] == "confirm", r_city["reply"]
    assert "anh/chị" in r_city["reply"], r_city["reply"]
    assert "Mình nhắn 'Xác nhận'" in r_city["reply"], r_city["reply"]
