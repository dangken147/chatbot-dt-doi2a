"""Hồi quy tối ưu UX luồng chốt đơn: địa chỉ tiệm tiến, sửa nhanh tại bước xác nhận,
chống nhập nhằng thương hiệu và cứu đổi sản phẩm tại bước nhập tên."""

from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

import app.config as cfg
import app.engine as engine_mod
import app.main as main_mod
from app.database import Database
from app.engine import ChatEngine


def _seed_products(db: Database) -> None:
    items = [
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
            "sku": "YT-70",
            "name": "Yến chưng tươi DTNest hũ 70ml",
            "category": "Yến chưng tươi",
            "brand": "DTNest",
            "retail_price": 120000,
            "retail_price_no_vat": 109091,
            "unit": "hũ",
            "active": 1,
        },
    ]
    for p in items:
        db.upsert_product(p)


@pytest.fixture
def ux_client(tmp_path, monkeypatch):
    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    (data_dir / "bot_identity.json").write_text(
        json.dumps(
            {"brand_name": "DT Food — DT Group", "hotline": "0833 83 11 83", "greeting_text": ""},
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

    db = Database(db_path=tmp_path / "checkout_ux.db")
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


def _start_confirm_order(client: TestClient, db: Database, uid: str) -> dict:
    """Vào thẳng bước confirm với đủ 4 trường nhận hàng."""
    r1 = _chat(client, uid, "đặt 2 hũ yến chưng tươi")
    assert r1["order_active"] is True
    assert _state(db, uid)["product_sku"] == "YT-70"
    r2 = _chat(
        client,
        uid,
        "Họ tên: Nguyễn Văn A, sdt 0987654321, địa chỉ 12 Lê Lợi Nha Trang",
    )
    state = _state(db, uid)
    assert state["step"] == "confirm", r2["reply"]
    return r2


def _start_address_order(client: TestClient, db: Database, uid: str) -> None:
    """Vào bước address với sản phẩm + tên + SĐT đã có."""
    r1 = _chat(client, uid, "đặt 2 hũ yến chưng tươi")
    assert r1["order_active"] is True
    assert _state(db, uid)["product_sku"] == "YT-70"
    _chat(client, uid, "Nguyễn Văn A")
    _chat(client, uid, "0987654321")
    assert _state(db, uid)["step"] == "address"


def test_address_one_shot_complete_passes_verbatim(ux_client):
    client, db = ux_client

    _start_address_order(client, db, "ux_addr_full")
    r = _chat(
        client, "ux_addr_full", "335 Ngô Đến, Vĩnh Phước, Nha Trang, Khánh Hòa"
    )
    state = _state(db, "ux_addr_full")
    assert state["step"] == "confirm", r["reply"]
    assert state["address"] == "335 Ngô Đến, Vĩnh Phước, Nha Trang, Khánh Hòa"

    uid = "ux_addr_nocomma"
    _start_address_order(client, db, uid)
    r2 = _chat(client, uid, "12 Lê Lợi Nha Trang")
    state = _state(db, uid)
    assert state["step"] == "confirm", r2["reply"]
    assert state["address"] == "12 Lê Lợi Nha Trang"


def test_address_city_only_retains_city_and_prompts_missing(ux_client):
    client, db = ux_client
    uid = "ux_addr_city"
    _chat(client, uid, "đặt 2 hũ yến chưng tươi")
    _chat(client, uid, "Nguyễn Văn A")
    _chat(client, uid, "0987654321")

    r_bad = _chat(client, uid, "123")
    state = _state(db, uid)
    assert state["step"] == "address"
    assert not state.get("address")
    assert "chưa đủ thông tin" in r_bad["reply"].lower()

    r_city = _chat(client, uid, "Nha Trang")
    state = _state(db, uid)
    assert state["step"] == "address"
    assert not state.get("address")
    assert state["address_parts"]["city"] == "Nha Trang"
    assert "Nha Trang" in r_city["reply"]
    assert "phường" in r_city["reply"].lower() or "số nhà" in r_city["reply"].lower()

    r_merge = _chat(client, uid, "335 Ngô Đến, P. Vĩnh Phước")
    state = _state(db, uid)
    assert state["step"] == "confirm", r_merge["reply"]
    assert "Nha Trang" in state["address"]
    assert "Vĩnh Phước" in state["address"]


def test_address_skip_house_number_and_progressive_ward_city(ux_client):
    client, db = ux_client
    uid = "ux_addr_skip"
    _chat(client, uid, "đặt 2 hũ yến chưng tươi")
    _chat(client, uid, "Nguyễn Văn A")
    _chat(client, uid, "0987654321")

    r_skip = _chat(client, uid, "không có số nhà")
    state = _state(db, uid)
    assert state["step"] == "address"
    assert state["address_parts"]["detail_skipped"] is True
    assert "hủy" not in r_skip["reply"].lower()

    r_ward = _chat(client, uid, "xã Diên An")
    state = _state(db, uid)
    assert state["step"] == "address"
    assert state["address_parts"]["ward"] == "xã Diên An"
    assert "tỉnh/thành" in r_ward["reply"].lower()

    r_city = _chat(client, uid, "Khánh Hòa")
    state = _state(db, uid)
    assert state["step"] == "confirm", r_city["reply"]
    assert state["address"] == "xã Diên An, Khánh Hòa"

    # "bỏ qua" tại bước địa chỉ không được coi là hủy đơn.
    uid2 = "ux_addr_boqua"
    _chat(client, uid2, "đặt 2 hũ yến chưng tươi")
    _chat(client, uid2, "Nguyễn Văn A")
    _chat(client, uid2, "0987654321")
    r_bo = _chat(client, uid2, "bỏ qua")
    state2 = _state(db, uid2)
    assert state2["step"] == "address"
    assert state2.get("active") is not False
    assert "hủy" not in r_bo["reply"].lower()
    assert state2["address_parts"]["detail_skipped"] is True


def test_address_one_shot_skip_house_number(ux_client):
    client, db = ux_client
    uid = "ux_addr_skip_oneshot"
    _chat(client, uid, "đặt 2 hũ yến chưng tươi")
    _chat(client, uid, "Nguyễn Văn A")
    _chat(client, uid, "0987654321")

    r = _chat(client, uid, "không có số nhà, xã Diên An, Khánh Hòa")
    state = _state(db, uid)
    assert state["step"] == "confirm", r["reply"]
    assert state["address"] == "xã Diên An, Khánh Hòa"


def test_address_escape_hatch_prevents_infinite_loop(ux_client):
    client, db = ux_client
    uid = "ux_addr_escape"
    _chat(client, uid, "đặt 2 hũ yến chưng tươi")
    _chat(client, uid, "Nguyễn Văn A")
    _chat(client, uid, "0987654321")

    r = _chat(client, uid, "tới đó gọi shipper chỉ đường")
    state = _state(db, uid)
    assert state["step"] == "confirm", r["reply"]
    assert state["address"]

    uid2 = "ux_addr_cap"
    _chat(client, uid2, "đặt 2 hũ yến chưng tươi")
    _chat(client, uid2, "Nguyễn Văn A")
    _chat(client, uid2, "0987654321")
    _chat(client, uid2, "123")
    r2 = _chat(client, uid2, "456")
    assert _state(db, uid2)["step"] == "address"
    r3 = _chat(client, uid2, "số 5 hẻm 7")
    state2 = _state(db, uid2)
    assert state2["step"] == "confirm", (r2["reply"], r3["reply"])
    assert state2["address"]


def test_confirm_quick_edits_phone_qty_address_name(ux_client):
    client, db = ux_client
    uid = "ux_confirm_edit"
    _start_confirm_order(client, db, uid)

    # Không được chốt đơn khi khách phủ nhận / báo sai.
    r_neg = _chat(client, uid, "không xác nhận")
    assert r_neg["order_saved"] is None
    r_sai = _chat(client, uid, "sai rồi")
    assert r_sai["order_saved"] is None
    assert _state(db, uid)["step"] == "confirm"
    # Yêu cầu sửa chung chung không nêu "số lượng" phải giữ nguyên bước confirm, không nhảy vào quantity.
    r_gen = _chat(client, uid, "tôi muốn sửa")
    assert r_gen["order_saved"] is None
    assert _state(db, uid)["step"] == "confirm"

    r_qty = _chat(client, uid, "đổi thành 3 hộp")
    state = _state(db, uid)
    assert state["step"] == "confirm"
    assert state["quantity"] == 3
    assert "3" in r_qty["reply"]

    r_phone = _chat(client, uid, "sửa sđt 0988777666")
    state = _state(db, uid)
    assert state["step"] == "confirm"
    assert state["phone"] == "0988777666"

    r_addr = _chat(client, uid, "sửa địa chỉ 15 Lê Lợi, Nha Trang")
    state = _state(db, uid)
    assert state["step"] == "confirm", r_addr["reply"]
    assert state["address"] == "15 Lê Lợi, Nha Trang"

    r_name = _chat(client, uid, "sửa tên Lê Thị Hoa")
    state = _state(db, uid)
    assert state["step"] == "confirm", r_name["reply"]
    assert state["customer_name"] == "Lê Thị Hoa"

    r_ok = _chat(client, uid, "Xác nhận")
    saved = r_ok["order_saved"]
    assert saved is not None, r_ok["reply"]
    assert saved["customer_name"] == "Lê Thị Hoa"
    assert saved["phone"] == "0988777666"
    assert saved["address"] == "15 Lê Lợi, Nha Trang"
    assert int(saved["quantity"]) == 3


def test_choose_product_brand_ambiguity_and_name_step_product_switch(ux_client):
    client, db = ux_client
    uid = "ux_brand_amb"
    r_list = _chat(client, uid, "rong nho giá bao nhiêu")
    assert "\n1. " in r_list["reply"]

    r_open = _chat(client, uid, "đặt hàng")
    assert r_open["order_active"] is True
    assert _state(db, uid)["step"] == "choose_product"
    assert "\n1. " in r_open["reply"] and "\n2. " in r_open["reply"]

    r_brand = _chat(client, uid, "okinawa")
    state = _state(db, uid)
    assert state["step"] == "choose_product"
    assert "1–3" in r_brand["reply"]

    _chat(client, uid, "1")
    assert _state(db, uid)["step"] == "name"

    r_switch = _chat(client, uid, "Okinawa - Rong nho tách nước 100gr")
    state = _state(db, uid)
    assert state["step"] == "name"
    assert state["product_sku"] == "DT-RH100", r_switch["reply"]
    assert "họ tên người nhận" in r_switch["reply"].lower()
