"""Hồi quy luồng chốt đơn linh hoạt: side-question không dấu '?', sửa giữa chừng, tên đồng âm."""

from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

import app.config as cfg
import app.engine as engine_mod
import app.main as main_mod
from app.database import Database
from app.engine import ChatEngine
from app.order_flow import is_side_question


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
            "sku": "DT-RH240",
            "name": "Okinawa - Rong nho tách nước 240gr (Hộp 12 gói)",
            "category": "Rong nho tách nước Okinawa",
            "brand": "Okinawa",
            "retail_price": 209000,
            "retail_price_no_vat": 190000,
            "unit": "hộp",
            "active": 1,
        },
    ]
    for p in items:
        db.upsert_product(p)


@pytest.fixture
def flex_client(tmp_path, monkeypatch):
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
        json.dumps(
            cfg.normalize_promotions_payload(
                {
                    "sku_promos": [
                        {
                            "id": "rt100_buy5_get1",
                            "enabled": True,
                            "skus": ["DT-RT100"],
                            "buy_qty": 5,
                            "free_qty": 1,
                        }
                    ]
                }
            ),
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    (data_dir / "policies.json").write_text(
        json.dumps(
            cfg.normalize_policies_payload(
                {
                    "policies": {
                        "kiem_hang": {
                            "enabled": True,
                            "title": "Kiểm hàng",
                            "content": (
                                "Khách được đồng kiểm khi nhận hàng: mở hộp kiểm tra số lượng "
                                "và tình trạng sản phẩm trước khi thanh toán."
                            ),
                        },
                        "thanh_toan": {
                            "enabled": True,
                            "title": "Thanh toán",
                            "content": "Bên em nhận chuyển khoản hoặc COD khi giao hàng.",
                        },
                    }
                }
            ),
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(cfg, "DATA_DIR", data_dir)
    monkeypatch.setattr(cfg, "PROMPTS_DIR", data_dir / "prompts")

    db = Database(db_path=tmp_path / "flex_checkout.db")
    _seed_products(db)
    db.upsert_qa(
        {
            "id": "QA-NGAM",
            "category": "Cách dùng",
            "question": "Rong nho ngâm mấy phút?",
            "exact_keywords": "ngam may phut",
            "answer": "Ngâm nước sạch 3-5 phút là ăn được ngay ạ.",
            "is_trap": False,
        }
    )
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


def test_no_question_mark_total_inquiry_never_becomes_recipient_name(flex_client):
    client, db = flex_client
    uid = "flex_total_no_q"

    r1 = _chat(client, uid, "cho anh đặt 5 gói rong nho")
    assert r1["order_active"] is True, r1
    assert "385.000" in r1["reply"], r1["reply"]
    assert "Anh cho em xin họ tên người nhận" in r1["reply"], r1["reply"]

    r2 = _chat(client, uid, "tổng của anh nhiêu e")
    state = _state(db, uid)
    assert state["step"] == "name", r2["reply"]
    assert not state.get("customer_name"), r2["reply"]
    assert "385.000" in r2["reply"], r2["reply"]
    assert "anh cho em xin họ tên người nhận" in r2["reply"].lower(), r2["reply"]


def test_no_question_mark_promo_policy_and_qa_side_questions_mid_order(flex_client):
    client, db = flex_client
    uid = "flex_side_no_q"

    r1 = _chat(client, uid, "cho anh đặt 5 gói rong nho")
    assert r1["order_active"] is True, r1
    assert _state(db, uid)["step"] == "name"

    r_promo = _chat(client, uid, "5 gói có được tặng gì ko em")
    state = _state(db, uid)
    assert "tặng 1 gói" in r_promo["reply"].lower(), r_promo["reply"]
    assert state["step"] == "name", r_promo["reply"]
    assert not state.get("customer_name"), r_promo["reply"]

    _chat(client, uid, "Trần Văn Hùng")
    assert _state(db, uid)["step"] == "phone"

    r_policy = _chat(client, uid, "nhận hàng kiểm tra được ko shop")
    state = _state(db, uid)
    assert "kiểm tra" in r_policy["reply"].lower() or "đồng kiểm" in r_policy["reply"].lower(), r_policy["reply"]
    assert state["customer_name"] == "Trần Văn Hùng", r_policy["reply"]
    assert state["step"] == "phone", r_policy["reply"]

    _chat(client, uid, "0912345678")
    assert _state(db, uid)["step"] == "address"

    r_qa = _chat(client, uid, "ngâm mấy phút vậy em")
    state = _state(db, uid)
    assert "3-5 phút" in r_qa["reply"], r_qa["reply"]
    assert state["phone"] == "0912345678", r_qa["reply"]
    assert state["step"] == "address", r_qa["reply"]

    r_other = _chat(client, uid, "còn loại hộp 240gr giá nhiêu em")
    state = _state(db, uid)
    assert "209.000" in r_other["reply"], r_other["reply"]
    assert state["phone"] == "0912345678", r_other["reply"]
    assert state["step"] == "address", r_other["reply"]


def test_mid_flow_quantity_phone_and_name_updates_before_confirm(flex_client):
    client, db = flex_client
    uid = "flex_mid_edit"

    _chat(client, uid, "cho anh đặt 5 gói rong nho")
    assert _state(db, uid)["quantity"] == 5

    r_qty = _chat(client, uid, "à lấy 10 gói nha em")
    state = _state(db, uid)
    assert state["quantity"] == 10, r_qty["reply"]
    assert state["step"] == "name", r_qty["reply"]
    assert "770.000" in r_qty["reply"], r_qty["reply"]

    _chat(client, uid, "Trần Văn Nam")
    assert _state(db, uid)["step"] == "phone"
    _chat(client, uid, "0912345678")
    assert _state(db, uid)["step"] == "address"

    r_phone = _chat(client, uid, "sửa sđt 0988777666")
    state = _state(db, uid)
    assert state["phone"] == "0988777666", r_phone["reply"]
    assert state["step"] == "address", r_phone["reply"]

    # Nhắn "sửa sđt" không kèm số hợp lệ phải quay về bước nhập SĐT, không lưu làm địa chỉ.
    r_bad_phone = _chat(client, uid, "sửa sđt")
    assert _state(db, uid)["step"] == "phone", r_bad_phone["reply"]
    _chat(client, uid, "0988777666")
    assert _state(db, uid)["step"] == "address"

    r_name = _chat(client, uid, "sửa tên Lê Thị Hoa")
    state = _state(db, uid)
    assert state["customer_name"] == "Lê Thị Hoa", r_name["reply"]
    assert state["phone"] == "0988777666", r_name["reply"]
    assert state["step"] == "address", r_name["reply"]

    _chat(client, uid, "12 Lê Lợi, P. Vĩnh Phước, Nha Trang")
    assert _state(db, uid)["step"] == "confirm"

    r_ok = _chat(client, uid, "Xác nhận")
    saved = r_ok["order_saved"]
    assert saved is not None, r_ok["reply"]
    assert int(saved["quantity"]) == 10
    assert saved["phone"] == "0988777666"
    assert saved["customer_name"] == "Lê Thị Hoa"


def test_pending_cart_promotes_standalone_name_and_keeps_pronoun(flex_client):
    client, db = flex_client
    uid = "flex_pending_name"

    r1 = _chat(client, uid, "lấy chị 6 gói Okinawa rong nho tách nước 100g")
    assert r1["intent"] == "hard_pricing_cart", r1
    assert "chị" in r1["reply"].lower(), r1["reply"]
    assert "anh/chị" not in r1["reply"].lower(), r1["reply"]
    assert _state(db, uid).get("pending_cart")

    r2 = _chat(client, uid, "Lê Thị Mai")
    state = _state(db, uid)
    assert r2["intent"] == "order_flow", r2
    assert r2["mode_used"] == "deterministic_state_machine", r2
    assert state.get("customer_name") == "Lê Thị Mai", r2["reply"]
    assert state.get("step") == "phone", r2["reply"]
    assert "điện thoại" in r2["reply"].lower() or "sđt" in r2["reply"].lower(), r2["reply"]

    # Tên có giới tính rõ ràng nâng xưng hô rỗng lên "chị" khi chốt giỏ chờ.
    uid2 = "flex_pending_name_pron"
    _chat(client, uid2, "tính giúp 6 gói Okinawa rong nho tách nước 100g")
    assert _state(db, uid2).get("pending_cart")
    assert db.get_session(uid2)["customer_pronoun"] == ""
    _chat(client, uid2, "Lê Thị Mai")
    assert db.get_session(uid2)["customer_pronoun"] == "chị"

    # Không được nuốt câu handoff hoặc tên sản phẩm thành customer_name.
    uid3 = "flex_pending_negative"
    _chat(client, uid3, "tính giúp 5 gói Okinawa rong nho tách nước 100g")
    assert _state(db, uid3).get("pending_cart")
    _chat(client, uid3, "gặp nhân viên")
    assert not _state(db, uid3).get("customer_name")

    uid4 = "flex_pending_product"
    _chat(client, uid4, "tính giúp 5 gói Okinawa rong nho tách nước 100g")
    _chat(client, uid4, "Okinawa rong nho tách nước 100g")
    assert not _state(db, uid4).get("customer_name")


def test_homonym_vietnamese_names_still_accepted_cleanly(flex_client):
    client, db = flex_client

    for idx, name in enumerate(
        ["Nguyễn Gia Huy", "Hoàng Gia Bảo", "Trần Ngọc Mây", "Lê Thị Sao Mai", "Cô Nguyễn Thị Lan"]
    ):
        uid = f"flex_name_{idx}"
        _chat(client, uid, "cho anh đặt 1 gói rong nho")
        r = _chat(client, uid, name)
        state = _state(db, uid)
        assert state.get("customer_name") == name, (name, r["reply"])
        assert state.get("step") == "phone", (name, r["reply"])

    assert is_side_question("không có số nhà") is False
    assert is_side_question("bỏ qua") is False
    assert is_side_question("sửa sđt 0988777666") is False
    assert is_side_question("à lấy 10 gói nha em") is False
    assert is_side_question("Yến chưng đường phèn lấy 14 hũ thì được tặng mấy hũ vậy em") is True
    assert is_side_question("Họ tên: Nguyễn Văn A, sđt 0987654321") is False
