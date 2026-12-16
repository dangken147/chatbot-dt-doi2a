"""Hồi quy đánh số 1., 2., 3. cho danh sách gợi ý sản phẩm và chọn nhanh bằng số."""

from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

import app.config as cfg
import app.engine as engine_mod
import app.main as main_mod
from app.database import Database
from app.engine import ChatEngine
from app.llm_client import verify_llm_output
from app.order_flow import parse_numeric_choice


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
            "sku": "KN-YDP70HQ",
            "name": "KhaNest - Hộp quà yến chưng đường phèn (6 hũ)",
            "category": "Hộp quà yến",
            "brand": "KhaNest",
            "retail_price": 264000,
            "retail_price_no_vat": 240000,
            "unit": "hộp",
            "target_users": ["qua_tang"],
            "active": 1,
        },
        {
            "sku": "DT-YDP70HQ",
            "name": "DTNest - Hộp quà yến chưng đường phèn (6 hũ)",
            "category": "Hộp quà yến",
            "brand": "DTNest",
            "retail_price": 319000,
            "retail_price_no_vat": 290000,
            "unit": "hộp",
            "target_users": ["qua_tang"],
            "active": 1,
        },
    ]
    for p in items:
        db.upsert_product(p)


@pytest.fixture
def numbered_client(tmp_path, monkeypatch):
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
                        }
                    ]
                }
            ),
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(cfg, "DATA_DIR", data_dir)

    db = Database(db_path=tmp_path / "numbered.db")
    _seed_products(db)
    monkeypatch.setattr(main_mod, "db", db)
    monkeypatch.setattr(main_mod, "engine", ChatEngine(db))
    monkeypatch.setattr(cfg.settings, "admin_password", "")
    monkeypatch.setattr(cfg.settings, "meta_app_secret", "")

    llm_calls: list[str] = []

    async def fake_llm(user_text: str, *args, **kwargs):
        llm_calls.append(user_text)
        # Trả draft_answer (arg thứ 3 sau user_text: context_block, history, draft_answer)
        draft = args[2] if len(args) >= 3 else "[LLM]"
        return draft, "offline_hybrid"

    monkeypatch.setattr(engine_mod, "generate_llm_reply", fake_llm)

    client = TestClient(main_mod.app)
    try:
        yield client, db, llm_calls
    finally:
        client.close()


def test_product_price_recommend_and_budget_render_numbered_lists(numbered_client):
    client, _, _ = numbered_client

    r_rn = client.post(
        "/api/chat",
        json={"user_id": "u_num_list", "message": "rong nho giá bao nhiêu"},
    ).json()
    assert "\n1. " in r_rn["reply"]
    assert "\n2. " in r_rn["reply"]
    assert "\n3. " in r_rn["reply"]
    assert "\n- " not in r_rn["reply"]

    r_bud = client.post(
        "/api/chat",
        json={"user_id": "u_num_bud", "message": "ngân sách 350k mua quà tặng loại nào"},
    ).json()
    assert "\n1. " in r_bud["reply"]
    assert "\n2. " in r_bud["reply"]
    assert "\n- " not in r_bud["reply"]

    r_amb = client.post(
        "/api/chat",
        json={"user_id": "u_num_amb", "message": "Mua 3 hộp rong nho thì tổng cộng bao nhiêu tiền?"},
    ).json()
    assert "\n1. " in r_amb["reply"]
    assert "\n2. " in r_amb["reply"]
    assert "\n- " not in r_amb["reply"]


def test_bare_number_after_product_list_selects_sku_deterministically(numbered_client):
    client, _, llm_calls = numbered_client

    r1 = client.post(
        "/api/chat",
        json={"user_id": "u_pick2", "message": "rong nho giá bao nhiêu"},
    ).json()
    assert "\n1. " in r1["reply"] and "\n2. " in r1["reply"]
    llm_calls.clear()

    r2 = client.post(
        "/api/chat",
        json={"user_id": "u_pick2", "message": "2"},
    ).json()
    assert r2["intent"] == "product_price_recommend"
    assert r2["mode_used"] == "deterministic_pricing"
    assert "94.000đ" in r2["reply"]
    assert "Hộp 5 gói" in r2["reply"]
    assert "chưa có thông tin khớp" not in r2["reply"].lower()
    assert llm_calls == []


def test_bare_number_after_ambiguous_qty_calculates_cart(numbered_client):
    client, _, llm_calls = numbered_client

    r1 = client.post(
        "/api/chat",
        json={
            "user_id": "u_qty_pick2",
            "message": "Mua 3 hộp rong nho thì tổng cộng bao nhiêu tiền?",
        },
    ).json()
    assert "\n1. " in r1["reply"] and "\n2. " in r1["reply"]

    r2 = client.post(
        "/api/chat",
        json={"user_id": "u_qty_pick2", "message": "2"},
    ).json()
    assert r2["intent"] == "hard_pricing_cart"
    assert r2["mode_used"] == "deterministic_pricing"
    assert "627.000đ" in r2["reply"]
    assert "240gr" in r2["reply"]
    assert llm_calls == []


def test_order_by_number_and_choose_product_by_number(numbered_client):
    client, _, _ = numbered_client

    # Luồng A: gõ "đặt 2" sau danh sách -> mở order_flow thẳng cho mẫu số 2
    client.post("/api/chat", json={"user_id": "u_ord_num", "message": "hộp quà yến giá sao"})
    r_ord = client.post("/api/chat", json={"user_id": "u_ord_num", "message": "đặt 2"}).json()
    assert r_ord["intent"] == "order_flow"
    assert r_ord["order_active"] is True
    assert "319.000đ" in r_ord["reply"]
    assert "họ tên" in r_ord["reply"].lower()

    # Luồng B: vào choose_product (đánh số 1., 2.) rồi gõ "2" -> chọn mẫu số 2
    client.post("/api/chat", json={"user_id": "u_choose_num", "message": "hộp quà yến giá sao"})
    r_ch = client.post("/api/chat", json={"user_id": "u_choose_num", "message": "đặt hàng"}).json()
    assert r_ch["order_active"] is True
    assert "\n1. " in r_ch["reply"] and "\n2. " in r_ch["reply"]

    # Gõ số vượt phạm vi "9" -> giữ nguyên bước choose_product và nhắc 1–2
    r_oob = client.post("/api/chat", json={"user_id": "u_choose_num", "message": "9"}).json()
    assert r_oob["order_active"] is True
    assert "1–2" in r_oob["reply"]

    # Gõ "2" -> chốt mẫu số 2 và chuyển sang hỏi họ tên
    r_ok = client.post("/api/chat", json={"user_id": "u_choose_num", "message": "2"}).json()
    assert r_ok["order_active"] is True
    assert "DTNest" in r_ok["reply"]
    assert "họ tên" in r_ok["reply"].lower()


def test_unit_quantity_not_confused_with_item_number():
    assert parse_numeric_choice("2", 3) == 1
    assert parse_numeric_choice("số 2", 3) == 1
    assert parse_numeric_choice("chọn 3", 3) == 2
    assert parse_numeric_choice("đặt 1", 3) == 0
    assert parse_numeric_choice("2.", 3) == 1
    assert parse_numeric_choice("2 hộp", 3) is None
    assert parse_numeric_choice("2 gói", 3) is None
    assert parse_numeric_choice("209k", 3) is None
    assert parse_numeric_choice("5", 3) is None


def test_llm_verifier_still_guards_numbered_lists():
    src = (
        "1. Thạch thanh rong nho 500gr: 66.000đ\n"
        "2. Thạch thanh rong nho 1000gr: 132.000đ\n"
        "1. Okinawa - Rong nho tách nước 100gr (Hộp 5 gói): 94.000đ\n"
        "2. Okinawa - Rong nho tách nước 240gr (Hộp 12 gói): 209.000đ"
    )
    ok_plus, reason_plus = verify_llm_output("Dạ có:\n1. 500 g + 66.000đ\n2. 1000 g + 132.000đ", src)
    assert not ok_plus and reason_plus == "bad_price_separator"

    ok_trunc, reason_trunc = verify_llm_output("Dạ có:\n1. 500 g: 66.000đ\n2. 1000 g: 132.000đ", src)
    assert not ok_trunc and reason_trunc == "truncated_product_label"

    ok_good, reason_good = verify_llm_output(
        "Dạ em gửi 2 mẫu:\n1. Okinawa - Rong nho tách nước 100gr (Hộp 5 gói): 94.000đ\n2. Okinawa - Rong nho tách nước 240gr (Hộp 12 gói): 209.000đ",
        src,
    )
    assert ok_good and reason_good == "ok"
