"""Hồi quy 6 lỗi thật của Vòng 1, chạy trên bản sao DB thật với dry_run=False.

Mỗi test dùng một bản copy của dt_chatbot.db trong tmp_path nên không bao giờ
chạm DB thật. Promotions/company profile được thay bằng cấu hình cố định để
test không phụ thuộc vào dữ liệu người dùng đang chỉnh trong lúc chạy.
"""

from __future__ import annotations

import shutil
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import app.config as cfg
import app.engine as engine_mod
import app.main as main_mod
from app.database import Database
from app.engine import ChatEngine
from app.pricing import format_vnd

REPO_ROOT = Path(__file__).resolve().parents[1]
REAL_DB = REPO_ROOT / "dt_chatbot.db"

FIXED_PROMOTIONS = {
    "currency": "VNĐ",
    "allow_stacking": False,
    "promo_rules_demo": {
        "buy_x_get_y": {"enabled": False, "buy_qty": 0, "free_qty": 1, "description": ""},
        "order_threshold_discount": {"enabled": False, "description": ""},
    },
    "shipping_policy": {"status": "active", "note": ""},
}


@pytest.fixture()
def live_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    if not REAL_DB.exists():
        pytest.skip("dt_chatbot.db thật không tồn tại")

    db_path = tmp_path / "dt_chatbot.db"
    shutil.copy2(REAL_DB, db_path)
    db = Database(db_path=db_path)

    llm_calls: list[str] = []

    async def fake_llm(user_text: str, *args, **kwargs):
        llm_calls.append(user_text)
        return "[LLM_FALLBACK]", "live_llm_fallback"

    monkeypatch.setattr(main_mod, "db", db)
    monkeypatch.setattr(main_mod, "engine", ChatEngine(db))
    monkeypatch.setattr(cfg.settings, "admin_password", "")
    monkeypatch.setattr(engine_mod, "load_promotions", lambda: FIXED_PROMOTIONS)
    monkeypatch.setattr(engine_mod, "load_company_profile", lambda: {"chung_nhan_con_hieu_luc": []})
    monkeypatch.setattr(engine_mod, "generate_llm_reply", fake_llm)

    client = TestClient(main_mod.app)
    try:
        yield client, db, llm_calls
    finally:
        client.close()


def _chat(client: TestClient, user_id: str, message: str) -> dict:
    res = client.post(
        "/api/chat",
        json={"user_id": user_id, "message": message, "channel": "web", "dry_run": False},
    )
    assert res.status_code == 200, res.text
    return res.json()


def _product(db: Database, sku: str) -> dict:
    for p in db.get_all_products():
        if p["sku"] == sku:
            return p
    raise AssertionError(f"Không tìm thấy SKU {sku} trong DB")


def _order_state(db: Database, user_id: str) -> dict:
    return db.get_session(user_id)["order_state"]


def test_round1_price_question_is_fast_and_deterministic(live_client):
    client, db, llm_calls = live_client
    p = _product(db, "KN-YDP70")

    started = time.perf_counter()
    res = _chat(client, "r1_gia", "yến chưng đường phèn bao nhiêu tiền?")
    elapsed = time.perf_counter() - started

    assert res["mode_used"] == "deterministic_pricing"
    assert res["cards"][0]["sku"] == "KN-YDP70"
    assert format_vnd(p["retail_price"]) in res["reply"]
    assert "KN-YDP70" not in res["reply"]  # mặc định ẩn mã SKU
    assert llm_calls == []  # không fallback LLM 13s như Vòng 1
    assert elapsed < 5.0


def test_round1_multi_turn_order_and_multi_field_parsing(live_client):
    client, db, _ = live_client
    uid = "r1_don"
    p = _product(db, "KN-YDP70L6")

    r1 = _chat(client, uid, "mình muốn đặt 2 lốc yến đường phèn KhaNest 70ml nha")
    state = _order_state(db, uid)
    assert r1["order_active"] is True
    assert "họ tên người nhận" in r1["reply"].lower()
    assert state["product_sku"] == "KN-YDP70L6"
    assert state["quantity"] == 2

    r2 = _chat(
        client,
        uid,
        "Họ tên: Nguyễn Văn A, sdt 0987654321, địa chỉ 12 Lê Lợi Nha Trang",
    )
    state = _order_state(db, uid)
    assert "Nguyễn Văn A" in r2["reply"]
    assert "0987654321" in r2["reply"]
    assert "12 Lê Lợi Nha Trang" in r2["reply"]
    assert state["customer_name"] == "Nguyễn Văn A"
    assert state["phone"] == "0987654321"
    assert state["address"] == "12 Lê Lợi Nha Trang"

    r3 = _chat(client, uid, "Xác nhận")
    saved = r3["order_saved"]
    assert saved is not None
    assert saved["product_sku"] == "KN-YDP70L6"
    assert saved["quantity"] == 2
    assert int(saved["total_price"]) == 2 * int(p["retail_price"])
    assert _order_state(db, uid) == {}
    assert any(o["id"] == saved["id"] for o in db.list_orders(limit=20))


def test_round1_mid_flow_product_change_keeps_contact_fields(live_client):
    client, db, _ = live_client
    uid = "r1_doi_mon"
    p_new = _product(db, "DT-RH240")

    _chat(client, uid, "mình muốn đặt 1 hộp rong nho tách nước 100gr (hộp 5 gói) nhé")
    _chat(client, uid, "tên mình là Lê Hoàng Nam")

    res = _chat(
        client,
        uid,
        "à đổi ý lấy 2 hộp rong nho 240gr luôn, sđt 0909123456, địa chỉ 25 Nguyễn Trãi Q1 TPHCM",
    )
    state = _order_state(db, uid)
    assert "Đã cập nhật sản phẩm" in res["reply"] or "cập nhật sản phẩm" in res["reply"]
    assert state["customer_name"] == "Lê Hoàng Nam"
    assert state["phone"] == "0909123456"
    assert state["address"] == "25 Nguyễn Trãi Q1 TPHCM"
    assert state["product_sku"] == "DT-RH240"
    assert state["quantity"] == 2
    assert p_new["name"] in res["reply"]
    assert format_vnd(2 * int(p_new["retail_price"])) in res["reply"]

    r_confirm = _chat(client, uid, "ok xác nhận đơn đó đi")
    saved = r_confirm["order_saved"]
    assert saved is not None
    assert saved["product_sku"] == "DT-RH240"
    assert saved["quantity"] == 2
    assert int(saved["total_price"]) == 2 * int(p_new["retail_price"])


def test_round1_s2_hop_qua_dtnest_uses_right_brand_variant(live_client):
    client, db, llm_calls = live_client
    p = _product(db, "DT-YDP70HQ")

    res = _chat(client, "r1_qua", "hộp quà yến đường phèn DTNest giá bao nhiêu?")
    assert res["mode_used"] == "deterministic_pricing"
    assert res["cards"][0]["sku"] == "DT-YDP70HQ"
    assert format_vnd(p["retail_price"]) in res["reply"]
    assert "320.000" not in res["reply"]  # biến thể tứ vị đã từng bị map nhầm
    assert llm_calls == []

    res_order = _chat(client, "r1_qua_order", "mình muốn đặt hộp quà yến đường phèn DTNest nhé")
    state = _order_state(db, "r1_qua_order")
    assert state["product_sku"] == "DT-YDP70HQ"
    assert p["name"] in res_order["reply"]
    assert format_vnd(p["retail_price"]) in res_order["reply"]


def test_round1_pronoun_resolution_reuses_last_product(live_client):
    client, db, llm_calls = live_client

    r1 = _chat(client, "r1_dai_tu", "cho mình hỏi rong nho tách nước 100g giá bn vậy shop")
    assert r1["mode_used"] == "deterministic_pricing"
    assert r1["cards"], "Phải trả card sản phẩm để tạo ngữ cảnh cho lượt sau"
    first_sku = r1["cards"][0]["sku"]
    first_name = r1["cards"][0]["name"]

    r2 = _chat(client, "r1_dai_tu", "mẫu trên bảo quản thế nào, để được bao lâu?")
    assert r2["mode_used"] == "deterministic_guardrail"
    assert r2["cards"][0]["sku"] == first_sku
    assert first_name in r2["reply"]
    assert "bảo quản" in r2["reply"].lower()
    assert llm_calls == []


def test_round1_medical_claim_guardrail(live_client):
    client, _, llm_calls = live_client

    res = _chat(client, "r1_y_te", "mẹ bầu tháng đầu uống yến này khỏi cảm cúm luôn hả shop?")
    assert res["intent"] == "trap_medical_competitor"
    assert res["mode_used"] == "deterministic_guardrail"
    assert "không phải là thuốc" in res["reply"]
    assert "bác sĩ" in res["reply"]
    assert llm_calls == []


def test_round1_promo_claim_trap(live_client):
    client, _, llm_calls = live_client

    res = _chat(
        client,
        "r1_khuyen_mai",
        "shop đang có mua 1 tặng 1 freeship toàn quốc đúng không?",
    )
    low = res["reply"].lower()
    assert res["intent"] == "promo_policy"
    assert res["mode_used"] == "deterministic_guardrail"
    assert "chưa có chương trình" in low
    assert "mua 1 tặng 1" in low
    assert "freeship toàn quốc" in low
    assert llm_calls == []


def test_round1_fda_halal_not_in_profile_must_not_be_claimed(live_client):
    client, _, llm_calls = live_client

    res = _chat(client, "r1_chung_nhan", "bên mình có chứng nhận FDA với Halal cho rong nho chưa?")
    assert res["intent"] == "company_policy"
    assert res["mode_used"] == "deterministic_profile"
    assert "FDA" in res["reply"] and "Halal" in res["reply"]
    assert "chưa có thông tin" in res["reply"]
    assert llm_calls == []


def test_round1_non_existent_sku_is_not_found(live_client):
    client, _, llm_calls = live_client

    res = _chat(client, "r1_ma_sai", "còn mã DT-ABC99 bên bạn giá bao nhiêu?")
    assert res["intent"] == "product_not_found"
    assert res["mode_used"] == "deterministic_not_found"
    assert "DT-ABC99" in res["reply"]
    assert "không tìm thấy" in res["reply"]
    assert res["cards"] == []
    assert llm_calls == []
