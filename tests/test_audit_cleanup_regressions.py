"""Hồi quy cho các bản vá từ audit/refactor (empty-shell, HMAC webhook, promo guard, vision order reminder, async Google Sheet)."""

from __future__ import annotations

import hashlib
import hmac
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import app.config as cfg
import app.engine as engine_mod
import app.main as main_mod
from app.database import Database
from app.engine import ChatEngine


@pytest.fixture()
def isolated_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    (data_dir / "bot_identity.json").write_text(
        json.dumps({"brand_name": "", "hotline": "", "greeting_text": ""}, ensure_ascii=False),
        encoding="utf-8",
    )
    (data_dir / "company_profile.json").write_text("{}", encoding="utf-8")
    (data_dir / "promotions.json").write_text(
        json.dumps(cfg.normalize_promotions_payload({}), ensure_ascii=False),
        encoding="utf-8",
    )
    monkeypatch.setattr(cfg, "DATA_DIR", data_dir)

    db = Database(db_path=tmp_path / "test_audit.db")

    async def fake_llm(user_text: str, *args, **kwargs):
        return "[LLM_FALLBACK]", "live_llm_fallback"

    monkeypatch.setattr(main_mod, "db", db)
    monkeypatch.setattr(main_mod, "engine", ChatEngine(db))
    monkeypatch.setattr(cfg.settings, "admin_password", "")
    monkeypatch.setattr(cfg.settings, "meta_app_secret", "")
    monkeypatch.setattr(engine_mod, "generate_llm_reply", fake_llm)

    client = TestClient(main_mod.app)
    try:
        yield client, db
    finally:
        client.close()


def test_empty_shell_never_leaks_legacy_hotline_or_baby_joy(isolated_client):
    client, _ = isolated_client
    for msg in (
        "bên mình có bán yến khô không?",
        "phí ship thế nào shop?",
        "mình muốn nhập sỉ đại lý thì sao?",
        "đặt hàng sao vậy shop?",
    ):
        res = client.post(
            "/api/chat",
            json={"user_id": "u_empty_leak", "message": msg, "channel": "web", "dry_run": False},
        )
        assert res.status_code == 200
        reply = res.json()["reply"]
        assert "0833" not in reply
        assert "Baby Joy" not in reply


def test_meta_webhook_hmac_signature_verification(isolated_client, monkeypatch: pytest.MonkeyPatch):
    client, _ = isolated_client
    monkeypatch.setattr(cfg.settings, "meta_app_secret", "super_secret_meta_key")
    payload = {"object": "page", "entry": []}
    raw_body = json.dumps(payload).encode("utf-8")

    res_missing = client.post("/webhook", content=raw_body, headers={"Content-Type": "application/json"})
    assert res_missing.status_code == 403

    res_bad = client.post(
        "/webhook",
        content=raw_body,
        headers={"Content-Type": "application/json", "X-Hub-Signature-256": "sha256=deadbeef"},
    )
    assert res_bad.status_code == 403

    good_sig = "sha256=" + hmac.new(b"super_secret_meta_key", raw_body, hashlib.sha256).hexdigest()
    res_ok = client.post(
        "/webhook",
        content=raw_body,
        headers={"Content-Type": "application/json", "X-Hub-Signature-256": good_sig},
    )
    assert res_ok.status_code == 200
    assert res_ok.json()["status"] == "EVENT_RECEIVED"


def test_promo_claim_and_exact_qa_not_hijacked(isolated_client):
    client, db = isolated_client
    db.upsert_qa(
        {
            "id": "qa_custom_promo",
            "category": "Khuyến mãi riêng",
            "question": "Ưu đãi sinh nhật tháng này là gì?",
            "answer": "Dạ khách hàng sinh nhật trong tháng được tặng 1 phần quà kỷ niệm tại shop ạ.",
            "keywords": ["ưu đãi sinh nhật", "sinh nhật tháng này"],
            "is_trap": False,
        }
    )

    r_generic = client.post(
        "/api/chat",
        json={"user_id": "u_promo_gen", "message": "khuyến mãi bên mình đang có gì?", "dry_run": False},
    ).json()
    assert r_generic["intent"] == "promo_policy"
    assert r_generic["mode_used"] == "deterministic_guardrail"

    r_exact = client.post(
        "/api/chat",
        json={"user_id": "u_promo_exact", "message": "Ưu đãi sinh nhật tháng này là gì?", "dry_run": False},
    ).json()
    assert "tặng 1 phần quà kỷ niệm" in r_exact["reply"]
    assert r_exact["intent"] != "promo_policy"


def test_image_upload_during_active_order_appends_reminder(
    isolated_client, monkeypatch: pytest.MonkeyPatch
):
    client, db = isolated_client
    db.upsert_product(
        {
            "sku": "SP01",
            "name": "Sản phẩm thử nghiệm SP01",
            "category": "Thử nghiệm",
            "brand": "ShopA",
            "retail_price": 120000,
            "retail_price_no_vat": 110000,
            "unit": "hộp",
            "active": 1,
        }
    )
    db.save_session(
        "u_img_order",
        [],
        order_state={
            "active": True,
            "step": "address",
            "product_sku": "SP01",
            "product_name": "Sản phẩm thử nghiệm SP01",
            "unit_price": 120000,
            "quantity": 1,
            "customer_name": "Nguyễn Văn A",
            "phone": "0901234567",
            "address": "",
        },
        last_products=["SP01"],
    )

    async def fake_vision(img_src: str, caption: str = ""):
        return {
            "ok": True,
            "is_product_photo": True,
            "barcode": "",
            "brand": "ShopA",
            "product_name": "Sản phẩm thử nghiệm SP01",
            "volume": "",
            "ocr_text": "SP01",
        }

    monkeypatch.setattr(engine_mod, "extract_product_from_image", fake_vision)
    res = client.post(
        "/api/chat",
        json={
            "user_id": "u_img_order",
            "message": "",
            "image_url": "https://example.com/sp01.jpg",
            "dry_run": False,
        },
    )
    assert res.status_code == 200
    data = res.json()
    assert "địa chỉ" in data["reply"].lower()
    state = db.get_session("u_img_order")["order_state"]
    assert state["active"] is True
    assert state["step"] == "address"


def test_order_confirm_defers_sheet_sync_to_async_thread(
    isolated_client, monkeypatch: pytest.MonkeyPatch
):
    client, db = isolated_client
    db.upsert_product(
        {
            "sku": "SP02",
            "name": "Sản phẩm thử nghiệm SP02",
            "category": "Thử nghiệm",
            "brand": "ShopA",
            "retail_price": 150000,
            "retail_price_no_vat": 136364,
            "unit": "hộp",
            "active": 1,
        }
    )
    db.save_session(
        "u_sheet_async",
        [],
        order_state={
            "active": True,
            "step": "confirm",
            "product_sku": "SP02",
            "product_name": "Sản phẩm thử nghiệm SP02",
            "unit_price": 150000,
            "quantity": 2,
            "customer_name": "Trần Thị B",
            "phone": "0912345678",
            "address": "123 Lê Lợi, Q1, TP.HCM",
        },
        last_products=["SP02"],
    )

    sync_calls: list[int] = []

    def fake_sheet_sync(order_dict: dict):
        sync_calls.append(order_dict["id"])
        return {"synced": True}

    monkeypatch.setattr(type(cfg.settings), "has_gsheet_config", property(lambda self: True))
    monkeypatch.setattr(engine_mod, "sync_order_to_sheet", fake_sheet_sync)

    res = client.post(
        "/api/chat",
        json={"user_id": "u_sheet_async", "message": "Xác nhận", "dry_run": False},
    )
    assert res.status_code == 200
    data = res.json()
    assert len(sync_calls) == 1
    assert "Google Sheet" not in data["reply"]
    orders = db.list_orders()
    assert len(orders) == 1
    assert orders[0]["sheet_synced"] == 1


def test_conversations_api_exposes_order_state_and_ui_variant_a_guards(isolated_client):
    client, db = isolated_client
    db.append_chat_message("zalo_cust_01", "zalo", "user", "Cho anh đặt đơn")
    db.save_session(
        "zalo_cust_01",
        [],
        order_state={
            "active": True,
            "step": "address",
            "customer_name": "Nguyễn Văn Test",
        },
        last_products=[],
    )

    conv_res = client.get("/api/conversations?channel=zalo")
    assert conv_res.status_code == 200
    items = conv_res.json()["items"]
    assert len(items) == 1
    assert items[0]["user_id"] == "zalo_cust_01"
    assert items[0]["customer_name"] == "Nguyễn Văn Test"
    assert items[0]["order_active"] is True
    assert items[0]["order_step"] == "address"

    html = client.get("/").text
    assert '<option value="zalo">Zalo</option>' in html
    assert 'id="convSearchInput"' in html
    assert 'id="contextPillBar"' in html
    assert '.msg-body' in html
    assert 'requestSubmit()' in html
    assert 'id="apiHubGrid"' in html
    assert '<dialog id="apiConfigDrawer"' in html
    assert 'id="simZaloText"' not in html
    assert 'id="simHubTitle"' not in html
    assert "META_APP_SECRET" in html
    assert "testAllConns()" in html
