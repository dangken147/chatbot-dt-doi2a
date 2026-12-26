"""Hồi quy xếp hạng sản phẩm linh hoạt, mua 1 đơn vị tự nhiên và tư vấn bán hàng theo ngữ cảnh."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import app.config as cfg
import app.engine as engine_mod
import app.main as main_mod
from app.database import Database
from app.engine import ChatEngine
from app.matcher import match_products_3_levels
from app.pricing import format_vnd, infer_product_unit


def _seed_products(db: Database) -> None:
    for item in (
        {
            "sku": "CY-CUP",
            "name": "Chè Yến Rong Nho Ngủ Vị (Chén)",
            "category": "Chè yến",
            "brand": "DTNest",
            "retail_price": 35000,
            "retail_price_no_vat": 31818,
            "unit": "chén",
            "synonyms": ["chè yến"],
            "active": 1,
        },
        {
            "sku": "CY-H2",
            "name": "Chè Yến Rong Nho Ngủ Vị (Hộp 2 chén)",
            "category": "Chè yến",
            "brand": "DTNest",
            "retail_price": 70000,
            "retail_price_no_vat": 63636,
            "unit": "hộp",
            "synonyms": ["chè yến"],
            "active": 1,
        },
        {
            "sku": "CY-H4",
            "name": "Chè Yến Rong Nho Ngủ Vị Premium (Hộp 4 chén)",
            "category": "Chè yến",
            "brand": "DTNest",
            "retail_price": 140000,
            "retail_price_no_vat": 127273,
            "unit": "hộp",
            "synonyms": ["chè yến"],
            "active": 1,
        },
    ):
        db.upsert_product(item)


@pytest.fixture
def smart_client(tmp_path, monkeypatch):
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
        json.dumps(cfg.normalize_promotions_payload({})), encoding="utf-8"
    )
    (data_dir / "policies.json").write_text(
        json.dumps(cfg.normalize_policies_payload({})), encoding="utf-8"
    )
    monkeypatch.setattr(cfg, "DATA_DIR", data_dir)
    monkeypatch.setattr(cfg, "PROMPTS_DIR", data_dir / "prompts")

    db = Database(db_path=tmp_path / "smart_match.db")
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


def test_box_combo_query_ranks_box_skus_above_single_cups(smart_client):
    _, db = smart_client
    products = db.get_all_products()

    ranked, level = match_products_3_levels(
        "cho anh 1 hộp chè yến rong nho ngủ vị", products
    )
    assert level == "expanded"
    assert ranked
    units = [infer_product_unit(p["name"]) for p in ranked]
    first_cup = units.index("chén") if "chén" in units else len(units)
    assert first_cup > 0, units
    assert all(u == "hộp" for u in units[:first_cup]), units

    generic, _ = match_products_3_levels("chè yến", products)
    assert {p["sku"] for p in generic} == {"CY-CUP", "CY-H2", "CY-H4"}


def test_natural_single_unit_buy_clarifies_matching_boxes_and_picks_by_number(
    smart_client,
):
    client, db = smart_client
    uid = "u_natural_hbox"

    r1 = _chat(client, uid, "cho anh 1 hộp chè yến rong nho ngủ vị")
    assert "1. " in r1["reply"] and "2. " in r1["reply"], r1["reply"]
    session = db.get_session(uid)
    pending = session["order_state"].get("pending_qty")
    assert pending and pending.get("qty") == 1
    assert pending.get("unit") == "hop"
    assert len(pending.get("candidate_skus") or []) >= 2
    assert session["last_products"]

    first_sku = pending["candidate_skus"][0]
    by_sku = {p["sku"]: p for p in db.get_all_products()}
    expected_price = format_vnd(int(by_sku[first_sku]["retail_price"]))

    r2 = _chat(client, uid, "1")
    assert r2["intent"] == "hard_pricing_cart", r2
    assert r2["mode_used"] == "deterministic_pricing", r2
    assert r2["order_active"] is False
    assert expected_price in r2["reply"], (expected_price, r2["reply"])


def test_single_matching_sku_fast_quote(smart_client):
    client, db = smart_client
    # Chỉ còn 1 SKU quy cách hộp -> câu mua tự nhiên phải quote ngay, không hỏi lại.
    assert db.delete_product("CY-H4") is True
    r = _chat(client, "u_single_sku", "cho anh 1 hộp 2 chè yến")
    assert r["intent"] == "hard_pricing_cart", r
    assert r["mode_used"] == "deterministic_pricing", r
    assert "70.000đ" in r["reply"], r["reply"]


def test_hesitation_and_purpose_followups_advise_instead_of_fallback(smart_client):
    client, _ = smart_client

    fresh = _chat(client, "u_adv_fresh", "anh đang phân vân chưa biết chọn gì")
    assert "chưa có thông tin khớp" not in fresh["reply"].lower(), fresh["reply"]
    assert "Chè yến" in fresh["reply"], fresh["reply"]
    assert "?" in fresh["reply"], fresh["reply"]

    uid = "u_adv_ctx"
    _chat(client, uid, "chè yến giá bao nhiêu")
    hes = _chat(client, uid, "anh đang phân vân")
    assert "chưa có thông tin khớp" not in hes["reply"].lower(), hes["reply"]
    assert "Chè Yến" in hes["reply"], hes["reply"]
    assert "?" in hes["reply"], hes["reply"]

    gift = _chat(client, uid, "anh mua đi biếu")
    assert "chưa có thông tin khớp" not in gift["reply"].lower(), gift["reply"]
    assert "?" in gift["reply"], gift["reply"]
    assert "biếu" in gift["reply"].lower() or "quà" in gift["reply"].lower(), gift["reply"]


def test_unknown_off_topic_still_hits_hotline_fallback(smart_client):
    client, _ = smart_client
    r = _chat(client, "u_off_topic", "Câu hỏi chưa có trong kho")
    assert "chưa có thông tin khớp" in r["reply"].lower(), r["reply"]
    assert "0833 83 11 83" in r["reply"], r["reply"]


def test_product_image_followups_reuse_recent_product_context(smart_client, monkeypatch):
    client, _ = smart_client
    monkeypatch.setattr(engine_mod, "product_image_path", lambda _sku: Path("sample.jpg"))
    uid = "u_product_image_followup"

    listed = _chat(client, uid, "chè yến giá bao nhiêu")
    assert listed["cards"], listed

    asked = _chat(client, uid, "có ảnh mẫu ko e")
    assert asked["intent"] == "product_catalog", asked
    assert "gửi ảnh" in asked["reply"].lower(), asked["reply"]
    assert asked["cards"] and all(card["image_url"] for card in asked["cards"]), asked

    clarified = _chat(client, uid, "ảnh sản phẩm á")
    assert clarified["intent"] == "product_catalog", clarified
    assert clarified["cards"] and all(card["image_url"] for card in clarified["cards"]), clarified


def test_product_image_endpoint_is_public_and_serves_the_mapped_file(smart_client, tmp_path, monkeypatch):
    client, _ = smart_client
    image_file = tmp_path / "sample.jpg"
    image_file.write_bytes(b"test image payload")
    monkeypatch.setattr(main_mod, "product_image_path", lambda sku: image_file if sku == "KN-YDP70" else None)

    response = client.get("/product-images/KN-YDP70")
    assert response.status_code == 200, response.text
    assert response.headers["content-type"] == "image/jpeg"
    assert response.content == b"test image payload"


def test_messenger_webhook_sends_product_images_after_reply(smart_client, monkeypatch):
    _, _ = smart_client
    sent = []

    async def fake_chat(**_kwargs):
        return {
            "reply": "Dạ em gửi ảnh sản phẩm ạ!",
            "cards": [{"image_url": "/product-images/KN-YDP70"}],
            "intent": "product_catalog",
            "mode_used": "deterministic_catalog",
            "latency_ms": 1,
        }

    async def fake_send(recipient_id, reply_text="", image_url=""):
        sent.append((recipient_id, reply_text, image_url))
        return True

    monkeypatch.setattr(main_mod.engine, "chat", fake_chat)
    monkeypatch.setattr(main_mod, "_send_meta_message", fake_send)
    payload = {
        "entry": [{
            "messaging": [{
                "sender": {"id": "psid_image_test"},
                "message": {"mid": "m_image_test", "text": "có ảnh mẫu không"},
            }]
        }]
    }

    result = asyncio.run(
        main_mod._process_meta_webhook_body(payload, send_live=True, public_base_url="https://chat.example")
    )
    assert result["processed_count"] == 1, result
    assert sent == [
        ("psid_image_test", "Dạ em gửi ảnh sản phẩm ạ!", ""),
        ("psid_image_test", "", "https://chat.example/product-images/KN-YDP70"),
    ]
