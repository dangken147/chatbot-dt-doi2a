"""Hồi quy Case #14 (khen ngợi xã giao) & Case #15 (người già không kích hoạt hỏi giá, tư vấn công dụng có căn cứ)."""

from __future__ import annotations

import json
import re

import pytest
from fastapi.testclient import TestClient

import app.config as cfg
import app.engine as engine_mod
import app.main as main_mod
from app.database import Database
from app.engine import ChatEngine, _has_price_inquiry
from app.pricing import normalize_text


def _seed_products(db: Database) -> None:
    for p in (
        {
            "sku": "CY-CUP",
            "name": "Chè Yến Rong nho (chén)",
            "category": "Chè yến",
            "brand": "DTNest",
            "retail_price": 175000,
            "unit": "chén",
            "target_users": ["nguoi_lon_tuoi", "boi_bo", "gia_dinh"],
            "active": 1,
        },
        {
            "sku": "YC-KD70",
            "name": "Yến chưng tươi không đường DTNest hũ 70ml",
            "category": "Yến chưng tươi",
            "brand": "DTNest",
            "retail_price": 120000,
            "unit": "hũ",
            "target_users": ["nguoi_lon_tuoi", "an_kieng"],
            "active": 1,
        },
        {
            "sku": "RN-100",
            "name": "Rong nho tách nước (Gói 100g)",
            "category": "Rong nho",
            "brand": "Okinawa",
            "retail_price": 77000,
            "unit": "gói",
            "target_users": ["gia_dinh"],
            "active": 1,
        },
    ):
        db.upsert_product(p)


@pytest.fixture
def case_client(tmp_path, monkeypatch):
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

    db = Database(db_path=tmp_path / "cases_14_15.db")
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


def test_case_14_compliment_fast_reply_avoids_hotline_fallback(case_client):
    client, _ = case_client
    uid = "case14_social"
    _chat(client, uid, "Hello")

    for msg in (
        "ôi em trả lời nhanh thế",
        "em nói chuyện có duyên ghê",
        "đợi anh xíu nha",
        "haha được đó em",
    ):
        r = _chat(client, uid, msg)
        assert r["intent"] == "greeting_smalltalk", (msg, r)
        low = r["reply"].lower()
        assert "chưa có thông tin khớp" not in low, (msg, r["reply"])
        assert "hotline" not in low, (msg, r["reply"])
        assert not re.search(r"\d{2,3}\.\d{3}", r["reply"]), (msg, r["reply"])
        assert "SKU" not in r["reply"], (msg, r["reply"])

    price = _chat(client, uid, "giá yến sao nhanh thế")
    assert price["intent"] != "greeting_smalltalk", price


def test_case_14_negative_factual_queries_still_fallback(case_client):
    client, _ = case_client
    for i, msg in enumerate(
        (
            "blabla không khớp gì hết",
            "bên mình có chứng chỉ xuất khẩu sang Úc không",
            "thủ tục ký quỹ hợp đồng xuất khẩu bên mình cần giấy tờ gì đặc biệt",
        )
    ):
        r = _chat(client, f"case14_neg_{i}", msg)
        assert r["mode_used"] == "deterministic_fallback", (msg, r)


def test_case_15_nguoi_gia_does_not_trigger_price_inquiry():
    def chk(t: str) -> bool:
        return _has_price_inquiry(t, normalize_text(t))

    assert chk("Chè yến rong nho có lợi gì cho người già") is False
    assert chk("Chè yến rong nho giá bao nhiêu") is True
    assert chk("chè yến giá sao") is True
    assert chk("che yen cho nguoi gia co tot khong") is False
    assert chk("che yen gia bao nhieu") is True


def test_case_15_turn2_why_suitable_for_elderly_is_grounded(case_client):
    client, db = case_client
    uid = "case15_turn2"

    r1 = _chat(client, uid, "cho anh vài sản phẩm cho người già")
    assert db.get_session(uid)["last_products"], r1

    r2 = _chat(client, uid, "sao các sản phẩm trên phù hợp với người già vậy em")
    low = r2["reply"].lower()
    assert "chưa có thông tin khớp" not in low, r2["reply"]
    assert "yến sấy khô" not in low, r2["reply"]
    assert any(
        k in low for k in ("không đường", "yến chưng", "chè yến", "người lớn tuổi")
    ), r2["reply"]


def test_case_15_turn3_che_yen_rong_nho_benefits_for_elderly(case_client):
    client, _ = case_client
    r = _chat(client, "case15_turn3", "Chè yến rong nho có lợi gì cho người già")
    low = r["reply"].lower()
    assert "chưa có thông tin khớp" not in low, r["reply"]
    assert "yến sấy khô" not in low, r["reply"]
    assert r["mode_used"] != "deterministic_pricing", r
    assert any(k in low for k in ("ăn liền", "bồi bổ", "người lớn tuổi")), r["reply"]
    assert "chữa bệnh" not in low.replace("không phải thuốc chữa bệnh", ""), r["reply"]
