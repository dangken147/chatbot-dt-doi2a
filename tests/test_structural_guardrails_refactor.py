"""Hồi quy refactor cấu trúc: mô tả sản phẩm DB-first, out-of-catalog tự cập nhật, smalltalk hợp nhất, regex khuyến mãi."""

from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

import app.config as cfg
import app.engine as engine_mod
import app.main as main_mod
from app.database import Database
from app.engine import (
    _EXPLICIT_PROMO_CLAIM_RE,
    ChatEngine,
    _describe_product_suitability_fact,
)
from app.guardrails import detect_out_of_catalog_query
from app.pricing import normalize_text


def _env(tmp_path, monkeypatch):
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
    return data_dir


@pytest.fixture
def refactor_client(tmp_path, monkeypatch):
    _env(tmp_path, monkeypatch)
    db = Database(db_path=tmp_path / "structural_refactor.db")
    db.upsert_product(
        {
            "sku": "YC-70",
            "name": "Yến chưng tươi hũ 70ml",
            "category": "Yến chưng tươi",
            "brand": "DTNest",
            "retail_price": 120000,
            "unit": "hũ",
            "active": 1,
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


def test_product_suitability_fact_prefers_db_notes_over_name_heuristics():
    new_line = {
        "sku": "SUP-01",
        "name": "Súp yến đóng lon",
        "category": "Súp yến",
        "retail_price": 90000,
        "target_users": ["nguoi_lon_tuoi"],
        "notes": "Súp yến đóng lon tiện lợi, giữ nguyên sợi yến tươi",
    }
    fact = _describe_product_suitability_fact(new_line)
    assert "Súp yến đóng lon tiện lợi" in fact
    assert "nguoi lon tuoi" in fact

    boilerplate = {
        "sku": "CY-CUP",
        "name": "Chè Yến Rong nho (chén)",
        "category": "Chè yến",
        "retail_price": 175000,
        "target_users": [],
        "notes": "Giá bán trên sàn SieuThiDT.",
    }
    fact2 = _describe_product_suitability_fact(boilerplate)
    assert "dạng chén chè yến ăn liền" in fact2
    assert "SieuThiDT" not in fact2


def test_out_of_catalog_blocks_unlisted_flavors_and_auto_unlocks_when_added():
    identity = {"hotline": "0833 83 11 83"}
    products = [
        {
            "sku": "YC-70",
            "name": "Yến chưng tươi hũ 70ml",
            "category": "Yến chưng tươi",
            "retail_price": 120000,
        }
    ]
    r1 = detect_out_of_catalog_query(
        "shop có bán yến đông trùng hạ thảo không", products, identity
    )
    assert r1 is not None and "đông trùng hạ thảo" in r1.lower()

    r2 = detect_out_of_catalog_query("có yến kỷ tử hạt sen không", products, identity)
    assert r2 is not None
    assert "kỷ tử" in r2.lower() and "hạt sen" in r2.lower()

    che_yen = [
        {
            "sku": "CY-NV1",
            "name": "Chè Yến Ngũ vị (hộp)",
            "category": "Chè yến",
            "retail_price": 100000,
        }
    ]
    assert detect_out_of_catalog_query("chè yến ngũ vị có hạt sen không", che_yen, identity) is None

    unlocked = products + [
        {
            "sku": "Y-DTHT",
            "name": "Yến chưng đông trùng hạ thảo 70ml",
            "category": "Yến chưng tươi",
            "retail_price": 150000,
        }
    ]
    assert (
        detect_out_of_catalog_query(
            "shop có bán yến đông trùng hạ thảo không", unlocked, identity
        )
        is None
    )


def test_unified_smalltalk_handles_both_compliments_and_emotional_chitchat(
    refactor_client,
):
    client, _ = refactor_client

    for msg in ("hôm nay tự dưng thấy mệt mỏi ghê", "em nói chuyện có duyên ghê"):
        r = _chat(client, f"smalltalk_{abs(hash(msg)) % 1000}", msg)
        assert r["intent"] == "greeting_smalltalk", (msg, r)
        low = r["reply"].lower()
        assert "hotline" not in low, (msg, r["reply"])
        assert not __import__("re").search(r"\d{2,3}\.\d{3}", r["reply"]), (msg, r["reply"])
        assert "SKU" not in r["reply"], (msg, r["reply"])

    factual = _chat(client, "factual_1", "thủ tục ký quỹ hợp đồng xuất khẩu")
    assert factual["mode_used"] == "deterministic_fallback", factual

    stray = _chat(client, "stray_1", "25 Nguyễn Huệ, phường Bến Nghé")
    assert stray["mode_used"] == "deterministic_fallback", stray


def test_explicit_promo_claim_regex_matches_general_patterns():
    for sample in ("mua 2 tang 1", "mien phi van chuyen", "giam 20%", "freeship"):
        assert _EXPLICIT_PROMO_CLAIM_RE.search(normalize_text(sample)), sample
    assert not _EXPLICIT_PROMO_CLAIM_RE.search(
        normalize_text("yen chung duong phen 70ml")
    )
