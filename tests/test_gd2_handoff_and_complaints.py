"""Hồi quy GĐ2 Bước 4: chuyển nhân viên khi gặp nhân viên, phàn nàn tự nhiên và bot không chắc 2 lần."""

from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

import app.config as cfg
import app.engine as engine_mod
import app.main as main_mod
from app.database import Database
from app.engine import ChatEngine


@pytest.fixture
def handoff_client(tmp_path, monkeypatch):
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

    db = Database(db_path=tmp_path / "gd2_handoff.db")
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


def test_01_natural_delivery_complaints_trigger_handoff_and_ticket(handoff_client):
    client, db = handoff_client

    for idx, msg in enumerate(
        [
            "hàng giao bị vỡ rồi shop ơi, xử lý giúp mình",
            "sao đơn mình giao chậm vậy, làm ăn kỳ vậy",
            "shop giao thiếu hàng rồi kiểm tra giúp chị",
        ]
    ):
        r = _chat(client, f"cmp_{idx}", msg)
        assert r["intent"] == "handoff", r
        assert r["support_saved"] is not None, f"Phải tạo phiếu hỗ trợ cho '{msg}'"
        assert "chuyển cho nhân viên" in r["reply"].lower() or "liên hệ" in r["reply"].lower()

    assert len(db.list_support_tickets()) == 3


def test_02_two_turn_uncertain_fallback_escalates_to_staff_and_ticket(handoff_client):
    client, db = handoff_client
    uid = "uncertain_2t"

    r1 = _chat(client, uid, "bên mình có chứng chỉ xuất khẩu sang Úc không")
    assert r1["mode_used"] == "deterministic_fallback", r1
    assert r1["support_saved"] is None
    assert db.list_support_tickets() == []

    r2 = _chat(client, uid, "ý anh hỏi chứng từ xuất khẩu sang Úc ấy em")
    assert r2["intent"] == "handoff", r2
    assert r2["support_saved"] is not None, r2
    assert "chuyển cho nhân viên" in r2["reply"].lower(), r2
    assert "chưa chắc chắn" in r2["support_saved"]["reason"].lower()


def test_03_explicit_human_handoff_says_transferred_and_saves_ticket(handoff_client):
    client, _ = handoff_client

    r = _chat(client, "human_1", "gặp nhân viên")
    assert r["intent"] == "handoff", r
    assert r["support_saved"] is not None, r
    assert "chuyển cho nhân viên" in r["reply"].lower(), r


def test_04_unbacked_contract_escrow_procedure_never_hallucinates_and_escalates(handoff_client, tmp_path):
    client, db = handoff_client
    profile_path = cfg.DATA_DIR / "company_profile.json"
    profile_path.write_text(
        json.dumps(
            {
                "ten_phap_nhan": "Công ty Cổ phần DT Food",
                "dia_chi": "KCN Đắc Lộc, P. Bắc Nha Trang, Khánh Hòa",
                "gio_lam_viec": "Thứ 2 - Thứ 7",
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    uid = "escrow_trap"
    r1 = _chat(client, uid, "thủ tục ký quỹ hợp đồng xuất khẩu bên mình cần giấy tờ gì đặc biệt")
    assert r1["mode_used"] == "deterministic_fallback", r1
    assert "chưa có thông tin khớp" in r1["reply"].lower(), r1
    assert r1["support_saved"] is None

    r2 = _chat(client, uid, "ý anh hỏi điều khoản bảo lãnh ngân hàng hợp đồng bên em ấy")
    assert r2["intent"] == "handoff", r2
    assert r2["support_saved"] is not None, r2
    assert "chuyển cho nhân viên" in r2["reply"].lower(), r2
    assert len(db.list_support_tickets()) == 1

    assert "hoặc" not in r2["reply"].lower() or r2["reply"].lower().count("hoặc") == 1
    assert "tên sản phẩm" not in r2["reply"].lower()

    r3 = _chat(client, uid, "em kiểm tra giúp anh điều khoản bảo lãnh ngân hàng đó nha")
    assert r3["intent"] == "handoff", r3
    assert r3["mode_used"] == "deterministic_handoff", r3
    assert "chưa có thông tin khớp" not in r3["reply"].lower(), r3
    assert "đã được chuyển cho nhân viên hỗ trợ" in r3["reply"].lower(), r3
    assert r3["support_saved"] is None
    assert len(db.list_support_tickets()) == 1
