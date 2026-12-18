"""Hồi quy xưng hô trang trọng "tôi" → "quý khách", phân cấp cụ thể và làm mềm "anh/chị" lặp."""

from __future__ import annotations

import asyncio
import json
import re
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import app.config as cfg
import app.llm_client as llm_client
import app.main as main_mod
from app.database import Database
from app.engine import ChatEngine
from app.pronoun import (
    FORMAL_NEUTRAL_PRONOUN,
    apply_pronoun,
    detect_pronoun_from_text,
    resolve_pronoun,
)


@pytest.fixture()
def api_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    data_dir = tmp_path / "data"
    prompts_dir = data_dir / "prompts"
    prompts_dir.mkdir(parents=True)
    (data_dir / "bot_identity.json").write_text(
        json.dumps(
            {
                "brand_name": "",
                "short_name": "",
                "hotline": "",
                "website": "",
                "tone_style": "",
                "persona_rules": "",
                "greeting_text": "",
            },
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
    env_file = tmp_path / ".env"
    env_file.write_text("LLM_MODE=offline\nADMIN_PASSWORD=\n", encoding="utf-8")
    monkeypatch.setattr(cfg, "DATA_DIR", data_dir)
    monkeypatch.setattr(cfg, "PROMPTS_DIR", prompts_dir)
    monkeypatch.setattr(cfg, "ENV_PATH", env_file)
    monkeypatch.setattr(cfg.settings, "llm_mode", "offline")
    monkeypatch.setattr(cfg.settings, "llm_primary_provider", "openai")
    monkeypatch.setattr(cfg.settings, "llm_fallback_enabled", False)
    monkeypatch.setattr(cfg.settings, "admin_password", "")
    monkeypatch.setattr(cfg.settings, "prompt_version_file", None)

    db = Database(db_path=tmp_path / "pronoun_test.db")
    engine = ChatEngine(db)
    monkeypatch.setattr(main_mod, "db", db)
    monkeypatch.setattr(main_mod, "engine", engine)
    main_mod._auth_fail_limiter._hits.clear()
    main_mod._chat_rate_limiter._hits.clear()
    client = TestClient(main_mod.app)
    try:
        yield client, db
    finally:
        client.close()


def test_detect_formal_toi_and_homonym_guards():
    assert detect_pronoun_from_text("Tôi muốn mua 2 hũ yến") == FORMAL_NEUTRAL_PRONOUN
    assert detect_pronoun_from_text("Cho tôi xem giá SP-01") == FORMAL_NEUTRAL_PRONOUN
    assert detect_pronoun_from_text("Gửi báo giá của tôi qua Zalo") == FORMAL_NEUTRAL_PRONOUN
    assert detect_pronoun_from_text("toi muon dat hang") == FORMAL_NEUTRAL_PRONOUN

    for msg in (
        "tối nay shop có mở cửa không",
        "giao tới Nha Trang mấy ngày",
        "tội nghiệp shop quá",
        "tỏi đen có tốt không",
        "buoi toi",
        "giao toi",
        "mình muốn mua",
        "tui lấy 2 gói",
    ):
        assert detect_pronoun_from_text(msg) == "", f"Nhầm đại từ cho '{msg}'"


def test_detect_verb_object_pronoun_and_proxy_guard():
    assert detect_pronoun_from_text("lấy chị 6 gói Okinawa rong nho tách nước 100g") == "chị"
    assert detect_pronoun_from_text("đặt anh 2 hộp chè yến") == "anh"
    assert detect_pronoun_from_text("lấy tôi 2 gói rong nho") == FORMAL_NEUTRAL_PRONOUN
    assert detect_pronoun_from_text("lấy cho chị mình 2 gói") == ""


def test_resolve_pronoun_specificity_hierarchy():
    assert resolve_pronoun(FORMAL_NEUTRAL_PRONOUN, "", "Trần Văn Nam") == "anh"
    assert resolve_pronoun("chị", "Tôi ở Nha Trang") == "chị"
    assert resolve_pronoun("chị", "gọi tôi là quý khách") == FORMAL_NEUTRAL_PRONOUN
    assert resolve_pronoun("", "tôi là nam") == "anh"


def test_apply_pronoun_quy_khach_and_soften_repeated_anh_chi():
    formal = apply_pronoun("Dạ em chào anh/chị ạ!", FORMAL_NEUTRAL_PRONOUN, "nam")
    assert formal == "Dạ em chào quý khách ạ!"
    assert "con" not in formal.split()
    assert "cháu" not in formal.split()

    reply = (
        "Dạ chào anh/chị. Anh/chị nhắn em địa chỉ nhé. "
        "Em gửi báo giá cho anh/chị ạ. Em cảm ơn anh/chị."
    )
    out = apply_pronoun(reply, "")
    assert out.startswith("Dạ chào anh/chị.")
    assert "Anh/chị nhắn" not in out
    assert "Mình nhắn" in out
    assert "cho anh/chị" in out
    assert "cảm ơn anh/chị" in out

    possessive = apply_pronoun("Em xác nhận lại thông tin của anh/chị nhé.", "")
    assert "của anh/chị" in possessive


def test_chat_api_and_profile_patch_support_quy_khach_and_name_upgrade(api_env):
    client, db = api_env
    db.upsert_product({"sku": "SP-01", "name": "Yến Chưng Tươi", "retail_price": 120000})
    uid = "formal_pronoun_u1"

    r1 = client.post(
        "/api/chat",
        json={"user_id": uid, "message": "Tôi muốn xem giá SP-01"},
    ).json()
    assert r1["customer_pronoun"] == FORMAL_NEUTRAL_PRONOUN
    assert "anh/chị" not in r1["reply"].lower()

    client.post("/api/chat", json={"user_id": uid, "message": "Đặt hàng SP-01"})
    r3 = client.post("/api/chat", json={"user_id": uid, "message": "Trần Văn Nam"}).json()
    assert r3["customer_pronoun"] == "anh"

    patch_uid = "formal_pronoun_patch"
    patch_res = client.patch(
        f"/api/conversations/{patch_uid}/profile",
        json={"customer_pronoun": FORMAL_NEUTRAL_PRONOUN},
    )
    assert patch_res.status_code == 200
    assert patch_res.json()["customer_pronoun"] == FORMAL_NEUTRAL_PRONOUN
    assert (
        client.get(f"/api/conversations/{patch_uid}").json()["customer_pronoun"]
        == FORMAL_NEUTRAL_PRONOUN
    )


def test_llm_prompt_guardrails_for_quy_khach_and_unknown(api_env, monkeypatch):
    q_formal = llm_client.build_upbase_question(
        "Tôi muốn mua yến",
        "SP-01: 120.000đ",
        "Dạ SP-01 giá 120.000đ ạ.",
        customer_pronoun=FORMAL_NEUTRAL_PRONOUN,
    )
    assert 'Gọi khách là "quý khách"' in q_formal
    assert 'không dùng "anh/chị" hay "bạn"' in q_formal

    q_unknown = llm_client.build_upbase_question(
        "Shop ơi",
        "SP-01: 120.000đ",
        "Dạ SP-01 giá 120.000đ ạ.",
        customer_pronoun="",
    )
    assert "Chưa rõ giới tính khách" in q_unknown
    assert 'tuyệt đối không tự đoán "anh", "chị" hay "bạn"' in q_unknown

    captured: list[list[dict[str, str]]] = []

    async def fake_openai(messages):
        captured.append(messages)
        return "Dạ em tư vấn ạ."

    monkeypatch.setattr(llm_client, "_call_openai_chat", fake_openai)
    monkeypatch.setattr(cfg.settings, "llm_mode", "live")
    monkeypatch.setattr(cfg.settings, "llm_base_url", "https://fake.local/v1")
    monkeypatch.setattr(cfg.settings, "llm_api_key", "fake-key")
    monkeypatch.setattr(cfg.settings, "llm_primary_provider", "openai")
    monkeypatch.setattr(cfg.settings, "llm_fallback_enabled", False)

    asyncio.run(
        llm_client.generate_llm_reply(
            "Tôi muốn mua yến",
            "SP-01: 120.000đ",
            [],
            "Dạ SP-01 giá 120.000đ ạ.",
            customer_pronoun=FORMAL_NEUTRAL_PRONOUN,
        )
    )
    formal_reminder = captured[-1][-1]["content"]
    assert 'gọi khách là "quý khách"' in formal_reminder
    assert 'không dùng "anh/chị" hay "bạn"' in formal_reminder

    asyncio.run(
        llm_client.generate_llm_reply(
            "Shop ơi",
            "SP-01: 120.000đ",
            [],
            "Dạ SP-01 giá 120.000đ ạ.",
            customer_pronoun="",
        )
    )
    unknown_reminder = captured[-1][-1]["content"]
    assert "chưa rõ giới tính khách" in unknown_reminder
    assert 'tuyệt đối không tự đoán "anh", "chị" hay "bạn"' in unknown_reminder


def test_index_html_pronoun_dropdown_includes_quy_khach():
    html = (Path(__file__).resolve().parent.parent / "static" / "index.html").read_text(
        encoding="utf-8"
    )
    assert 'const pOpts = ["anh/chị", "quý khách", "anh", "chị", "cô", "chú", "bác"]' in html
    dangerous = re.findall(
        r"""(?:onclick|onchange|oninput|ontoggle)="[^"]*\$\{esc\(""", html
    )
    assert dangerous == [], f"Phát hiện inline JS handler chứa esc(): {dangerous}"
