"""Hồi quy nén ngữ cảnh: trần lịch sử, trích ngân sách/SĐT/đối tượng, keep_recent lẻ, cấu hình, verifier và API realtime."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import app.config as cfg
import app.main as main_mod
from app.database import Database
from app.engine import ChatEngine
from app.guardrails import compact_session_history, format_compact_summary
from app.llm_client import verify_llm_output


def _history_with_user_text(text: str) -> tuple[list[dict[str, str]], dict, bool]:
    history = [
        {"role": "user", "content": text},
        {"role": "assistant", "content": "dạ"},
        {"role": "user", "content": "tiếp"},
        {"role": "assistant", "content": "dạ 2"},
    ]
    return compact_session_history(history, {}, [], threshold=3, keep_recent=2)


def _slot_from(text: str, key: str):
    _, state, compacted = _history_with_user_text(text)
    assert compacted is True
    return state.get(key)


def test_save_session_preserves_more_than_20_messages_for_high_threshold(tmp_path):
    db = Database(db_path=tmp_path / "session_trim.db")
    history = [
        {"role": "user" if i % 2 == 0 else "assistant", "content": f"tin {i}"}
        for i in range(30)
    ]
    db.save_session(user_id="u_trim", history=history, order_state={})
    assert len(db.get_session("u_trim")["history"]) == 30


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("tầm 300.000đ", "300.000đ"),
        ("ngân sách 1.500.000", "1.500.000đ"),
        ("khoảng 1,5tr", "1.500.000đ"),
        ("dưới 500 nghìn", "500.000đ"),
    ],
)
def test_compact_budget_extracts_accented_vnd_and_millions(text, expected):
    assert _slot_from(f"mình muốn mua {text}", "budget") == expected


def test_compact_phone_ignores_barcodes_and_extracts_valid_10_digit():
    assert _slot_from("mã vạch 8938548844140", "phone") is None
    assert _slot_from("số tài khoản 012345678912", "phone") is None
    assert _slot_from("gọi em 0901.234.567 nhé", "phone") == "0901234567"


def test_compact_audience_hints_avoid_false_substrings():
    assert _slot_from("du lịch châu âu", "audience") is None
    assert _slot_from("cho em xin biểu mẫu", "audience") is None
    assert _slot_from("thử thách quá", "audience") is None
    assert _slot_from("mua cho bé 4 tuổi", "audience") == "trẻ em"
    assert _slot_from("mua biếu sếp", "audience") == "biếu tặng"


def test_compact_odd_keep_recent_and_char_limit_no_deadlock():
    # keep_recent lẻ -> lượt assistant mồ côi ở đầu không được giữ lại.
    history = [
        {"role": "user", "content": "u1"},
        {"role": "assistant", "content": "a1"},
        {"role": "user", "content": "u2"},
        {"role": "assistant", "content": "a2"},
        {"role": "user", "content": "u3"},
        {"role": "assistant", "content": "a3"},
    ]
    kept, _, compacted = compact_session_history(
        history, {}, [], threshold=5, keep_recent=3
    )
    assert compacted is True
    assert kept[0]["role"] == "user"

    # len(history) == threshold == keep_recent nhưng vượt giới hạn ký tự vẫn phải nén.
    huge = "x" * 1000
    big_history = [
        {"role": "user", "content": huge},
        {"role": "assistant", "content": huge},
        {"role": "user", "content": huge},
        {"role": "assistant", "content": huge},
    ]
    kept_big, _, compacted_big = compact_session_history(
        big_history, {}, [], threshold=4, keep_recent=4
    )
    assert compacted_big is True
    assert 0 < len(kept_big) < len(big_history)
    assert kept_big[0]["role"] == "user"


def test_save_env_settings_rejects_keep_gte_threshold(tmp_path, monkeypatch):
    monkeypatch.setattr(cfg, "ENV_PATH", tmp_path / ".env")
    with pytest.raises(ValueError):
        cfg.save_env_settings(
            {"COMPACT_AFTER_MESSAGES": "4", "COMPACT_KEEP_RECENT": "4"}
        )
    assert not (tmp_path / ".env").exists()


def test_verifier_allows_summary_sku_and_llm_summary_omits_phone():
    state = {
        "compacted_count": 3,
        "skus": ["DT-RT100"],
        "budget": "300.000đ",
        "audience": "trẻ em",
        "phone": "0901234567",
    }
    with_phone = format_compact_summary(state)
    without_phone = format_compact_summary(state, include_phone=False)
    assert "SĐT" in with_phone and "0901234567" in with_phone
    assert "SĐT" not in without_phone and "0901234567" not in without_phone

    budget_source = "Ngân sách: 300.000đ | SKU quan tâm: DT-RT100"
    ok, reason = verify_llm_output(
        "Dạ mẫu DT-RT100 giá 120.000đ ạ.",
        allowed_source="SP-01: 120.000đ",
        extra_sku_source="",
        budget_source=budget_source,
    )
    assert ok, reason

    bad, bad_reason = verify_llm_output(
        "Dạ mẫu DT-RT100 giá 999.000đ ạ.",
        allowed_source="SP-01: 120.000đ",
        extra_sku_source="",
        budget_source=budget_source,
    )
    assert not bad
    assert "unverified_number" in bad_reason


@pytest.fixture
def conv_env(tmp_path, monkeypatch):
    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    (data_dir / "bot_identity.json").write_text(
        json.dumps({"brand_name": "", "greeting_text": ""}, ensure_ascii=False),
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
    db = Database(db_path=tmp_path / "context_updates.db")
    monkeypatch.setattr(main_mod, "db", db)
    monkeypatch.setattr(main_mod, "engine", ChatEngine(db))
    monkeypatch.setattr(cfg.settings, "admin_password", "")
    monkeypatch.setattr(cfg.settings, "meta_app_secret", "")
    main_mod._auth_fail_limiter._hits.clear()
    client = TestClient(main_mod.app)
    try:
        yield client, db
    finally:
        client.close()


def test_conversation_updates_returns_context_meter_and_summary(conv_env):
    client, db = conv_env
    db.append_chat_message(
        user_id="u_ctx", channel="web", role="user", message="xin chào"
    )
    db.append_chat_message(
        user_id="u_ctx", channel="web", role="assistant", message="dạ em nghe ạ"
    )
    db.save_session(
        user_id="u_ctx",
        history=[{"role": "user", "content": "xin chào"}],
        order_state={},
        compact_state={
            "compacted_count": 2,
            "skus": ["DT-RT100"],
            "phone": "0901234567",
        },
    )
    data = client.get("/api/conversations/u_ctx/updates?after_id=0").json()
    assert "context_meter" in data
    assert data["context_meter"]["active_messages"] == 1
    assert "compact_summary" in data
    assert "SĐT" in data["compact_summary"]

    detail = client.get("/api/conversations/u_ctx").json()
    assert detail["context_meter"] == data["context_meter"]
