"""Regression & TDD tests for the 9 QA bugs (6 root causes) before 31/12 demo."""

from __future__ import annotations

import asyncio
import time
from pathlib import Path
from typing import Any

import pytest

from app import agent_core, llm_client
from app.agent_core import AgentCore, _build_static_system_prompt
from tests.test_agent_core import _run_turn, _setup_db


def _configure_fpt_primary_groq_backup(monkeypatch: pytest.MonkeyPatch) -> None:
    agent_core.clear_agent_cooldowns()
    monkeypatch.setattr(agent_core.settings, "llm_mode", "live")
    monkeypatch.setattr(agent_core.settings, "llm_fallback_enabled", True)
    monkeypatch.setattr(agent_core.settings, "llm_base_url", "https://token-api.fpt.ai/v1")
    monkeypatch.setattr(agent_core.settings, "llm_api_key", "fpt_key")
    monkeypatch.setattr(agent_core.settings, "llm_model", "Qwen4-35B-A3B")
    monkeypatch.setattr(agent_core.settings, "_raw_llm_agent_model", "")
    monkeypatch.setattr(agent_core.settings, "_raw_llm_fallback_model", "")
    monkeypatch.setattr(agent_core.settings, "llm_backup_base_url", "https://api.groq.com/openai/v1")
    monkeypatch.setattr(agent_core.settings, "llm_backup_api_key", "groq_key")
    monkeypatch.setattr(agent_core.settings, "llm_backup_model", "qwen/qwen3.8-27b")
    monkeypatch.setattr(agent_core.settings, "llm_agent_primary_timeout_sec", 8.0)
    monkeypatch.setattr(agent_core.settings, "llm_agent_fallback_timeout_sec", 4.0)


def test_failover_timeout_sets_180s_cooldown_and_completes_round2_on_backup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _configure_fpt_primary_groq_backup(monkeypatch)
    db = _setup_db(tmp_path)
    session = db.get_session("u_failover_cd")
    calls: list[tuple[str, str]] = []
    groq_round = {"n": 0}

    async def fake_llm(messages, tools, *, model, timeout_sec, base_url="", api_key="", **kw):
        calls.append((base_url, model))
        if "token-api.fpt.ai" in base_url:
            return {
                "ok": False,
                "content": "",
                "tool_calls": [],
                "model": model,
                "status_code": None,
                "error": "timeout",
            }
        groq_round["n"] += 1
        if groq_round["n"] == 1:
            return {
                "ok": True,
                "content": "",
                "tool_calls": [
                    {
                        "id": "c1",
                        "name": "search_products",
                        "arguments": {"query": "DTNest yến chưng không đường 70ml"},
                        "raw_arguments": '{"query": "DTNest yến chưng không đường 70ml"}',
                    }
                ],
                "model": model,
                "status_code": 200,
                "error": None,
            }
        if groq_round["n"] == 2:
            return {
                "ok": True,
                "content": "Dạ DTNest - Yến chưng không đường 70ml có giá 50.000đ ạ.",
                "tool_calls": [],
                "model": model,
                "status_code": 200,
                "error": None,
            }
        return {
            "ok": True,
            "content": "Dạ em chào anh ạ!",
            "tool_calls": [],
            "model": model,
            "status_code": 200,
            "error": None,
        }

    monkeypatch.setattr(agent_core, "call_openai_with_tools", fake_llm)
    core = AgentCore()

    r1 = _run_turn(core, db, session, "DTNest yến chưng không đường hũ 70ml giá bao nhiêu ạ?", turn_id=1)
    assert "50.000đ" in r1["reply"]
    assert "Dạ em gửi các mẫu phù hợp" not in r1["reply"]
    assert r1["mode_used"] == "agent_fallback_model"

    cd_until = agent_core._MODEL_COOLDOWN_UNTIL.get(("https://token-api.fpt.ai/v1", "Qwen4-35B-A3B"), 0.0)
    assert cd_until > time.monotonic() + 150.0

    # Turn 2 during 180s cooldown skips Primary FPT immediately
    r2 = _run_turn(core, db, session, "chào em", turn_id=2)
    assert "chào" in r2["reply"].lower()
    fpt_calls = [c for c in calls if "token-api.fpt.ai" in c[0]]
    assert len(fpt_calls) == 1, f"Primary FPT should be called only once across round1+round2+turn2, got {calls}"


def test_failover_reserves_backup_time_and_isolates_tool_use_failed_per_turn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _configure_fpt_primary_groq_backup(monkeypatch)
    seen_timeouts: list[tuple[str, float]] = []

    async def fake_short_budget(messages, tools, *, model, timeout_sec, base_url="", api_key="", **kw):
        seen_timeouts.append((base_url, float(timeout_sec)))
        if "token-api.fpt.ai" in base_url:
            return {"ok": False, "content": "", "tool_calls": [], "model": model, "status_code": None, "error": "timeout"}
        return {"ok": True, "content": "Dạ ok ạ!", "tool_calls": [], "model": model, "status_code": 200, "error": None}

    monkeypatch.setattr(agent_core, "call_openai_with_tools", fake_short_budget)
    core = AgentCore()
    res, is_fb = asyncio.run(
        core._call_with_failover(
            [{"role": "user", "content": "hi"}],
            None,
            deadline=time.perf_counter() + 3.2,
        )
    )
    assert res["ok"] is True and is_fb is True
    assert seen_timeouts[0][0] == "https://token-api.fpt.ai/v1"
    assert seen_timeouts[0][1] <= 1.6, f"Primary should reserve ~2s for backup, got timeout={seen_timeouts[0][1]}"

    # Part B: tool_use_failed skips model for the rest of the same turn, WITHOUT global cooldown
    _configure_fpt_primary_groq_backup(monkeypatch)
    db = _setup_db(tmp_path)
    session = db.get_session("u_tool_fail")
    calls_b: list[str] = []
    groq_b = {"n": 0}

    async def fake_tool_use_failed(messages, tools, *, model, timeout_sec, base_url="", api_key="", **kw):
        calls_b.append(base_url)
        if "token-api.fpt.ai" in base_url:
            return {
                "ok": False,
                "content": "",
                "tool_calls": [],
                "model": model,
                "status_code": 400,
                "error": "tool_use_failed",
            }
        groq_b["n"] += 1
        if groq_b["n"] == 1:
            return {
                "ok": True,
                "content": "",
                "tool_calls": [
                    {"id": "c1", "name": "search_products", "arguments": {"query": "DTNest yến chưng không đường"}, "raw_arguments": "{}"}
                ],
                "model": model,
                "status_code": 200,
                "error": None,
            }
        return {
            "ok": True,
            "content": "Dạ DTNest - Yến chưng không đường 70ml giá 50.000đ ạ.",
            "tool_calls": [],
            "model": model,
            "status_code": 200,
            "error": None,
        }

    monkeypatch.setattr(agent_core, "call_openai_with_tools", fake_tool_use_failed)
    r_b = _run_turn(core, db, session, "yến không đường giá nhiêu", turn_id=1)
    assert "50.000đ" in r_b["reply"]
    assert calls_b.count("https://token-api.fpt.ai/v1") == 1, f"FPT should be skipped in round 2 of same turn: {calls_b}"
    assert ("https://token-api.fpt.ai/v1", "Qwen4-35B-A3B") not in agent_core._MODEL_COOLDOWN_UNTIL


def test_verifier_word_boundary_allows_yen_khong_and_blocks_real_yen_kho() -> None:
    ok1, r1 = llm_client.verify_agent_reply(
        "Dạ yến chưng là thực phẩm bổ sung dinh dưỡng, yến không phải là thuốc và không chữa được bệnh tiểu đường ạ. Anh/chị nên hỏi ý kiến bác sĩ hoặc nhân viên y tế trước khi dùng nhé!",
        "",
    )
    assert ok1 is True, f"Should allow 'yến không...', got {r1}"

    ok2, r2 = llm_client.verify_agent_reply("Dạ hũ yến thơm nhẹ, yến thôi không pha thêm đường ạ.", "")
    assert ok2 is True, f"Should allow 'yến thơm'/'yến thôi', got {r2}"

    ok_bad1, r_bad1 = llm_client.verify_agent_reply("Dạ bên em bán yến khô nguyên chất ạ.", "")
    assert ok_bad1 is False and "unverified_product_form:yen kho" in r_bad1

    ok_bad2, r_bad2 = llm_client.verify_agent_reply("Dạ bên em có bán tổ yến thô ạ.", "")
    assert ok_bad2 is False and "unverified_product_form" in r_bad2


def test_static_system_prompt_contains_medical_doctor_and_pkd_and_single_sku_rules() -> None:
    prompt = _build_static_system_prompt({"brand_name": "DT Food", "hotline": "0833 83 11 83"}, [])
    low = prompt.lower()
    assert "không thay thế điều trị" in low
    assert "bác sĩ" in low
    assert "phòng kinh doanh" in low
    assert "khu vực" in low
    assert "chỉ gợi ý mẫu khác khi khách yêu cầu" in low

