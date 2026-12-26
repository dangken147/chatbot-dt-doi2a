"""TDD tests for Runtime Agent Harness upgrades (Phase 1: Circuit-Breaker, Trace, Offline Safety; Phase 2: Tool Compaction, Stateless L2 Cache)."""

from __future__ import annotations

import asyncio
import time
from pathlib import Path
from typing import Any

import pytest

from app import agent_core
from app.agent_core import AgentCore
from tests.test_qa_9_bugs_fix import _configure_fpt_primary_groq_backup


def test_circuit_breaker_backoff_ladder_half_open_probe_and_recovery(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _configure_fpt_primary_groq_backup(monkeypatch)
    fpt_key = ("https://token-api.fpt.ai/v1", "Qwen4-35B-A3B")
    fpt_mode = {"ok": False}
    fpt_timeouts: list[float] = []

    async def fake_llm(messages, tools, *, model, timeout_sec, base_url="", api_key="", **kw):
        if "token-api.fpt.ai" in base_url:
            fpt_timeouts.append(float(timeout_sec))
            if not fpt_mode["ok"]:
                return {"ok": False, "content": "", "tool_calls": [], "model": model, "status_code": None, "error": "timeout"}
            return {"ok": True, "content": "Dạ FPT hồi phục rồi ạ!", "tool_calls": [], "model": model, "status_code": 200, "error": None}
        return {"ok": True, "content": "Dạ Groq dự phòng ạ!", "tool_calls": [], "model": model, "status_code": 200, "error": None}

    monkeypatch.setattr(agent_core, "call_openai_with_tools", fake_llm)
    core = AgentCore()

    # Failure #1 -> open for ~60s
    res1, fb1 = asyncio.run(core._call_with_failover([{"role": "user", "content": "hi"}], None, deadline=time.perf_counter() + 18.0))
    assert res1["ok"] is True and fb1 is True
    rem1 = agent_core._MODEL_COOLDOWN_UNTIL[fpt_key] - time.monotonic()
    assert 45.0 <= rem1 <= 65.0, f"1st outage should open for 60s, got {rem1:.1f}s"

    # Expire cooldown -> half_open probe with timeout <= 4.0s -> Failure #2 escalates to ~180s
    agent_core._MODEL_COOLDOWN_UNTIL[fpt_key] = time.monotonic() - 1.0
    st_ho = {s["model"]: s for s in agent_core.get_agent_circuit_status()}
    assert st_ho["Qwen4-35B-A3B"]["state"] == "half_open"

    res2, fb2 = asyncio.run(core._call_with_failover([{"role": "user", "content": "hi"}], None, deadline=time.perf_counter() + 18.0))
    assert res2["ok"] is True and fb2 is True
    assert fpt_timeouts[-1] <= 4.05, f"half_open probe must cap timeout <= 4.0s, got {fpt_timeouts[-1]}"
    rem2 = agent_core._MODEL_COOLDOWN_UNTIL[fpt_key] - time.monotonic()
    assert 160.0 <= rem2 <= 185.0, f"2nd consecutive outage should open for 180s, got {rem2:.1f}s"

    # Expire cooldown -> Failure #3 escalates to ~600s
    agent_core._MODEL_COOLDOWN_UNTIL[fpt_key] = time.monotonic() - 1.0
    res3, fb3 = asyncio.run(core._call_with_failover([{"role": "user", "content": "hi"}], None, deadline=time.perf_counter() + 18.0))
    assert res3["ok"] is True and fb3 is True
    rem3 = agent_core._MODEL_COOLDOWN_UNTIL[fpt_key] - time.monotonic()
    assert 580.0 <= rem3 <= 605.0, f"3rd consecutive outage should open for 600s, got {rem3:.1f}s"

    # Expire cooldown + Primary healthy -> half_open probe succeeds -> closed & 0 failures
    agent_core._MODEL_COOLDOWN_UNTIL[fpt_key] = time.monotonic() - 1.0
    fpt_mode["ok"] = True
    res4, fb4 = asyncio.run(core._call_with_failover([{"role": "user", "content": "hi"}], None, deadline=time.perf_counter() + 18.0))
    assert res4["ok"] is True and fb4 is False
    st_after = {s["model"]: s for s in agent_core.get_agent_circuit_status()}
    assert st_after["Qwen4-35B-A3B"]["state"] == "closed"
    assert st_after["Qwen4-35B-A3B"]["consecutive_failures"] == 0
    assert st_after["Qwen4-35B-A3B"]["cooldown_remaining_sec"] == 0


def test_get_agent_circuit_status_and_reset_clears_all_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _configure_fpt_primary_groq_backup(monkeypatch)
    status = agent_core.get_agent_circuit_status()
    assert len(status) >= 2
    assert status[0]["role"] == "primary"
    assert status[0]["model"] == "Qwen4-35B-A3B"
    assert status[0]["state"] == "closed"
    assert any(s["role"] == "backup" and s["model"] == "qwen/qwen3.8-27b" for s in status)

    async def fail_fpt(messages, tools, *, model, timeout_sec, base_url="", api_key="", **kw):
        if "token-api.fpt.ai" in base_url:
            return {"ok": False, "content": "", "tool_calls": [], "model": model, "status_code": 503, "error": "http_503"}
        return {"ok": True, "content": "Dạ ok!", "tool_calls": [], "model": model, "status_code": 200, "error": None}

    monkeypatch.setattr(agent_core, "call_openai_with_tools", fail_fpt)
    asyncio.run(AgentCore()._call_with_failover([{"role": "user", "content": "hi"}], None, deadline=time.perf_counter() + 18.0))
    open_st = {s["model"]: s for s in agent_core.get_agent_circuit_status()}["Qwen4-35B-A3B"]
    assert open_st["state"] == "open"
    assert open_st["last_error"] == "http_503"
    assert open_st["consecutive_failures"] == 1
    assert open_st["cooldown_remaining_sec"] > 0

    agent_core.clear_agent_cooldowns()
    reset_st = {s["model"]: s for s in agent_core.get_agent_circuit_status()}["Qwen4-35B-A3B"]
    assert reset_st["state"] == "closed"
    assert reset_st["consecutive_failures"] == 0
    assert reset_st["cooldown_remaining_sec"] == 0
