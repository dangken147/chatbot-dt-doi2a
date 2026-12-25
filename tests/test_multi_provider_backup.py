"""Tests cho failover đa provider: FPT Qwen4-35B-A3B (Primary) -> Groq (Backup) -> Upbase & bảo toàn Vision Groq."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from app import agent_core, config, llm_client, main, vision
from app.agent_core import AgentCore
from app.config import Settings
from tests.test_agent_core import _run_turn, _setup_db


class _FakeResponse:
    def __init__(self, status_code: int, body: Any, headers: dict[str, str] | None = None) -> None:
        self.status_code = status_code
        self._body = body
        self.headers = headers or {}
        self.text = json.dumps(body, ensure_ascii=False) if isinstance(body, (dict, list)) else str(body)

    def json(self) -> Any:
        return self._body

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            req = httpx.Request("POST", "https://example.invalid/v1/chat/completions")
            resp = httpx.Response(self.status_code, request=req, json=self._body if isinstance(self._body, dict) else None, headers=self.headers)
            raise httpx.HTTPStatusError("mock error", request=req, response=resp)


def test_unwrap_openai_payload_flat_and_data_envelope() -> None:
    flat = {"choices": [{"message": {"content": "OK"}}]}
    assert llm_client._unwrap_openai_payload(flat) == flat

    wrapped = {"code": 200, "data": {"choices": [{"message": {"content": "Wrapped"}}], "usage": {"prompt_tokens": 10}}}
    unwrapped = llm_client._unwrap_openai_payload(wrapped)
    assert unwrapped["choices"][0]["message"]["content"] == "Wrapped"
    assert unwrapped["usage"]["prompt_tokens"] == 10

    assert llm_client._unwrap_openai_payload(["bad"]) == {}


def test_disable_thinking_flag_only_sent_for_fpt_qwen(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(llm_client.settings, "llm_base_url", "https://token-api.fpt.ai/v1")

    fpt_payload = llm_client.build_llm_payload(
        model="Qwen4-35B-A3B",
        messages=[{"role": "user", "content": "OK"}],
        base_url="https://token-api.fpt.ai/v1",
    )
    assert fpt_payload.get("chat_template_kwargs") == {"enable_thinking": False}
    assert "reasoning_effort" not in fpt_payload

    groq_gpt_payload = llm_client.build_llm_payload(
        model="openai/gpt-oss-120b",
        messages=[{"role": "user", "content": "OK"}],
        base_url="https://api.groq.com/openai/v1",
    )
    assert "chat_template_kwargs" not in groq_gpt_payload
    assert groq_gpt_payload.get("reasoning_effort") == "low"

    groq_qwen_payload = llm_client.build_llm_payload(
        model="qwen/qwen3.8-27b",
        messages=[{"role": "user", "content": "OK"}],
        base_url="https://api.groq.com/openai/v1",
    )
    assert "chat_template_kwargs" not in groq_qwen_payload


def test_agent_core_cross_provider_failover_fpt_to_groq(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    agent_core.clear_agent_cooldowns()
    monkeypatch.setattr(agent_core.settings, "llm_mode", "live")
    monkeypatch.setattr(agent_core.settings, "llm_fallback_enabled", True)
    monkeypatch.setattr(agent_core.settings, "llm_base_url", "https://token-api.fpt.ai/v1")
    monkeypatch.setattr(agent_core.settings, "llm_api_key", "fpt_test_key")
    monkeypatch.setattr(agent_core.settings, "llm_model", "Qwen4-35B-A3B")
    monkeypatch.setattr(agent_core.settings, "_raw_llm_agent_model", "")
    monkeypatch.setattr(agent_core.settings, "_raw_llm_fallback_model", "")
    monkeypatch.setattr(agent_core.settings, "llm_backup_base_url", "https://api.groq.com/openai/v1")
    monkeypatch.setattr(agent_core.settings, "llm_backup_api_key", "gsk_backup_test")
    monkeypatch.setattr(agent_core.settings, "llm_backup_model", "openai/gpt-oss-120b")
    monkeypatch.setattr(agent_core.settings, "llm_agent_primary_timeout_sec", 6.0)
    monkeypatch.setattr(agent_core.settings, "llm_agent_fallback_timeout_sec", 4.0)

    recorded_calls: list[dict[str, Any]] = []

    class _MockClient:
        async def post(self, url: str, headers: dict[str, str], json: dict[str, Any], timeout: float = 4.0) -> _FakeResponse:
            recorded_calls.append({"url": url, "auth": headers.get("Authorization"), "json": json})
            if "token-api.fpt.ai" in url:
                return _FakeResponse(429, {"error": {"message": "rate limit"}}, headers={"retry-after": "3"})
            return _FakeResponse(
                200,
                {
                    "data": {
                        "choices": [
                            {
                                "message": {
                                    "role": "assistant",
                                    "content": "Dạ em chào anh, anh cần em tư vấn dòng yến hay rong nho bên em ạ?",
                                }
                            }
                        ]
                    }
                },
            )

    monkeypatch.setattr(llm_client, "_get_http_client", lambda: _MockClient())
    db = _setup_db(tmp_path)
    session = db.get_session("u_failover")

    res = _run_turn(AgentCore(), db, session, "chào em nha")
    assert res["mode_used"] == "agent_fallback_model"
    assert "chào anh" in res["reply"].lower()
    assert len(recorded_calls) == 2

    fpt_call, groq_call = recorded_calls
    assert fpt_call["url"] == "https://token-api.fpt.ai/v1/chat/completions"
    assert fpt_call["auth"] == "Bearer fpt_test_key"
    assert fpt_call["json"].get("chat_template_kwargs") == {"enable_thinking": False}

    assert groq_call["url"] == "https://api.groq.com/openai/v1/chat/completions"
    assert groq_call["auth"] == "Bearer gsk_backup_test"
    assert groq_call["json"]["model"] == "openai/gpt-oss-120b"
    assert "chat_template_kwargs" not in groq_call["json"]


def test_agent_core_fails_over_on_empty_200_thinking_response(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    agent_core.clear_agent_cooldowns()
    monkeypatch.setattr(agent_core.settings, "llm_mode", "live")
    monkeypatch.setattr(agent_core.settings, "llm_fallback_enabled", True)
    monkeypatch.setattr(agent_core.settings, "llm_base_url", "https://token-api.fpt.ai/v1")
    monkeypatch.setattr(agent_core.settings, "llm_api_key", "fpt_test_key")
    monkeypatch.setattr(agent_core.settings, "llm_model", "Qwen4-35B-A3B")
    monkeypatch.setattr(agent_core.settings, "_raw_llm_agent_model", "")
    monkeypatch.setattr(agent_core.settings, "llm_backup_base_url", "https://api.groq.com/openai/v1")
    monkeypatch.setattr(agent_core.settings, "llm_backup_api_key", "gsk_backup_test")
    monkeypatch.setattr(agent_core.settings, "llm_backup_model", "openai/gpt-oss-120b")

    class _MockEmptyFptClient:
        async def post(self, url: str, headers: dict[str, str], json: dict[str, Any], timeout: float = 4.0) -> _FakeResponse:
            if "token-api.fpt.ai" in url:
                return _FakeResponse(200, {"choices": [{"message": {"role": "assistant", "content": ""}}]})
            return _FakeResponse(
                200,
                {"choices": [{"message": {"role": "assistant", "content": "Dạ em có thể hỗ trợ anh tìm sản phẩm phù hợp ạ!"}}]},
            )

    monkeypatch.setattr(llm_client, "_get_http_client", lambda: _MockEmptyFptClient())
    db = _setup_db(tmp_path)
    res = _run_turn(AgentCore(), db, db.get_session("u_empty"), "xin chào")
    assert res["mode_used"] == "agent_fallback_model"
    assert "hỗ trợ" in res["reply"].lower()


def test_agent_core_runs_with_backup_only_when_primary_missing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    agent_core.clear_agent_cooldowns()
    monkeypatch.setattr(agent_core.settings, "llm_mode", "live")
    monkeypatch.setattr(agent_core.settings, "llm_base_url", "")
    monkeypatch.setattr(agent_core.settings, "llm_api_key", "")
    monkeypatch.setattr(agent_core.settings, "llm_model", "")
    monkeypatch.setattr(agent_core.settings, "_raw_llm_agent_model", "")
    monkeypatch.setattr(agent_core.settings, "llm_backup_base_url", "https://api.groq.com/openai/v1")
    monkeypatch.setattr(agent_core.settings, "llm_backup_api_key", "gsk_only")
    monkeypatch.setattr(agent_core.settings, "llm_backup_model", "openai/gpt-oss-120b")

    async def fake_tools(messages, tools, *, model, timeout_sec, base_url="", api_key="", **kw):
        assert base_url == "https://api.groq.com/openai/v1"
        assert api_key == "gsk_only"
        assert model == "openai/gpt-oss-120b"
        return {"ok": True, "content": "Dạ em chào anh ạ!", "tool_calls": [], "model": model, "status_code": 200, "error": None}

    monkeypatch.setattr(agent_core, "call_openai_with_tools", fake_tools)
    db = _setup_db(tmp_path)
    res = _run_turn(AgentCore(), db, db.get_session("u_bk_only"), "chào em")
    assert res["mode_used"] == "agent_live"
    assert "chào anh" in res["reply"].lower()


def test_generate_llm_reply_three_tier_failover(monkeypatch: pytest.MonkeyPatch) -> None:
    llm_client.clear_llm_cache()
    monkeypatch.setattr(llm_client.settings, "llm_mode", "live")
    monkeypatch.setattr(llm_client.settings, "llm_primary_provider", "openai")
    monkeypatch.setattr(llm_client.settings, "llm_fallback_enabled", True)
    monkeypatch.setattr(llm_client.settings, "llm_base_url", "https://token-api.fpt.ai/v1")
    monkeypatch.setattr(llm_client.settings, "llm_api_key", "fpt_k")
    monkeypatch.setattr(llm_client.settings, "llm_model", "Qwen4-35B-A3B")
    monkeypatch.setattr(llm_client.settings, "llm_backup_base_url", "https://api.groq.com/openai/v1")
    monkeypatch.setattr(llm_client.settings, "llm_backup_api_key", "gsk_k")
    monkeypatch.setattr(llm_client.settings, "llm_backup_model", "openai/gpt-oss-120b")
    monkeypatch.setattr(llm_client.settings, "upbase_base_url", "https://ai.upbase.vn/v1")
    monkeypatch.setattr(llm_client.settings, "upbase_api_key", "up_k")

    assert llm_client.settings.active_provider_order() == ["openai", "openai_backup", "upbase"]

    # Case 1: Primary fails -> Backup rescues
    calls: list[str] = []

    async def fake_openai_chat(messages, *, base_url="", api_key="", model=""):
        url = base_url or llm_client.settings.llm_base_url
        calls.append(url)
        if "token-api.fpt.ai" in url:
            return None
        return "Dạ KhaNest Yến chưng đường phèn 70ml có giá 41.000đ ạ."

    async def fake_upbase(q: str):
        calls.append("upbase")
        return "Dạ KhaNest 70ml giá 41.000đ ạ."

    monkeypatch.setattr(llm_client, "_call_openai_chat", fake_openai_chat)
    monkeypatch.setattr(llm_client, "_call_upbase_chat", fake_upbase)

    reply, mode = asyncio.run(
        llm_client.generate_llm_reply(
            user_message="giá yến đường phèn",
            context_block="KhaNest Yến chưng đường phèn 70ml: 41.000đ",
            history=[],
            draft_answer="Dạ KhaNest Yến chưng đường phèn 70ml có giá 41.000đ ạ.",
        )
    )
    assert mode == "live_llm_fallback"
    assert "41.000đ" in reply
    assert calls == ["https://token-api.fpt.ai/v1", "https://api.groq.com/openai/v1"]

    # Case 2: Both Primary and Backup fail -> Upbase rescues
    calls.clear()

    async def fake_both_fail(*a, **kw):
        calls.append(kw.get("base_url") or llm_client.settings.llm_base_url)
        return None

    monkeypatch.setattr(llm_client, "_call_openai_chat", fake_both_fail)
    reply2, mode2 = asyncio.run(
        llm_client.generate_llm_reply(
            user_message="giá yến đường phèn",
            context_block="KhaNest Yến chưng đường phèn 70ml: 41.000đ",
            history=[],
            draft_answer="Dạ KhaNest Yến chưng đường phèn 70ml có giá 41.000đ ạ.",
        )
    )
    assert mode2 == "live_llm_fallback"
    assert "41.000đ" in reply2
    assert calls == ["https://token-api.fpt.ai/v1", "https://api.groq.com/openai/v1", "upbase"]


def test_groq_vision_preserved_when_fpt_primary_and_groq_backup(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(vision.settings, "llm_base_url", "https://token-api.fpt.ai/v1")
    monkeypatch.setattr(vision.settings, "llm_api_key", "fpt_key")
    monkeypatch.setattr(vision.settings, "llm_backup_base_url", "https://api.groq.com/openai/v1")
    monkeypatch.setattr(vision.settings, "llm_backup_api_key", "gsk_vision_secret")
    monkeypatch.setattr(vision.settings, "vision_provider", "auto")
    monkeypatch.setattr(vision.settings, "vision_api_key", "")
    monkeypatch.setattr(vision.settings, "vision_base_url", "")
    monkeypatch.setattr(vision.settings, "vision_model", "qwen/qwen3.8-27b")

    assert vision.settings.groq_credentials == ("https://api.groq.com/openai/v1", "gsk_vision_secret")
    assert vision.settings.has_groq_vision_config is True
    assert vision.settings.effective_vision_provider == "groq"
    assert vision.settings.has_vision_config is True

    captured: dict[str, Any] = {}

    class _FakeVisionHttpClient:
        def __init__(self, *a, **kw) -> None:
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

        async def post(self, url: str, headers: dict[str, str], json: dict[str, Any]):
            captured["url"] = url
            captured["auth"] = headers.get("Authorization")
            return _FakeResponse(
                200,
                {
                    "data": {
                        "choices": [
                            {
                                "message": {
                                    "content": '{"is_product_photo": true, "ocr_text": "KhaNest 70ml", "brand": "KhaNest", "product_name": "Yến chưng", "volume": "70ml", "barcode": "", "confidence": "high"}'
                                }
                            }
                        ]
                    }
                },
            )

    monkeypatch.setattr(vision.httpx, "AsyncClient", _FakeVisionHttpClient)
    out = asyncio.run(
        vision._extract_with_openai_compatible(
            "data:image/png;base64,iVBORw0KGgo=", "ảnh yến", "qwen/qwen3.8-27b", provider="groq"
        )
    )
    assert out["ok"] is True
    assert out["brand"] == "KhaNest"
    assert captured["url"] == "https://api.groq.com/openai/v1/chat/completions"
    assert captured["auth"] == "Bearer gsk_vision_secret"


def test_settings_api_backup_fields_masking_and_test_llm_backup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    tmp_env = tmp_path / ".env"
    tmp_env.write_text("LLM_MODE=live\nLLM_PRIMARY_PROVIDER=openai\n", encoding="utf-8")
    monkeypatch.setattr(config, "ENV_PATH", tmp_env)
    monkeypatch.delenv("ADMIN_PASSWORD", raising=False)
    monkeypatch.setattr(main.settings, "admin_password", "")

    # Giữ lại os.environ sạch sau khi test xong
    orig_env = {
        k: config.os.environ.get(k)
        for k in ("LLM_BACKUP_BASE_URL", "LLM_BACKUP_API_KEY", "LLM_BACKUP_MODEL")
    }
    try:
        with TestClient(main.app) as client:
            put_res = client.put(
                "/api/settings",
                json={
                    "LLM_BACKUP_BASE_URL": "https://api.groq.com/openai/v1",
                    "LLM_BACKUP_API_KEY": "gsk_secret_backup_9999",
                    "LLM_BACKUP_MODEL": "openai/gpt-oss-120b",
                },
            )
            assert put_res.status_code == 200
            body = put_res.json()
            assert body["LLM_BACKUP_BASE_URL"] == "https://api.groq.com/openai/v1"
            assert body["LLM_BACKUP_MODEL"] == "openai/gpt-oss-120b"
            assert body["LLM_BACKUP_API_KEY_SET"] is True
            assert "••••" in body["LLM_BACKUP_API_KEY"]
            assert "gsk_secret_backup_9999" not in json.dumps(body)
            assert body["HAS_GROQ_VISION"] is True

            async def fake_probe_backup():
                return {"ok": True, "provider": "openai_backup", "mode": "live_llm_fallback", "message": "Backup OK"}

            async def fake_probe_primary():
                return {"ok": True, "provider": "openai", "mode": "live_llm", "message": "Primary OK"}

            async def fake_probe_upbase():
                return {"ok": False, "provider": "upbase", "mode": "offline_hybrid", "message": "Upbase off"}

            monkeypatch.setattr(main, "_probe_backup_openai_conn", fake_probe_backup)
            monkeypatch.setattr(main, "_probe_openai_conn", fake_probe_primary)
            monkeypatch.setattr(main, "_probe_upbase_conn", fake_probe_upbase)

            r_bk = client.post("/api/settings/test-llm?provider=openai_backup")
            assert r_bk.status_code == 200
            assert r_bk.json()["ok"] is True
            assert r_bk.json()["provider"] == "openai_backup"

            r_all = client.post("/api/settings/test-llm?provider=all")
            assert r_all.status_code == 200
            assert r_all.json()["ok"] is True
            assert "openai_backup" in r_all.json()["results"]
    finally:
        for k, v in orig_env.items():
            if v is None:
                config.os.environ.pop(k, None)
            else:
                config.os.environ[k] = v
        config.ENV_PATH = config.BASE_DIR / ".env"
        config.settings.reload()
