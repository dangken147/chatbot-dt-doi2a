"""Kiểm thử LLM Telemetry, Agent L2 Cache, Config Mtime Cache, HTTP Keep-Alive Pool & Admin Auth."""

from __future__ import annotations

import asyncio
import base64
import json
import time
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

import app.agent_core as agent_core
import app.config as cfg
import app.llm_client as llm_client
import app.main as main_mod


@pytest.fixture(autouse=True)
def _reset_llm_cache_and_metrics():
    llm_client.clear_llm_cache()
    for k in (
        "l2_hits",
        "l2_misses",
        "provider_calls",
        "provider_prompt_tokens",
        "provider_cached_tokens",
        "provider_completion_tokens",
    ):
        llm_client._CACHE_METRICS[k] = 0
    yield
    llm_client.clear_llm_cache()


def test_provider_cached_tokens_telemetry_and_admin_endpoints_auth(monkeypatch):
    monkeypatch.setattr(cfg.settings, "llm_base_url", "https://api.openai.com/v1")
    monkeypatch.setattr(cfg.settings, "llm_api_key", "mock-secret-key")
    monkeypatch.setattr(cfg.settings, "llm_cache_ttl_sec", 300)

    async def fake_post(self, url, headers=None, json=None, timeout=None):
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "Dạ yến chưng giá 50.000đ ạ."}}],
                "usage": {
                    "prompt_tokens": 1200,
                    "prompt_tokens_details": {"cached_tokens": 900},
                    "completion_tokens": 60,
                },
            },
            request=httpx.Request("POST", url),
        )

    monkeypatch.setattr(httpx.AsyncClient, "post", fake_post)

    res = asyncio.run(
        llm_client.call_openai_with_tools(
            messages=[{"role": "user", "content": "giá yến chưng"}],
            tools=None,
            model="gpt-4o-mini",
            timeout_sec=5.0,
        )
    )
    assert res["ok"] is True
    agent_core._AGENT_L2_CACHE[("k1",)] = (time.monotonic() + 300.0, {"reply": "Dạ giá 50.000đ ạ."})

    stats = llm_client.get_llm_cache_stats()
    assert stats["provider_calls"] == 1
    assert stats["provider_prompt_tokens"] == 1200
    assert stats["provider_cached_tokens"] == 900
    assert stats["provider_completion_tokens"] == 60
    assert stats["provider_cache_hit_rate"] == 75.0
    assert stats["l2_size"] == 1
    assert stats["agent_l2_size"] == 1

    # Kiểm tra Basic Auth cho 2 endpoint admin
    monkeypatch.setattr(cfg.settings, "admin_password", "super-secret-pass")
    client = TestClient(main_mod.app)

    assert client.get("/api/llm-cache/stats").status_code == 401
    assert client.post("/api/llm-cache/clear").status_code == 401

    token = base64.b64encode(b"admin:super-secret-pass").decode("ascii")
    auth_headers = {"Authorization": f"Basic {token}"}

    r_stats = client.get("/api/llm-cache/stats", headers=auth_headers)
    assert r_stats.status_code == 200
    body = r_stats.json()
    assert body["provider_cache_hit_rate"] == 75.0
    assert body["l2_size"] == 1

    r_clear = client.post("/api/llm-cache/clear", headers=auth_headers)
    assert r_clear.status_code == 200
    assert r_clear.json()["ok"] is True
    assert r_clear.json()["stats"]["l2_size"] == 0


def test_config_mtime_cache_reloads_immediately_when_file_changes(tmp_path: Path, monkeypatch):
    data_dir = tmp_path / "data"
    prompts_dir = data_dir / "prompts"
    prompts_dir.mkdir(parents=True)

    id_path = data_dir / "bot_identity.json"
    id_path.write_text(
        json.dumps({"brand_name": "DT Food V1", "tone_style": "thân thiện"}, ensure_ascii=False),
        encoding="utf-8",
    )
    prompt_path = prompts_dir / "v1.txt"
    prompt_path.write_text("Xin chào từ {brand_name} bản 1", encoding="utf-8")

    monkeypatch.setattr(cfg, "DATA_DIR", data_dir)
    monkeypatch.setattr(cfg.settings, "prompt_version_file", prompt_path)
    monkeypatch.setattr(cfg, "_BOT_IDENTITY_CACHE", None)
    monkeypatch.setattr(cfg, "_SYSTEM_PROMPT_CACHE", None)

    id1 = cfg.load_bot_identity()
    assert id1["brand_name"] == "DT Food V1"
    # Mutate bản trả về không được làm hỏng cache bên trong
    id1["brand_name"] = "HACKED"
    assert cfg.load_bot_identity()["brand_name"] == "DT Food V1"
    assert cfg.load_system_prompt() == "Xin chào từ DT Food V1 bản 1"

    # Đổi nội dung bot_identity.json -> tự reload ngay lập tức (kể cả thay đổi size/mtime)
    id_path.write_text(
        json.dumps({"brand_name": "DT Food V2 Updated", "tone_style": "chuyên nghiệp"}, ensure_ascii=False),
        encoding="utf-8",
    )
    assert cfg.load_bot_identity()["brand_name"] == "DT Food V2 Updated"
    assert cfg.load_system_prompt() == "Xin chào từ DT Food V2 Updated bản 1"

    # Đổi nội dung prompt file -> tự reload ngay lập tức
    prompt_path.write_text("Xin chào từ {brand_name} bản 2 đã cập nhật", encoding="utf-8")
    assert cfg.load_system_prompt() == "Xin chào từ DT Food V2 Updated bản 2 đã cập nhật"


def test_http_pool_ttl_zero_and_env_validation(monkeypatch, tmp_path):
    # 1. LLM_CACHE_TTL_SEC = 0 báo enabled=False
    monkeypatch.setattr(cfg.settings, "llm_cache_ttl_sec", 0)
    assert llm_client.get_llm_cache_stats()["enabled"] is False

    # 2. Per-loop keep-alive pool tái sử dụng client và close_llm_http_clients() đóng sạch
    async def _check_pool():
        c1 = llm_client._get_http_client()
        c2 = llm_client._get_http_client()
        assert c1 is c2
        await llm_client.close_llm_http_clients()
        assert c1.is_closed
        c3 = llm_client._get_http_client()
        assert c3 is not c1 and not c3.is_closed
        await llm_client.close_llm_http_clients()

    asyncio.run(_check_pool())

    # 3. Validate LLM_CACHE_TTL_SEC trong save_env_settings
    monkeypatch.setattr(cfg, "ENV_PATH", tmp_path / ".env")
    for bad in ("-1", "3601", "abc"):
        with pytest.raises(ValueError, match="LLM_CACHE_TTL_SEC"):
            cfg.save_env_settings({"LLM_CACHE_TTL_SEC": bad})
