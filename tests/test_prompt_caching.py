"""Kiểm thử 4 tầng Prompt Caching & LLM Efficiency (Static Prefix, Mtime Cache, L2 Cache, Telemetry & Auth)."""

from __future__ import annotations

import asyncio
import base64
import json
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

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
        "last_prefix_chars",
    ):
        llm_client._CACHE_METRICS[k] = 0
    llm_client._CACHE_METRICS["last_prefix_hash"] = ""
    yield
    llm_client.clear_llm_cache()


def _configure_live_openai(monkeypatch: pytest.MonkeyPatch, base_url: str = "http://mock-llm.local/v1") -> None:
    monkeypatch.setattr(cfg.settings, "llm_mode", "live")
    monkeypatch.setattr(cfg.settings, "llm_primary_provider", "openai")
    monkeypatch.setattr(cfg.settings, "llm_fallback_enabled", False)
    monkeypatch.setattr(cfg.settings, "llm_base_url", base_url)
    monkeypatch.setattr(cfg.settings, "llm_api_key", "mock-secret-key")
    monkeypatch.setattr(cfg.settings, "llm_model", "gpt-4o-mini")
    monkeypatch.setattr(cfg.settings, "llm_cache_ttl_sec", 300)


def test_static_prefix_is_byte_identical_across_different_users_and_products(monkeypatch):
    _configure_live_openai(monkeypatch)
    captured: list[dict[str, Any]] = []

    async def fake_post(self, url, headers=None, json=None):
        captured.append({"url": str(url), "json": json})
        msg = (json or {}).get("messages", [{}])[0].get("content", "")
        reply = (
            "Dạ SP-A giá 50.000đ ạ."
            if "SP-A" in msg
            else "Dạ SP-B giá 120.000đ ạ."
        )
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": reply}}]},
            request=httpx.Request("POST", url),
        )

    monkeypatch.setattr(httpx.AsyncClient, "post", fake_post)

    identity = cfg.load_bot_identity()
    sys_prompt = cfg.load_system_prompt()
    expected_prefix, expected_hash = llm_client.build_static_system_prefix(identity, sys_prompt)

    r1, m1 = asyncio.run(
        llm_client.generate_llm_reply(
            "tư vấn SP-A giúp anh",
            "SKU SP-A | Sản phẩm A | Giá lẻ: 50.000đ",
            [],
            "Dạ SP-A giá 50.000đ ạ.",
            customer_pronoun="anh",
            customer_region="bac",
        )
    )
    hash_after_1 = llm_client.get_llm_cache_stats()["last_prefix_hash"]

    r2, m2 = asyncio.run(
        llm_client.generate_llm_reply(
            "tư vấn SP-B giúp chị",
            "SKU SP-B | Sản phẩm B | Giá lẻ: 120.000đ",
            [],
            "Dạ SP-B giá 120.000đ ạ.",
            customer_pronoun="chị",
            customer_region="nam",
        )
    )
    hash_after_2 = llm_client.get_llm_cache_stats()["last_prefix_hash"]

    assert m1 == "live_llm" and "50.000đ" in r1
    assert m2 == "live_llm" and "120.000đ" in r2
    assert len(captured) == 2

    sys_1 = captured[0]["json"]["messages"][0]["content"]
    sys_2 = captured[1]["json"]["messages"][0]["content"]
    assert sys_1.startswith(expected_prefix)
    assert sys_2.startswith(expected_prefix)
    assert sys_1[: len(expected_prefix)] == sys_2[: len(expected_prefix)]
    assert hash_after_1 == expected_hash == hash_after_2
    assert "SKU SP-A" in sys_1 and "SKU SP-B" in sys_2

    # <reminder> gọn, không lặp lại cả khối quy tắc dài đã chuyển vào [QUY TẮC CỐ ĐỊNH]
    user_1 = captured[0]["json"]["messages"][-1]["content"]
    assert "[QUY TẮC CỐ ĐỊNH]" in expected_prefix
    assert "<reminder>" in user_1
    assert "Google Sheet" not in user_1


def test_prompt_cache_key_only_sent_to_openai_official_endpoint(monkeypatch):
    captured: list[dict[str, Any]] = []

    async def fake_post(self, url, headers=None, json=None):
        captured.append({"url": str(url), "json": json})
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": "Dạ SP-01 giá 77.000đ ạ."}}]},
            request=httpx.Request("POST", url),
        )

    monkeypatch.setattr(httpx.AsyncClient, "post", fake_post)

    # 1. Official api.openai.com -> gửi prompt_cache_key
    _configure_live_openai(monkeypatch, base_url="https://api.openai.com/v1")
    _, mode_oa = asyncio.run(
        llm_client.generate_llm_reply(
            "giá rong nho",
            "SKU RN100 | Rong nho 100g | Giá lẻ: 77.000đ",
            [],
            "Dạ SP-01 giá 77.000đ ạ.",
        )
    )
    assert mode_oa == "live_llm"
    assert "prompt_cache_key" in captured[-1]["json"]
    assert captured[-1]["json"]["prompt_cache_key"].startswith("dtfood:")

    # 2. Groq / custom OpenAI-compatible proxy -> KHÔNG gửi prompt_cache_key (tránh HTTP 400)
    _configure_live_openai(monkeypatch, base_url="https://api.groq.com/openai/v1")
    _, mode_groq = asyncio.run(
        llm_client.generate_llm_reply(
            "giá rong nho",
            "SKU RN100 | Rong nho 100g | Giá lẻ: 77.000đ",
            [],
            "Dạ SP-01 giá 77.000đ ạ.",
        )
    )
    assert mode_groq == "live_llm"
    assert "prompt_cache_key" not in captured[-1]["json"]


def test_l2_response_cache_hits_on_repeat_stateless_query_and_invalidates_on_price_or_prompt_change(
    monkeypatch,
):
    _configure_live_openai(monkeypatch)
    calls = 0

    async def fake_post(self, url, headers=None, json=None):
        nonlocal calls
        calls += 1
        sys_txt = (json or {}).get("messages", [{}])[0].get("content", "")
        if "85.000đ" in sys_txt:
            reply = "Dạ rong nho giá mới 85.000đ ạ."
        elif "giao tiếp xã giao" in sys_txt.lower():
            reply = "Dạ em cảm ơn anh nhiều ạ!"
        else:
            reply = "Dạ rong nho giá 77.000đ ạ."
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": reply}}]},
            request=httpx.Request("POST", url),
        )

    monkeypatch.setattr(httpx.AsyncClient, "post", fake_post)

    # 1. Hai lượt single-turn giống hệt -> chỉ gọi provider 1 lần
    r1, m1 = asyncio.run(
        llm_client.generate_llm_reply(
            "Tư vấn rong nho 100g",
            "SKU RN100 | Rong nho 100g | Giá lẻ: 77.000đ",
            [],
            "Dạ rong nho giá 77.000đ ạ.",
        )
    )
    r2, m2 = asyncio.run(
        llm_client.generate_llm_reply(
            "tư vấn rong nho 100g",
            "SKU RN100 | Rong nho 100g | Giá lẻ: 77.000đ",
            [],
            "Dạ rong nho giá 77.000đ ạ.",
        )
    )
    assert calls == 1
    assert r1 == r2 and m1 == m2 == "live_llm"
    st = llm_client.get_llm_cache_stats()
    assert st["l2_hits"] == 1 and st["l2_misses"] == 1

    # 2. Đổi giá trong context_block -> miss cache, gọi provider với giá mới
    r3, m3 = asyncio.run(
        llm_client.generate_llm_reply(
            "tư vấn rong nho 100g",
            "SKU RN100 | Rong nho 100g | Giá lẻ: 85.000đ",
            [],
            "Dạ rong nho giá 85.000đ ạ.",
        )
    )
    assert calls == 2
    assert m3 == "live_llm" and "85.000đ" in r3

    # 3. Đổi system_prompt -> prefix_hash đổi -> miss cache tự động
    monkeypatch.setattr(llm_client, "load_system_prompt", lambda: "System prompt phiên bản mới v2")
    _, m4 = asyncio.run(
        llm_client.generate_llm_reply(
            "tư vấn rong nho 100g",
            "SKU RN100 | Rong nho 100g | Giá lẻ: 77.000đ",
            [],
            "Dạ rong nho giá 77.000đ ạ.",
        )
    )
    assert calls == 3 and m4 == "live_llm"

    # 4. Multi-turn (history != []) luôn bỏ qua L2 cache
    hist = [{"role": "user", "content": "chào shop"}, {"role": "assistant", "content": "Dạ chào anh"}]
    asyncio.run(
        llm_client.generate_llm_reply(
            "tư vấn rong nho 100g",
            "SKU RN100 | Rong nho 100g | Giá lẻ: 77.000đ",
            hist,
            "Dạ rong nho giá 77.000đ ạ.",
        )
    )
    asyncio.run(
        llm_client.generate_llm_reply(
            "tư vấn rong nho 100g",
            "SKU RN100 | Rong nho 100g | Giá lẻ: 77.000đ",
            hist,
            "Dạ rong nho giá 77.000đ ạ.",
        )
    )
    assert calls == 5

    # 5. Smalltalk ("giao tiếp xã giao") luôn bỏ qua L2 cache
    st_ctx = "Ngữ cảnh: Khách đang giao tiếp xã giao ngắn gọn."
    asyncio.run(llm_client.generate_llm_reply("em rep nhanh thế", st_ctx, [], "Dạ em cảm ơn ạ."))
    asyncio.run(llm_client.generate_llm_reply("em rep nhanh thế", st_ctx, [], "Dạ em cảm ơn ạ."))
    assert calls == 7


def test_provider_cached_tokens_telemetry_and_admin_endpoints_auth(monkeypatch):
    _configure_live_openai(monkeypatch, base_url="https://api.openai.com/v1")

    async def fake_post(self, url, headers=None, json=None):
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

    _, mode = asyncio.run(
        llm_client.generate_llm_reply(
            "giá yến chưng",
            "SKU YEN70 | Yến chưng 70ml | Giá lẻ: 50.000đ",
            [],
            "Dạ yến chưng giá 50.000đ ạ.",
        )
    )
    assert mode == "live_llm"
    stats = llm_client.get_llm_cache_stats()
    assert stats["provider_calls"] == 1
    assert stats["provider_prompt_tokens"] == 1200
    assert stats["provider_cached_tokens"] == 900
    assert stats["provider_completion_tokens"] == 60
    assert stats["provider_cache_hit_rate"] == 75.0
    assert stats["l2_size"] == 1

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


def test_l2_edge_cases_diacritics_ttl_zero_expiry_clear_gen_and_pool(monkeypatch, tmp_path):
    _configure_live_openai(monkeypatch)
    calls = 0

    async def fake_post(self, url, headers=None, json=None):
        nonlocal calls
        calls += 1
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": "Dạ rong nho giá 77.000đ ạ."}}]},
            request=httpx.Request("POST", url),
        )

    monkeypatch.setattr(httpx.AsyncClient, "post", fake_post)

    # 1. Bảo toàn dấu tiếng Việt trong L2 key ('có' != 'cô')
    asyncio.run(
        llm_client.generate_llm_reply(
            "có rong nho không",
            "SKU RN100 | Rong nho 100g | Giá lẻ: 77.000đ",
            [],
            "Dạ rong nho giá 77.000đ ạ.",
        )
    )
    asyncio.run(
        llm_client.generate_llm_reply(
            "cô rong nho không",
            "SKU RN100 | Rong nho 100g | Giá lẻ: 77.000đ",
            [],
            "Dạ rong nho giá 77.000đ ạ.",
        )
    )
    assert calls == 2

    # 2. session_summary khác rỗng -> bỏ qua L2 cache
    asyncio.run(
        llm_client.generate_llm_reply(
            "có rong nho không",
            "SKU RN100 | Rong nho 100g | Giá lẻ: 77.000đ",
            [],
            "Dạ rong nho giá 77.000đ ạ.",
            session_summary="Ngân sách: 200k",
        )
    )
    asyncio.run(
        llm_client.generate_llm_reply(
            "có rong nho không",
            "SKU RN100 | Rong nho 100g | Giá lẻ: 77.000đ",
            [],
            "Dạ rong nho giá 77.000đ ạ.",
            session_summary="Ngân sách: 200k",
        )
    )
    assert calls == 4

    # 3. LLM_CACHE_TTL_SEC = 0 tắt hoàn toàn L2 cache
    monkeypatch.setattr(cfg.settings, "llm_cache_ttl_sec", 0)
    assert llm_client.get_llm_cache_stats()["enabled"] is False
    asyncio.run(
        llm_client.generate_llm_reply(
            "có rong nho không",
            "SKU RN100 | Rong nho 100g | Giá lẻ: 77.000đ",
            [],
            "Dạ rong nho giá 77.000đ ạ.",
        )
    )
    assert calls == 5

    # 4. In-flight clear_llm_cache() chặn ghi ngược bản cũ vào L2
    monkeypatch.setattr(cfg.settings, "llm_cache_ttl_sec", 300)
    llm_client.clear_llm_cache()

    async def fake_post_with_clear(self, url, headers=None, json=None):
        llm_client.clear_llm_cache()
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": "Dạ rong nho giá 77.000đ ạ."}}]},
            request=httpx.Request("POST", url),
        )

    monkeypatch.setattr(httpx.AsyncClient, "post", fake_post_with_clear)
    asyncio.run(
        llm_client.generate_llm_reply(
            "giá rong nho",
            "SKU RN100 | Rong nho 100g | Giá lẻ: 77.000đ",
            [],
            "Dạ rong nho giá 77.000đ ạ.",
        )
    )
    assert llm_client.get_llm_cache_stats()["l2_size"] == 0

    # 5. Per-loop keep-alive pool tái sử dụng client và close_llm_http_clients() đóng sạch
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

    # 6. Validate LLM_CACHE_TTL_SEC trong save_env_settings
    monkeypatch.setattr(cfg, "ENV_PATH", tmp_path / ".env")
    for bad in ("-1", "3601", "abc"):
        with pytest.raises(ValueError, match="LLM_CACHE_TTL_SEC"):
            cfg.save_env_settings({"LLM_CACHE_TTL_SEC": bad})
