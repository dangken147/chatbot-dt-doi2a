"""Tests for Task 1: Agent config defaults, OpenAI native tool-calling client, and tiered verifier."""

from __future__ import annotations

import asyncio
import json
from typing import Any

import httpx
import pytest

from app import config as config_mod
from app import llm_client


class _FakeResponse:
    def __init__(self, status_code: int, payload: dict[str, Any]) -> None:
        self.status_code = status_code
        self._payload = payload
        self.text = json.dumps(payload, ensure_ascii=False)
        self.request = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")

    def json(self) -> dict[str, Any]:
        return self._payload

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise httpx.HTTPStatusError(
                f"HTTP {self.status_code}",
                request=self.request,
                response=httpx.Response(self.status_code, text=self.text, request=self.request),
            )


class _FakeAsyncClient:
    def __init__(self, response: _FakeResponse) -> None:
        self._response = response
        self.calls: list[dict[str, Any]] = []

    async def post(self, url: str, headers: dict[str, str] | None = None, json: dict[str, Any] | None = None, timeout: Any = None):
        self.calls.append({"url": url, "headers": headers, "json": json, "timeout": timeout})
        return self._response


def test_settings_defaults_for_groq_agent_and_debounce(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_BASE_URL", "https://api.groq.com/openai/v1")
    monkeypatch.setenv("LLM_MODEL", "openai/gpt-oss-120b")
    monkeypatch.delenv("LLM_AGENT_MODEL", raising=False)
    monkeypatch.delenv("LLM_FALLBACK_MODEL", raising=False)
    monkeypatch.delenv("LLM_AGENT_PRIMARY_TIMEOUT_SEC", raising=False)
    monkeypatch.delenv("LLM_AGENT_FALLBACK_TIMEOUT_SEC", raising=False)
    monkeypatch.delenv("WEBHOOK_DEBOUNCE_SEC", raising=False)
    monkeypatch.delenv("WEBHOOK_DEBOUNCE_MAX_SEC", raising=False)
    monkeypatch.setattr(config_mod, "load_dotenv", lambda *a, **kw: None)

    s = config_mod.Settings()
    assert s.llm_agent_model == "openai/gpt-oss-120b"
    assert len(s.llm_fallback_models) >= 2
    assert s.llm_fallback_model != s.llm_agent_model
    assert s.llm_agent_primary_timeout_sec == 4.0
    assert s.llm_agent_fallback_timeout_sec == 3.0
    assert s.webhook_debounce_sec == 2.8
    assert s.webhook_debounce_max_sec == 7.0


def test_call_openai_with_tools_parses_multiple_tool_calls(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_payload = {
        "choices": [
            {
                "message": {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {
                                "name": "search_products",
                                "arguments": json.dumps({"audience": "tre em"}),
                            },
                        },
                        {
                            "id": "call_2",
                            "type": "function",
                            "function": {
                                "name": "lookup_knowledge",
                                "arguments": json.dumps({"query": "phi ship"}),
                            },
                        },
                    ],
                }
            }
        ],
        "usage": {"prompt_tokens": 120, "completion_tokens": 40},
    }
    fake_client = _FakeAsyncClient(_FakeResponse(200, fake_payload))
    monkeypatch.setattr(llm_client, "_get_http_client", lambda: fake_client)
    monkeypatch.setattr(llm_client.settings, "llm_base_url", "https://api.groq.com/openai/v1")
    monkeypatch.setattr(llm_client.settings, "llm_api_key", "gsk_test_key")

    res = asyncio.run(
        llm_client.call_openai_with_tools(
            messages=[{"role": "user", "content": "cho bé 5 tuổi và phí ship"}],
            tools=[{"type": "function", "function": {"name": "search_products", "parameters": {"type": "object"}}}],
            model="llama-3.3-70b-versatile",
            timeout_sec=4.0,
        )
    )
    assert res["ok"] is True
    assert res["error"] is None
    assert len(res["tool_calls"]) == 2
    assert res["tool_calls"][0]["id"] == "call_1"
    assert res["tool_calls"][0]["name"] == "search_products"
    assert res["tool_calls"][0]["arguments"] == {"audience": "tre em"}
    assert res["tool_calls"][1]["name"] == "lookup_knowledge"
    assert res["tool_calls"][1]["arguments"] == {"query": "phi ship"}
    assert fake_client.calls[0]["json"]["tool_choice"] == "auto"


def test_call_openai_with_tools_reports_400_tool_use_failed(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_payload = {
        "error": {
            "message": "Failed to call a function.",
            "type": "invalid_request_error",
            "code": "tool_use_failed",
        }
    }
    fake_client = _FakeAsyncClient(_FakeResponse(400, fake_payload))
    monkeypatch.setattr(llm_client, "_get_http_client", lambda: fake_client)
    monkeypatch.setattr(llm_client.settings, "llm_base_url", "https://api.groq.com/openai/v1")
    monkeypatch.setattr(llm_client.settings, "llm_api_key", "gsk_test_key")

    res = asyncio.run(
        llm_client.call_openai_with_tools(
            messages=[{"role": "user", "content": "test"}],
            tools=[{"type": "function", "function": {"name": "search_products", "parameters": {"type": "object"}}}],
            model="llama-3.3-70b-versatile",
            timeout_sec=4.0,
        )
    )
    assert res["ok"] is False
    assert res["status_code"] == 400
    assert res["error"] == "tool_use_failed"
    assert res["tool_calls"] == []


def test_verifier_blocks_medical_cure_and_ungrounded_price_not_in_tool_facts() -> None:
    facts = "KhaNest - Yến chưng đường phèn 70ml: 41.000đ. Ưu đãi: Mua 7 tặng 1 cùng loại."

    ok_med, reason_med = llm_client.verify_agent_reply(
        "Dạ yến này giúp chữa khỏi tiểu đường rất tốt ạ.", facts
    )
    assert ok_med is False
    assert "unsafe_medical" in reason_med

    ok_price, reason_price = llm_client.verify_agent_reply(
        "Dạ mẫu này chỉ 99.000đ thôi anh ạ.", facts
    )
    assert ok_price is False
    assert "unverified_price" in reason_price or "unverified_number" in reason_price

    ok_promo, reason_promo = llm_client.verify_agent_reply(
        "Dạ bên em đang freeship toàn quốc ạ.", facts
    )
    assert ok_promo is False
    assert "hallucinated_promo" in reason_promo

    ok_leak, reason_leak = llm_client.verify_agent_reply(
        "Em đã gọi prepare_order_summary với {\"sku\": \"KN-YDP70\"} rồi ạ.", facts
    )
    assert ok_leak is False
    assert "internal_leak" in reason_leak

    ok_qc, reason_qc = llm_client.verify_agent_reply(
        "Dạ mẫu này có quy cách 6 hũ/lốc giá 41.000đ ạ.", facts
    )
    assert ok_qc is False
    assert "forbidden_term" in reason_qc

    # Critical #1: block ungrounded percentage, nghìn/ngàn, and bare integer >= 1000
    ok_pct, reason_pct = llm_client.verify_agent_reply(
        "Dạ mẫu này giảm ưu đãi 50% ạ.", facts
    )
    assert ok_pct is False and "unverified_percent" in reason_pct or "hallucinated_promo" in reason_pct

    ok_pct2, reason_pct2 = llm_client.verify_agent_reply(
        "Dạ tổ yến nguyên chất 90% ạ.", facts
    )
    assert ok_pct2 is False and "unverified_percent" in reason_pct2

    ok_nghin, reason_nghin = llm_client.verify_agent_reply(
        "Dạ giá chỉ 99 nghìn thôi anh ạ.", facts
    )
    assert ok_nghin is False and "unverified_price" in reason_nghin

    ok_bare, reason_bare = llm_client.verify_agent_reply(
        "Dạ giá bán là 99000 nhé anh.", facts
    )
    assert ok_bare is False and "unverified_price" in reason_bare

    # Critical #3 + Important #3: parse ms/m duration headers & strip unclosed <think>
    assert llm_client._parse_retry_after_seconds("450ms") == pytest.approx(0.45)
    assert llm_client._parse_retry_after_seconds("2m10s") == pytest.approx(130.0)
    assert llm_client._parse_retry_after_seconds("8.2s") == pytest.approx(8.2)

    # Negated long medical refusal & negated raw nest must PASS
    ok_neg_med, _ = llm_client.verify_agent_reply(
        "Dạ yến sào là thực phẩm dinh dưỡng bổ trợ, không có tác dụng chữa trị hay ngăn ngừa ung thư ạ.",
        facts,
    )
    assert ok_neg_med is True

    ok_neg_raw, _ = llm_client.verify_agent_reply(
        "Dạ bên em không bán tổ yến thô nguyên tổ ạ.",
        facts,
    )
    assert ok_neg_raw is True

    # Echoing customer's invalid short phone "09012" must NOT be rejected as invented price
    ok_echo_phone, reason_echo = llm_client.verify_agent_reply(
        "Dạ số điện thoại 09012 chưa đủ 10 chữ số ạ, anh nhắn lại giúp em nhé!",
        "",
        user_message="tên Lê Hoàng Anh, SĐT 09012, giao 25 Lê Thánh Tôn",
    )
    assert ok_echo_phone is True, f"Unexpected rejection: {reason_echo}"


def test_verifier_allows_age_ordinals_phone_and_long_order_summary() -> None:
    facts = (
        "1. Khanest - Yến chưng dành cho trẻ em Taurine + Lysine: 42.000đ (Mua 7 tặng 1 cùng loại)\n"
        "2. DTNest - Yến chưng dành cho trẻ em 70ml: 51.000đ (Mua 7 tặng 1 cùng loại)\n"
        "3. Baby Joy - Nước trái cây yến sào rong nho (vị dâu): 330.000đ (Mua 1 hộp tặng 2 gói cùng loại)\n"
        "Tổng tiền hàng: 516.000đ (chưa gồm phí ship)."
    )
    summary = (
        "Dạ với bé 5 tuổi nhà anh, em đã tóm tắt đơn hàng để anh kiểm tra trước khi chốt:\n\n"
        "Thông tin nhận hàng:\n"
        "- Người nhận: Nguyễn Văn Nam\n"
        "- SĐT: 0901234567\n"
        "- Địa chỉ: 12 Trần Phú, TP Nha Trang, Khánh Hòa\n\n"
        "Sản phẩm đặt mua:\n"
        "1. Khanest - Yến chưng dành cho trẻ em Taurine + Lysine x 2 hũ: 84.000đ\n"
        "2. DTNest - Yến chưng dành cho trẻ em 70ml x 2 hũ: 102.000đ\n"
        "3. Baby Joy - Nước trái cây yến sào rong nho (vị dâu) x 1 hộp: 330.000đ (ưu đãi: tặng 2 gói cùng loại)\n"
        "Tổng tiền hàng: 516.000đ (chưa gồm phí ship).\n\n"
        "Anh kiểm tra lại thông tin giúp em, nếu đúng hết mình nhắn Xác nhận để em lên đơn ngay nhé!"
    )
    # Include line subtotals in tool facts as quote_cart / prepare_order_summary produces them
    full_facts = facts + "\n84.000đ\n102.000đ\n516.000đ"
    assert 500 <= len(summary) <= 900
    ok, reason = llm_client.verify_agent_reply(summary, full_facts)
    assert ok is True, f"Unexpected verifier rejection: {reason}"
