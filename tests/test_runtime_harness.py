"""TDD tests for Runtime Agent Harness upgrades (Phase 1: Circuit-Breaker, Trace, Offline Safety; Phase 2: Tool Compaction, Stateless L2 Cache)."""

from __future__ import annotations

import asyncio
import time
from pathlib import Path
from typing import Any

import pytest

from app import agent_core, database
from app.agent_core import AgentCore
from app.database import Database
from tests.test_agent_core import _run_turn, _setup_db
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


def test_turn_trace_persisted_masks_phone_caps_4kb_and_handles_corrupt_json(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _configure_fpt_primary_groq_backup(monkeypatch)
    db = _setup_db(tmp_path)
    session = db.get_session("u_trace")
    step = {"i": 0}

    async def fake_llm(messages, tools, *, model, timeout_sec, base_url="", api_key="", **kw):
        if "token-api.fpt.ai" in base_url:
            return {"ok": False, "content": "", "tool_calls": [], "model": model, "status_code": None, "error": "timeout"}
        step["i"] += 1
        if step["i"] == 1:
            return {
                "ok": True,
                "content": "",
                "tool_calls": [
                    {
                        "id": "c1",
                        "name": "prepare_order_summary",
                        "arguments": {
                            "items": [{"sku": "KN-YKT70", "qty": 2}],
                            "customer_name": "Anh Nam",
                            "phone": "0905123456",
                            "address": "12 Trần Phú, Nha Trang",
                        },
                        "raw_arguments": "{}",
                    }
                ],
                "model": model,
                "status_code": 200,
                "error": None,
            }
        return {
            "ok": True,
            "content": "Dạ em đã tóm tắt đơn 2 hũ Khanest trẻ em tổng 84.000đ (chưa gồm phí ship), SĐT 0905123456, anh nhắn Xác nhận nhé!",
            "tool_calls": [],
            "model": model,
            "status_code": 200,
            "error": None,
        }

    monkeypatch.setattr(agent_core, "call_openai_with_tools", fake_llm)
    res = _run_turn(
        AgentCore(),
        db,
        session,
        "đặt 2 hũ KN-YKT70 cho Anh Nam, 0905123456, 12 Trần Phú Nha Trang",
        turn_id=1,
    )
    trace = res.get("trace")
    assert isinstance(trace, dict)
    assert trace.get("model_used") == "qwen/qwen3.8-27b"
    assert len(trace.get("attempts") or []) >= 2
    assert any(a.get("error") == "timeout" for a in trace["attempts"])
    assert trace["tools"][0]["name"] == "prepare_order_summary"
    assert trace["verifier"]["ok"] is True

    # Persist into SQLite chat_messages -> phone must be masked in trace_json!
    msg_id = db.append_chat_message(
        user_id="u_trace",
        channel="messenger",
        role="assistant",
        message=res["reply"],
        intent=res["intent"],
        matched_level=res["matched_level"],
        mode_used=res["mode_used"],
        latency_ms=123,
        cards=res["cards"],
        trace=trace,
    )
    msgs = db.get_conversation_messages("u_trace")
    saved_trace = msgs[-1]["trace"]
    serialized = str(saved_trace)
    assert "0905123456" not in serialized, f"Phone leaked into trace_json: {serialized}"
    assert "090****456" in serialized

    # Bug report snapshot includes target_meta["trace"] & Markdown export renders - Trace:
    snap = db.get_message_context(msg_id)
    assert snap is not None
    assert snap["session_snapshot"]["target_meta"]["trace"]["model_used"] == "qwen/qwen3.8-27b"
    bug = db.create_bug_report(
        {
            "user_id": "u_trace",
            "channel": "messenger",
            "message_id": msg_id,
            "category": "other",
            "user_message": snap["user_message"],
            "bot_reply": snap["bot_reply"],
            "transcript": snap["transcript"],
            "session_snapshot": snap["session_snapshot"],
        }
    )
    md = db.format_bug_reports_markdown([bug])
    trace_lines = [ln for ln in md.splitlines() if ln.startswith("- Trace:")]
    assert len(trace_lines) == 1
    assert "qwen/qwen3.8-27b" in trace_lines[0]
    assert "0905123456" not in trace_lines[0]

    # Oversized trace (20KB) capped <= 4096 UTF-8 bytes and stays valid dict
    huge = {"model_used": "m", "tools": [{"name": "search_products", "args": {"query": "x" * 20000}}]}
    slim_json = database.json.dumps(database._slim_trace(huge), ensure_ascii=False)
    assert len(slim_json.encode("utf-8")) <= 4096

    # Corrupted trace_json in SQLite hydrates safely to {}
    with db._connect() as conn:
        conn.execute("UPDATE chat_messages SET trace_json = '{bad json' WHERE id = ?", (msg_id,))
    assert db.get_conversation_messages("u_trace")[-1]["trace"] == {}


def test_minimal_offline_fallback_handles_wholesale_pkd_and_disabled_policy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(agent_core.settings, "llm_mode", "offline")
    db = _setup_db(tmp_path)
    db.upsert_qa(
        {
            "id": "DT58",
            "category": "chinh_sach_dai_ly",
            "question": "Chính sách phân phối và đổi trả hàng lỗi cho đại lý",
            "exact_keywords": "doi tra|hang loi|bi loi",
            "answer": "Có, hệ thống phân phối được thiết kế đồng bộ, đảm bảo giao hàng nhanh chóng, an toàn và cam kết chất lượng 100% trên từng lô hàng.",
            "is_trap": 0,
        }
    )
    identity = {"brand_name": "DT Food — DT Group", "hotline": "0833 83 11 83", "email": "info@dtvietnam.com"}
    profile = {
        "company_name": "DT Group",
        "lien_he": {"hotline": "0833 83 11 83", "pkd_si": "0833.41.6868", "email": "info@dtvietnam.com"},
    }
    policies_cfg = {
        "policies": {
            "doi_tra": {
                "enabled": False,
                "title": "Đổi trả & Hoàn tiền",
                "content": "Đổi trả trong 7 ngày",
            },
            "van_chuyen": {
                "enabled": True,
                "title": "Vận chuyển & Giao hàng",
                "content": "Thời gian giao hàng tiêu chuẩn từ 3-5 ngày làm việc tùy khu vực.",
            },
        }
    }
    core = AgentCore()

    # 1. Wholesale inquiry in offline mode -> PKD 0833.41.6868 + support ticket
    s1 = db.get_session("u_off_1")
    s1.setdefault("order_state", {})["turn_id"] = 1
    r1 = asyncio.run(
        core.run_turn(
            raw_text="Anh lấy sỉ 20 lốc yến báo giá giúp anh",
            user_id="u_off_1",
            channel="messenger",
            session=s1,
            db=db,
            identity=identity,
            company_profile=profile,
            promotions={"sku_promos": []},
            policies_cfg=policies_cfg,
            products=db.get_all_products(),
            qa_list=db.get_all_qa(),
        )
    )
    assert r1["mode_used"] == "offline_minimal"
    assert r1["matched_level"] == "offline_wholesale_pkd"
    assert "0833.41.6868" in r1["reply"]
    assert "Phòng Kinh Doanh" in r1["reply"]
    assert r1["support_saved"] is not None

    # 2. Disabled doi_tra policy -> clean handoff, NEVER leaks DT58 "cam kết chất lượng 100%"
    s2 = db.get_session("u_off_2")
    s2.setdefault("order_state", {})["turn_id"] = 1
    r2 = asyncio.run(
        core.run_turn(
            raw_text="Nhận hàng bị lỗi bên mình có đổi trả không?",
            user_id="u_off_2",
            channel="messenger",
            session=s2,
            db=db,
            identity=identity,
            company_profile=profile,
            promotions={"sku_promos": []},
            policies_cfg=policies_cfg,
            products=db.get_all_products(),
            qa_list=db.get_all_qa(),
        )
    )
    assert r2["intent"] == "policy_doi_tra"
    assert r2["matched_level"] == "offline_policy"
    assert "cam kết chất lượng 100%" not in r2["reply"].lower()
    assert "0833 83 11 83" in r2["reply"]

    # 3. Enabled van_chuyen policy -> returns configured shipping policy text
    s3 = db.get_session("u_off_3")
    s3.setdefault("order_state", {})["turn_id"] = 1
    r3 = asyncio.run(
        core.run_turn(
            raw_text="Phí ship giao hàng bao lâu vậy em?",
            user_id="u_off_3",
            channel="messenger",
            session=s3,
            db=db,
            identity=identity,
            company_profile=profile,
            promotions={"sku_promos": []},
            policies_cfg=policies_cfg,
            products=db.get_all_products(),
            qa_list=db.get_all_qa(),
        )
    )
    assert r3["intent"] == "policy_van_chuyen"
    assert r3["matched_level"] == "offline_policy"
    assert "3-5 ngày" in r3["reply"]


def test_health_exposes_circuit_and_cache_and_reset_endpoint_clears_open_circuit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from fastapi.testclient import TestClient
    from app import main as app_main

    _configure_fpt_primary_groq_backup(monkeypatch)
    monkeypatch.setattr(app_main.settings, "admin_password", "")

    async def fail_fpt(messages, tools, *, model, timeout_sec, base_url="", api_key="", **kw):
        if "token-api.fpt.ai" in base_url:
            return {"ok": False, "content": "", "tool_calls": [], "model": model, "status_code": 503, "error": "http_503"}
        return {"ok": True, "content": "Dạ ok!", "tool_calls": [], "model": model, "status_code": 200, "error": None}

    monkeypatch.setattr(agent_core, "call_openai_with_tools", fail_fpt)
    asyncio.run(AgentCore()._call_with_failover([{"role": "user", "content": "hi"}], None, deadline=time.perf_counter() + 18.0))

    client = TestClient(app_main.app)
    r_health = client.get("/api/health")
    assert r_health.status_code == 200
    h = r_health.json()
    assert isinstance(h.get("agent_circuit"), list) and len(h["agent_circuit"]) >= 2
    primary = next(c for c in h["agent_circuit"] if c["role"] == "primary")
    assert primary["state"] == "open"
    assert primary["cooldown_remaining_sec"] > 0
    assert isinstance(h.get("llm_cache"), dict)
    assert "l2_hits" in h["llm_cache"]

    # Reset without password when ADMIN_PASSWORD is empty -> 200 OK & state returns closed
    r_reset = client.post("/api/llm/circuit/reset")
    assert r_reset.status_code == 200
    body = r_reset.json()
    assert body["ok"] is True
    primary_after = next(c for c in body["agent_circuit"] if c["role"] == "primary")
    assert primary_after["state"] == "closed"
    assert primary_after["consecutive_failures"] == 0

    # When ADMIN_PASSWORD is enabled, POST /api/llm/circuit/reset MUST require Admin auth (401 without token)
    monkeypatch.setattr(app_main.settings, "admin_password", "secret_demo_pw")
    r_unauth = client.post("/api/llm/circuit/reset")
    assert r_unauth.status_code == 401


def test_compact_tool_result_for_llm_shrinks_payload_without_dropping_facts() -> None:
    import copy
    import json

    raw_search = {
        "ok": True,
        "count": 5,
        "products": [
            {
                "index": 1,
                "sku": "KN-YDP70",
                "name": "KhaNest - Yến chưng đường phèn 70ml",
                "brand": "KhaNest",
                "retail_price": 41000,
                "price_display": "41.000đ",
                "orderable": True,
                "sales_channel": "online",
                "target_users": [],
                "promo": "Mua 7 tặng 1 hũ cùng loại",
                "has_image": True,
                "notes": "",
            },
            {
                "index": 2,
                "sku": "DT-YK70HQ",
                "name": "DTNest - Hộp quà yến chưng cho trẻ em (6 hũ)",
                "brand": "DTNest",
                "retail_price": None,
                "price_display": "liên hệ báo giá",
                "orderable": False,
                "sales_channel": "offline",
                "target_users": ["trẻ em"],
                "promo": "",
                "has_image": False,
                "notes": "Hộp quà biếu sang trọng",
            },
        ]
        + [
            {
                "index": i,
                "sku": f"SKU-{i}",
                "name": f"Sản phẩm mẫu {i}",
                "brand": "DTNest",
                "retail_price": 50000,
                "price_display": "50.000đ",
                "orderable": True,
                "sales_channel": "online",
                "target_users": [],
                "promo": "",
                "has_image": False,
                "notes": "",
            }
            for i in range(3, 6)
        ],
    }
    snapshot = copy.deepcopy(raw_search)
    compacted = agent_core._compact_tool_result_for_llm("search_products", raw_search)

    # Must NOT mutate original dict returned by executor.execute(...)
    assert raw_search == snapshot

    raw_json = json.dumps(raw_search, ensure_ascii=False)
    compact_json = json.dumps(compacted, ensure_ascii=False, separators=(",", ":"))
    assert len(compact_json) < len(raw_json) * 0.85, f"Expected >=15% reduction: {len(compact_json)} vs {len(raw_json)}"

    # Crucial facts MUST stay intact
    p1 = compacted["products"][0]
    assert p1["sku"] == "KN-YDP70"
    assert p1["price_display"] == "41.000đ"
    assert p1["promo"] == "Mua 7 tặng 1 hũ cùng loại"
    assert p1["has_image"] is True
    assert "sales_channel" not in p1  # default "online" stripped
    assert "orderable" not in p1  # default True stripped
    assert "notes" not in p1  # empty "" stripped

    p2 = compacted["products"][1]
    assert p2["orderable"] is False  # non-default False preserved!
    assert p2["sales_channel"] == "offline"  # non-default offline preserved!
    assert p2["notes"] == "Hộp quà biếu sang trọng"

    # Non-product flags like policy_disabled / pkd_si preserved
    raw_lookup = {"ok": True, "found": True, "facts": "Chuyển nhân viên", "sources": ["policy:doi_tra"], "policy_disabled": True, "empty_key": ""}
    comp_lookup = agent_core._compact_tool_result_for_llm("lookup_knowledge", raw_lookup)
    assert comp_lookup["policy_disabled"] is True
    assert "empty_key" not in comp_lookup
    assert "empty_key" in raw_lookup  # raw untouched


def test_agent_l2_cache_hits_replays_last_products_and_separates_pronoun_region(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from app import llm_client

    _configure_fpt_primary_groq_backup(monkeypatch)
    monkeypatch.setattr(agent_core.settings, "llm_cache_ttl_sec", 300)
    llm_client.clear_llm_cache()
    db = _setup_db(tmp_path)
    llm_calls = {"n": 0}

    async def fake_llm(messages, tools, *, model, timeout_sec, base_url="", api_key="", **kw):
        llm_calls["n"] += 1
        has_tool_msg = any(m.get("role") == "tool" for m in messages)
        if not has_tool_msg:
            return {
                "ok": True,
                "content": "",
                "tool_calls": [
                    {
                        "id": f"c_{llm_calls['n']}",
                        "name": "search_products",
                        "arguments": {"query": "DTNest yến chưng không đường 70ml"},
                        "raw_arguments": "{}",
                    }
                ],
                "model": model,
                "status_code": 200,
                "error": None,
            }
        return {
            "ok": True,
            "content": "Dạ DTNest - Yến chưng không đường 70ml có giá niêm yết 50.000đ ạ.",
            "tool_calls": [],
            "model": model,
            "status_code": 200,
            "error": None,
        }

    monkeypatch.setattr(agent_core, "call_openai_with_tools", fake_llm)
    core = AgentCore()
    q = "DTNest yến chưng không đường hũ 70ml giá bao nhiêu?"

    # User A (anh, neutral) -> MISS, populates cache & last_products
    sa = db.get_session("u_cache_a")
    sa["compact_state"] = {"customer_pronoun": "anh", "customer_region": "neutral"}
    ra = _run_turn(core, db, sa, q, turn_id=1)
    assert ra["mode_used"] == "agent_live"
    assert ra["trace"]["cache_hit"] is False
    assert "DT-YKD70" in (sa.get("last_products") or [])
    calls_after_a = llm_calls["n"]
    assert calls_after_a == 2

    # User B (same pronoun/region, fresh session) -> HIT L2 cache (0 LLM calls) + replays last_products!
    sb = db.get_session("u_cache_b")
    sb["compact_state"] = {"customer_pronoun": "anh", "customer_region": "neutral"}
    rb = _run_turn(core, db, sb, q, turn_id=1)
    assert llm_calls["n"] == calls_after_a, "L2 cache HIT must make 0 LLM calls"
    assert rb["mode_used"] == "agent_l2_cache"
    assert rb["trace"]["cache_hit"] is True
    assert rb["reply"] == ra["reply"]
    assert "DT-YKD70" in (sb.get("last_products") or []), "L2 cache HIT must replay session['last_products'] for turn-2 follow-ups"
    if rb["cards"]:
        rb["cards"][0]["name"] = "MUTATED"

    # Second HIT still has clean deep-copied cards
    sb2 = db.get_session("u_cache_b2")
    sb2["compact_state"] = {"customer_pronoun": "anh", "customer_region": "neutral"}
    rb2 = _run_turn(core, db, sb2, q, turn_id=1)
    assert llm_calls["n"] == calls_after_a
    if rb2["cards"]:
        assert rb2["cards"][0]["name"] != "MUTATED"

    # User C (different pronoun "chị") -> MISS (key isolation)
    sc = db.get_session("u_cache_c")
    sc["compact_state"] = {"customer_pronoun": "chị", "customer_region": "neutral"}
    rc = _run_turn(core, db, sc, q, turn_id=1)
    assert rc["mode_used"] == "agent_live"
    assert llm_calls["n"] == calls_after_a + 2

    # User D (different region "nam") -> MISS (key isolation)
    sd = db.get_session("u_cache_d")
    sd["compact_state"] = {"customer_pronoun": "anh", "customer_region": "nam"}
    rd = _run_turn(core, db, sd, q, turn_id=1)
    assert rd["mode_used"] == "agent_live"
    assert llm_calls["n"] == calls_after_a + 4

    stats = llm_client.get_llm_cache_stats()
    assert stats["l2_hits"] >= 2
    assert stats["l2_size"] >= 1


def test_agent_l2_cache_auto_invalidates_on_price_promo_policy_image_and_skips_stateful_turns(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import app.config as cfg_mod
    import app.product_images as img_mod
    from app import llm_client

    _configure_fpt_primary_groq_backup(monkeypatch)
    monkeypatch.setattr(agent_core.settings, "llm_cache_ttl_sec", 300)
    monkeypatch.setattr(cfg_mod, "DATA_DIR", tmp_path / "data")
    (tmp_path / "data").mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(img_mod, "CUSTOM_PRODUCT_IMAGES_DIR", tmp_path / "custom_imgs")
    llm_client.clear_llm_cache()

    db = _setup_db(tmp_path)
    llm_calls = {"n": 0}

    async def fake_llm(messages, tools, *, model, timeout_sec, base_url="", api_key="", **kw):
        llm_calls["n"] += 1
        user_txt = str(messages[-1].get("content") or "")
        has_tool_msg = any(m.get("role") == "tool" for m in messages)
        if "sỉ" in user_txt.lower() and not has_tool_msg:
            return {
                "ok": True,
                "content": "",
                "tool_calls": [
                    {
                        "id": f"e_{llm_calls['n']}",
                        "name": "escalate_to_human",
                        "arguments": {"reason": "Hỏi sỉ"},
                        "raw_arguments": "{}",
                    }
                ],
                "model": model,
                "status_code": 200,
                "error": None,
            }
        if not has_tool_msg:
            return {
                "ok": True,
                "content": "",
                "tool_calls": [
                    {
                        "id": f"s_{llm_calls['n']}",
                        "name": "search_products",
                        "arguments": {"query": "DTNest yến chưng không đường 70ml"},
                        "raw_arguments": "{}",
                    }
                ],
                "model": model,
                "status_code": 200,
                "error": None,
            }
        p_now = db.get_product_by_sku("DT-YKD70")
        price_str = f"{int(p_now['retail_price']):,}".replace(",", ".") + "đ"
        return {
            "ok": True,
            "content": f"Dạ DTNest - Yến chưng không đường 70ml có giá niêm yết {price_str} ạ.",
            "tool_calls": [],
            "model": model,
            "status_code": 200,
            "error": None,
        }

    monkeypatch.setattr(agent_core, "call_openai_with_tools", fake_llm)
    core = AgentCore()
    q = "DTNest yến chưng không đường hũ 70ml giá bao nhiêu?"

    # Warm cache
    s1 = db.get_session("u_inv_1")
    r1 = _run_turn(core, db, s1, q, turn_id=1)
    assert "50.000đ" in r1["reply"]
    calls_before = llm_calls["n"]

    # Price mutation via db.upsert_product -> auto-invalidates L2 cache!
    prod = db.get_product_by_sku("DT-YKD70")
    assert prod is not None
    prod["retail_price"] = 55000
    db.upsert_product(prod)

    s2 = db.get_session("u_inv_2")
    r2 = _run_turn(core, db, s2, q, turn_id=1)
    assert r2["mode_used"] != "agent_l2_cache"
    assert llm_calls["n"] > calls_before
    assert "55.000đ" in r2["reply"]

    # Verify save_promotions, save_policies, upsert_qa, save/delete_custom_product_image each bump generation
    gen0 = agent_core._AGENT_DATA_GEN
    cfg_mod.save_promotions({"sku_promos": [], "shipping_policy": {"enabled": True, "note": "Ship 3 ngày"}})
    gen1 = agent_core._AGENT_DATA_GEN
    assert gen1 > gen0

    cfg_mod.save_policies({"policies": {}})
    gen2 = agent_core._AGENT_DATA_GEN
    assert gen2 > gen1

    db.upsert_qa({"id": "QA_CACHE_TEST", "category": "khac", "question": "Test", "answer": "Trả lời test"})
    gen3 = agent_core._AGENT_DATA_GEN
    assert gen3 > gen2

    mini_png = (
        b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
        b"\x08\x02\x00\x00\x00\x90wS\xde\x00\x00\x00\x0cIDATx\x9cc\xf8\x0f\x00"
        b"\x00\x01\x01\x00\x05\x18\xd8N\x00\x00\x00\x00IEND\xaeB`\x82"
    )
    img_mod.save_custom_product_image("DT-YKD70", mini_png, "image/png")
    gen4 = agent_core._AGENT_DATA_GEN
    assert gen4 > gen3

    img_mod.delete_custom_product_image("DT-YKD70")
    gen5 = agent_core._AGENT_DATA_GEN
    assert gen5 > gen4

    # Mutating tool (escalate_to_human) must NEVER be cached
    s_esc1 = db.get_session("u_esc_1")
    r_esc1 = _run_turn(core, db, s_esc1, "Anh lấy sỉ 20 lốc yến", turn_id=1)
    assert r_esc1["support_saved"] is not None
    calls_after_esc1 = llm_calls["n"]

    s_esc2 = db.get_session("u_esc_2")
    r_esc2 = _run_turn(core, db, s_esc2, "Anh lấy sỉ 20 lốc yến", turn_id=1)
    assert r_esc2["mode_used"] != "agent_l2_cache"
    assert llm_calls["n"] > calls_after_esc1


def test_review_important1_429_rate_limit_does_not_trigger_half_open_4s_probe(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _configure_fpt_primary_groq_backup(monkeypatch)
    fpt_key = ("https://token-api.fpt.ai/v1", "Qwen4-35B-A3B")
    fpt_timeouts: list[float] = []
    fpt_state = {"fail_429": True}

    async def fake_llm(messages, tools, *, model, timeout_sec, base_url="", api_key="", **kw):
        if "token-api.fpt.ai" in base_url:
            fpt_timeouts.append(float(timeout_sec))
            if fpt_state["fail_429"]:
                return {"ok": False, "content": "", "tool_calls": [], "model": model, "status_code": 429, "error": "rate_limited", "retry_after": 3.0}
            return {"ok": True, "content": "Dạ ok!", "tool_calls": [], "model": model, "status_code": 200, "error": None}
        return {"ok": True, "content": "Dạ Groq backup!", "tool_calls": [], "model": model, "status_code": 200, "error": None}

    monkeypatch.setattr(agent_core, "call_openai_with_tools", fake_llm)
    core = AgentCore()

    # Transient 429 on FPT -> falls back to Groq for 3s
    res1, fb1 = asyncio.run(core._call_with_failover([{"role": "user", "content": "hi"}], None, deadline=time.perf_counter() + 18.0))
    assert res1["ok"] is True and fb1 is True

    # Expire 429 cooldown -> must return straight to "closed" (NOT "half_open") with full timeout > 4.5s!
    agent_core._MODEL_COOLDOWN_UNTIL[fpt_key] = time.monotonic() - 1.0
    st = {s["model"]: s for s in agent_core.get_agent_circuit_status()}["Qwen4-35B-A3B"]
    assert st["state"] == "closed", f"429 expiry must not enter half_open, got {st}"
    assert st["consecutive_failures"] == 0

    fpt_state["fail_429"] = False
    res2, fb2 = asyncio.run(core._call_with_failover([{"role": "user", "content": "hi"}], None, deadline=time.perf_counter() + 18.0))
    assert res2["ok"] is True and fb2 is False
    assert fpt_timeouts[-1] > 4.5, f"Post-429 call must keep normal timeout (>4.5s), got {fpt_timeouts[-1]}"


def test_review_important2_half_open_single_flight_routes_concurrent_turns_to_backup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _configure_fpt_primary_groq_backup(monkeypatch)
    fpt_key = ("https://token-api.fpt.ai/v1", "Qwen4-35B-A3B")
    fpt_calls = {"n": 0}

    async def fake_llm(messages, tools, *, model, timeout_sec, base_url="", api_key="", **kw):
        if "token-api.fpt.ai" in base_url:
            fpt_calls["n"] += 1
            await asyncio.sleep(0.05)
            return {"ok": False, "content": "", "tool_calls": [], "model": model, "status_code": None, "error": "timeout"}
        return {"ok": True, "content": "Dạ Groq backup!", "tool_calls": [], "model": model, "status_code": 200, "error": None}

    monkeypatch.setattr(agent_core, "call_openai_with_tools", fake_llm)
    core = AgentCore()

    # Initial outage -> consecutive_failures=1, open 60s
    asyncio.run(core._call_with_failover([{"role": "user", "content": "hi"}], None, deadline=time.perf_counter() + 18.0))
    assert fpt_calls["n"] == 1
    agent_core._MODEL_COOLDOWN_UNTIL[fpt_key] = time.monotonic() - 1.0

    # Two concurrent turns during half_open -> ONLY 1 probes FPT, the other goes straight to backup!
    async def run_two():
        return await asyncio.gather(
            core._call_with_failover([{"role": "user", "content": "a"}], None, deadline=time.perf_counter() + 18.0),
            core._call_with_failover([{"role": "user", "content": "b"}], None, deadline=time.perf_counter() + 18.0),
        )

    out = asyncio.run(run_two())
    assert all(r["ok"] for r, _ in out)
    assert fpt_calls["n"] == 2, f"Expected single half_open probe (total 2 FPT calls), got {fpt_calls['n']}"
    st = {s["model"]: s for s in agent_core.get_agent_circuit_status()}["Qwen4-35B-A3B"]
    assert st["consecutive_failures"] == 2, f"Must escalate to rung 2 (180s), not jump to 3 (600s): {st}"


def test_review_important3_offline_wholesale_and_policy_take_priority_over_exact_sku(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(agent_core.settings, "llm_mode", "offline")
    db = _setup_db(tmp_path)
    identity = {"brand_name": "DT Food — DT Group", "hotline": "0833 83 11 83"}
    profile = {"lien_he": {"hotline": "0833 83 11 83", "pkd_si": "0833.41.6868"}}
    policies_cfg = {
        "policies": {
            "doi_tra": {"enabled": False, "title": "Đổi trả & Hoàn tiền", "content": "7 ngày"},
        }
    }
    core = AgentCore()

    # Exact SKU + wholesale -> PKD 0833.41.6868, NOT retail 41.000đ
    s1 = db.get_session("u_sku_si")
    s1.setdefault("order_state", {})["turn_id"] = 1
    r1 = asyncio.run(
        core.run_turn(
            raw_text="cho anh xem giá sỉ KN-YDP70",
            user_id="u_sku_si",
            channel="messenger",
            session=s1,
            db=db,
            identity=identity,
            company_profile=profile,
            promotions={"sku_promos": []},
            policies_cfg=policies_cfg,
            products=db.get_all_products(),
            qa_list=db.get_all_qa(),
        )
    )
    assert r1["matched_level"] == "offline_wholesale_pkd"
    assert "0833.41.6868" in r1["reply"]

    # Exact SKU + disabled doi_tra -> policy_doi_tra handoff, NOT retail 50.000đ
    s2 = db.get_session("u_sku_pol")
    s2.setdefault("order_state", {})["turn_id"] = 1
    r2 = asyncio.run(
        core.run_turn(
            raw_text="Hũ DT-YKD70 bị lỗi có đổi trả không?",
            user_id="u_sku_pol",
            channel="messenger",
            session=s2,
            db=db,
            identity=identity,
            company_profile=profile,
            promotions={"sku_promos": []},
            policies_cfg=policies_cfg,
            products=db.get_all_products(),
            qa_list=db.get_all_qa(),
        )
    )
    assert r2["intent"] == "policy_doi_tra"
    assert r2["matched_level"] == "offline_policy"
    assert "50.000đ" not in r2["reply"]


def test_review_important4_offline_disabled_van_chuyen_uses_shipping_note_not_dt58_qa(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(agent_core.settings, "llm_mode", "offline")
    db = _setup_db(tmp_path)
    db.upsert_qa(
        {
            "id": "DT58",
            "category": "chinh_sach_dai_ly",
            "question": "Chính sách vận chuyển giao hàng đại lý",
            "exact_keywords": "phi ship|giao hang|van chuyen",
            "answer": "Hệ thống phân phối cam kết chất lượng 100% và miễn phí giao đại lý.",
            "is_trap": 0,
        }
    )
    identity = {"brand_name": "DT Food — DT Group", "hotline": "0833 83 11 83"}
    policies_cfg = {
        "policies": {
            "van_chuyen": {"enabled": False, "title": "Vận chuyển & Giao hàng", "content": ""},
        }
    }
    core = AgentCore()
    s1 = db.get_session("u_ship_off")
    s1.setdefault("order_state", {})["turn_id"] = 1
    r1 = asyncio.run(
        core.run_turn(
            raw_text="Phí ship giao hàng bao lâu vậy em?",
            user_id="u_ship_off",
            channel="messenger",
            session=s1,
            db=db,
            identity=identity,
            company_profile={},
            promotions={"sku_promos": [], "shipping_policy": {"enabled": True, "note": "Phí ship tính theo khu vực và ĐVVC."}},
            policies_cfg=policies_cfg,
            products=db.get_all_products(),
            qa_list=db.get_all_qa(),
        )
    )
    assert r1["intent"] == "policy_van_chuyen"
    assert r1["matched_level"] == "offline_policy"
    assert "cam kết chất lượng 100%" not in r1["reply"].lower()
    assert "khu vực" in r1["reply"].lower()


def test_review_important5_phone_masking_and_l2_guard_handle_plus84_11digit_and_split_tail() -> None:
    samples = {
        "p1": "+84905123456",
        "p2": "84905123456",
        "p3": "(+84) 905 123 456",
        "p4": "0905 1234 56",
        "p5": "02838123456",
        "phone": "+84 905 123 456",
        "hotline": "Gọi 0833 83 11 83 hoặc PKD 0833.41.6868",
    }
    masked = database._mask_trace_phones(samples)
    for key in ("p1", "p2", "p3", "p4", "phone"):
        assert "905123456" not in masked[key].replace(" ", "")
        assert "090****456" in masked[key], f"Expected masked {key}, got {masked[key]}"
    assert "02838123456" not in masked["p5"]
    assert "028****456" in masked["p5"]
    # Public company hotlines remain intact
    assert "0833 83 11 83" in masked["hotline"]
    assert "0833.41.6868" in masked["hotline"]

    # L2 cache guard rejects messages containing +84 / 11-digit / split-tail phones
    empty_sess: dict[str, Any] = {"history": [], "last_products": [], "order_state": {}, "compact_state": {}}
    assert agent_core._is_agent_turn_cacheable("Gửi giúp anh số +84905123456 nhé", empty_sess, "", False) is False
    assert agent_core._is_agent_turn_cacheable("Số bàn công ty anh 02838123456", empty_sess, "", False) is False
    assert agent_core._is_agent_turn_cacheable("SĐT anh là 0905 1234 56", empty_sess, "", False) is False


def test_case45_direct_single_product_followup_auto_attaches_image_and_sets_intent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _configure_fpt_primary_groq_backup(monkeypatch)
    db = _setup_db(tmp_path)

    # Mock LLM replying directly from [TRẠNG THÁI PHIÊN] without calling any tool (exact Case #45 trace)
    async def direct_llm(messages, tools, *, model, timeout_sec, base_url="", api_key="", **kw):
        return {
            "ok": True,
            "content": "Dạ mẫu 1 là KhaNest - Yến chưng đường phèn 70ml giá 41.000đ, ưu đãi Mua 7 tặng 1 hũ cùng loại ạ.",
            "tool_calls": [],
            "model": model,
            "status_code": 200,
            "error": None,
        }

    monkeypatch.setattr(agent_core, "call_openai_with_tools", direct_llm)
    monkeypatch.setattr(
        agent_core,
        "product_image_url",
        lambda sku: f"/product-images/{sku}?v=1" if str(sku).upper() in {"KN-YDP70", "DT-YK70"} else "",
    )
    import app.agent_tools as tools_mod
    monkeypatch.setattr(
        tools_mod,
        "product_image_url",
        lambda sku: f"/product-images/{sku}?v=1" if str(sku).upper() in {"KN-YDP70", "DT-YK70"} else "",
    )

    core = AgentCore()
    base_history = [
        {"role": "user", "content": "giới thiệu anh vài sản phẩm nổi bật bên em nhé"},
        {"role": "assistant", "content": "1. KhaNest - Yến chưng đường phèn 70ml: 41.000đ\n2. DTNest - Yến chưng dành cho trẻ em 70ml: 51.000đ\n3. Baby Joy - Nước trái cây yến sào rong nho (vị dâu): 330.000đ"},
    ]

    # 1. Exact Case #45: single ordinal "mẫu 1" -> auto-attaches 1 image card for KN-YDP70 & product intent
    s1 = db.get_session("u_c45_1")
    s1["history"] = list(base_history)
    s1["last_products"] = ["KN-YDP70", "DT-YK70", "BJVD"]
    r1 = _run_turn(core, db, s1, "anh quan tâm mẫu 1 , em tư vấn anh nhé", turn_id=2)
    assert r1["intent"] == "product_price_recommend"
    assert len(r1["cards"]) == 1
    assert r1["cards"][0]["sku"] == "KN-YDP70"
    assert r1["cards"][0]["image_url"].startswith("/product-images/KN-YDP70")

    # 2. Multi-ordinal ("mẫu 1 và mẫu 2") -> MUST NOT auto-attach images
    s2 = db.get_session("u_c45_2")
    s2["history"] = list(base_history)
    s2["last_products"] = ["KN-YDP70", "DT-YK70", "BJVD"]
    r2 = _run_turn(core, db, s2, "so sánh mẫu 1 và mẫu 2 giúp anh", turn_id=2)
    assert r2["cards"] == []

    # 3. Missing-image SKU ("mẫu 3" = BJVD) -> MUST NOT attach broken/empty card
    s3 = db.get_session("u_c45_3")
    s3["history"] = list(base_history)
    s3["last_products"] = ["KN-YDP70", "DT-YK70", "BJVD"]
    r3 = _run_turn(core, db, s3, "anh quan tâm mẫu 3 , em tư vấn anh nhé", turn_id=2)
    assert r3["cards"] == []

    # 4. Complaint ("mẫu 1 bị vỡ") -> MUST NOT attach product promo card
    s4 = db.get_session("u_c45_4")
    s4["history"] = list(base_history)
    s4["last_products"] = ["KN-YDP70", "DT-YK70", "BJVD"]
    r4 = _run_turn(core, db, s4, "mẫu 1 anh nhận bị vỡ nắp rồi em ơi", turn_id=2)
    assert r4["cards"] == []


def test_product_image_endpoint_supports_head_for_zalo_sendphoto(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from fastapi.testclient import TestClient
    import app.product_images as img_mod
    from app import main as app_main

    img_dir = tmp_path / "product_images"
    img_dir.mkdir(parents=True)
    mini_png = (
        b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
        b"\x08\x02\x00\x00\x00\x90wS\xde\x00\x00\x00\x0cIDATx\x9cc\xf8\x0f\x00"
        b"\x00\x01\x01\x00\x05\x18\xd8N\x00\x00\x00\x00IEND\xaeB`\x82"
    )
    (img_dir / "product_05.jpg").write_bytes(mini_png)
    monkeypatch.setattr(img_mod, "PRODUCT_IMAGES_DIR", img_dir)
    monkeypatch.setattr(img_mod, "CUSTOM_PRODUCT_IMAGES_DIR", img_dir / "custom")

    client = TestClient(app_main.app)
    r_head = client.head("/product-images/DT-YKD70?v=123")
    assert r_head.status_code == 200, f"Zalo preflight HEAD must return 200, got {r_head.status_code}"
    assert int(r_head.headers.get("content-length") or 0) == len(mini_png)


def test_strip_redundant_image_offer_when_card_has_image(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. Compound "hoặc" (exact Zalo screenshot)
    t1 = (
        "Dạ vâng, đây là Okinawa - Rong nho tách nước: 77.000đ.\n\n"
        "Anh có muốn xem ảnh sản phẩm hoặc em tính giá cho anh mua theo số lượng nào không ạ?"
    )
    out1 = agent_core._strip_redundant_image_offer(t1)
    assert "xem ảnh" not in out1.lower()
    assert "tính giá cho anh mua theo số lượng" in out1

    # 2. Compound ", hay" (exact Case #45 screenshot)
    t2 = (
        "Dạ mẫu 1 giá 41.000đ.\n\n"
        "Anh muốn xem ảnh sản phẩm, hay em tính giá cho anh với số lượng cụ thể nhé?"
    )
    out2 = agent_core._strip_redundant_image_offer(t2)
    assert "xem ảnh" not in out2.lower()
    assert "tính giá cho anh với số lượng cụ thể" in out2

    # 3. Standalone sentence removed cleanly
    t3 = "Dạ mẫu 1 giá 41.000đ.\n\nAnh có muốn xem ảnh sản phẩm không ạ?"
    out3 = agent_core._strip_redundant_image_offer(t3)
    assert "xem ảnh" not in out3.lower()
    assert "41.000đ" in out3

    # 4. Non-image question untouched
    t4 = "Anh muốn em tính giá cho số lượng nào hay lên đơn luôn ạ?"
    assert agent_core._strip_redundant_image_offer(t4) == t4

    # 5. Integration via AgentCore.run_turn when single-item image card is auto-attached
    _configure_fpt_primary_groq_backup(monkeypatch)
    db = _setup_db(tmp_path)

    async def direct_llm(messages, tools, *, model, timeout_sec, base_url="", api_key="", **kw):
        return {
            "ok": True,
            "content": (
                "Dạ vâng, đây là KhaNest - Yến chưng đường phèn 70ml: 41.000đ.\n\n"
                "Anh có muốn xem ảnh sản phẩm hoặc em tính giá cho anh mua theo số lượng nào không ạ?"
            ),
            "tool_calls": [],
            "model": model,
            "status_code": 200,
            "error": None,
        }

    import app.agent_tools as tools_mod

    monkeypatch.setattr(agent_core, "call_openai_with_tools", direct_llm)
    monkeypatch.setattr(agent_core, "product_image_url", lambda sku: f"/product-images/{sku}?v=1" if sku == "KN-YDP70" else "")
    monkeypatch.setattr(tools_mod, "product_image_url", lambda sku: f"/product-images/{sku}?v=1" if sku == "KN-YDP70" else "")
    s = db.get_session("u_strip_img")
    s["history"] = [{"role": "user", "content": "xem mẫu"}, {"role": "assistant", "content": "1. KhaNest: 41.000đ"}]
    s["last_products"] = ["KN-YDP70", "DT-YK70"]
    res = _run_turn(AgentCore(), db, s, "dòng số 1 nhé", turn_id=2)
    assert len(res["cards"]) == 1 and res["cards"][0]["image_url"].startswith("/product-images/KN-YDP70")
    assert "xem ảnh" not in res["reply"].lower()
    assert "tính giá" in res["reply"].lower()


def test_zalo_send_photo_falls_back_to_multipart_file_upload_on_424(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from app import main as app_main, zalo_bot
    from app.zalo_bot import ZaloBotError

    img_file = tmp_path / "product_25.jpg"
    img_file.write_bytes(b"\xff\xd8\xff\xe0dummyjpeg")
    captured_post: dict[str, Any] = {}

    class _FakeResp:
        status_code = 200

        def json(self):
            return {"ok": True, "result": {"message_id": "m_photo_1"}}

    class _FakeClient:
        def __init__(self, *a, **kw):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return None

        async def post(self, url, data=None, files=None, **kw):
            captured_post["url"] = url
            captured_post["data"] = data
            captured_post["files"] = files
            return _FakeResp()

    monkeypatch.setattr(zalo_bot.settings, "zalo_bot_token", "fake_token")
    monkeypatch.setattr(zalo_bot.httpx, "AsyncClient", _FakeClient)
    out = asyncio.run(zalo_bot.send_photo_file("chat_99", img_file, "Okinawa · 77.000đ"))
    assert out["ok"] is True
    assert captured_post["url"].endswith("/sendPhoto")
    assert captured_post["data"]["chat_id"] == "chat_99"
    assert captured_post["data"]["caption"] == "Okinawa · 77.000đ"
    assert captured_post["files"]["photo"][0] == "product_25.jpg"
    assert captured_post["files"]["photo"][2] == "image/jpeg"

    # Integration: _send_zalo_reply_with_images retries via send_photo_file when URL returns 424
    uploaded: list[tuple[str, str, str]] = []

    async def _ok_text(chat_id: str, text: str):
        return {"ok": True}

    async def _fail_url_424(chat_id: str, photo_url: str, caption: str = ""):
        raise ZaloBotError("Zalo Bot API lỗi mã 424: The photo URL is invalid.")

    async def _ok_file(chat_id: str, file_path: Any, caption: str = ""):
        uploaded.append((chat_id, str(file_path), caption))
        return {"ok": True}

    monkeypatch.setattr(app_main, "zalo_send_text", _ok_text)
    monkeypatch.setattr(app_main, "zalo_send_photo", _fail_url_424)
    monkeypatch.setattr(app_main, "zalo_send_photo_file", _ok_file)
    monkeypatch.setattr(app_main, "product_image_path", lambda sku: img_file if sku == "DT-RT100" else None)

    cards = [{"sku": "DT-RT100", "name": "Okinawa", "price_formatted": "77.000đ", "image_url": "/product-images/DT-RT100?v=1"}]
    asyncio.run(app_main._send_zalo_reply_with_images("chat_99", "Dạ em gửi ảnh ạ!", cards, "https://bot.example.com"))
    assert len(uploaded) == 1
    assert uploaded[0][0] == "chat_99"
    assert uploaded[0][1].endswith("product_25.jpg")
    assert "77.000đ" in uploaded[0][2]


def test_verifier_fallback_without_tools_suggests_closest_groups_text_only_for_missing_combo(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _configure_fpt_primary_groq_backup(monkeypatch)
    db = _setup_db(tmp_path)
    db.upsert_products(
        [
            {
                "sku": "DT-YKD70HQ",
                "name": "DTNest - Hộp quà yến chưng không đường (6 hũ)",
                "brand": "DTNest",
                "category": "Yến sào",
                "retail_price": 319000,
                "target_users": ["người lớn tuổi"],
                "synonyms": ["hộp quà không đường"],
                "notes": "",
                "sales_channel": "online",
            },
            {
                "sku": "CYRN",
                "name": "Chè Yến Rong nho (chén)",
                "brand": "DTNest",
                "category": "Chè yến",
                "retail_price": 175000,
                "target_users": ["gia đình"],
                "synonyms": ["chè yến chén"],
                "notes": "",
                "sales_channel": "online",
            },
            {
                "sku": "CYNV",
                "name": "Chè Yến Ngũ vị (chén)",
                "brand": "DTNest",
                "category": "Chè yến",
                "retail_price": 175000,
                "target_users": ["gia đình"],
                "synonyms": ["chè yến ngũ vị"],
                "notes": "",
                "sales_channel": "online",
            },
        ]
    )

    # Simulate exact 22:31 failure: LLM ignores tools and hallucinates unverified price 850.000đ
    async def hallucinate_no_tool(messages, tools, *, model, timeout_sec, base_url="", api_key="", **kw):
        return {
            "ok": True,
            "content": "Dạ yến sào chén không đường giá 850.000đ ạ.",
            "tool_calls": [],
            "model": model,
            "status_code": 200,
            "error": None,
        }

    monkeypatch.setattr(agent_core, "call_openai_with_tools", hallucinate_no_tool)
    s = db.get_session("u_combo_miss")
    res = _run_turn(AgentCore(), db, s, "cho anh xem ảnh của mẫu yến sào chén kh đường đi em", turn_id=1)

    assert "chưa có mẫu" in res["reply"].lower()
    assert "không đường" in res["reply"].lower()
    assert "chén" in res["reply"].lower()
    assert "DTNest - Yến chưng không đường 70ml" in res["reply"]
    assert "Chè Yến Rong nho (chén)" in res["reply"]
    assert "850.000" not in res["reply"]
    # User explicitly chose: text list only when no exact match, NO image cards attached!
    assert all(not c.get("image_url") for c in res["cards"])
    # last_products populated so customer can reply "số 1" next turn to see image!
    assert "DT-YKD70" in (s.get("last_products") or [])
    assert "CYRN" in (s.get("last_products") or [])

