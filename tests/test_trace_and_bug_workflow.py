"""Unit tests for trace telemetry counts, read-only trace analytics, and bug-to-regression export."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest

from app.agent_core import _summarize_tool_trace_entry
from app.database import Database


def test_summarize_tool_trace_entry_records_counts_for_all_retrieval_tools():
    lk_empty = _summarize_tool_trace_entry("lookup_knowledge", {"query": "test"}, {"ok": True, "sources": [], "facts": []})
    assert lk_empty["summary"]["count"] == 0

    lk_hit = _summarize_tool_trace_entry(
        "lookup_knowledge",
        {"query": "ship"},
        {"ok": True, "sources": ["policy:van_chuyen", "qa_rag:DT30"], "facts": ["a", "b"]},
    )
    assert lk_hit["summary"]["count"] == 2

    img_empty = _summarize_tool_trace_entry("get_product_images", {"items": ["1"]}, {"ok": True, "sent_count": 0})
    assert img_empty["summary"]["count"] == 0

    img_hit = _summarize_tool_trace_entry("get_product_images", {"items": ["1"]}, {"ok": True, "sent_count": 2})
    assert img_hit["summary"]["count"] == 2

    sp_empty = _summarize_tool_trace_entry("search_products", {"query": "x"}, {"ok": True, "products": []})
    assert sp_empty["summary"]["count"] == 0


def _seed_trace_db(tmp_path: Path) -> Path:
    db_file = tmp_path / "trace_sample.db"
    db = Database(db_path=db_file)
    with sqlite3.connect(str(db_file)) as conn:
        rows = [
            # Turn 1: primary ok, cache_hit=False, verifier ok, search_products empty hit
            (
                "2026-12-27 10:00:00",
                "u1",
                "web",
                "user",
                "kem dưỡng da có không",
                "",
                "",
                "",
                0,
                "[]",
                "{}",
            ),
            (
                "2026-12-27 10:00:01",
                "u1",
                "web",
                "assistant",
                "Dạ bên em không bán mỹ phẩm ạ.",
                "product_price_recommend",
                "agent",
                "agent_live",
                1200,
                "[]",
                json.dumps(
                    {
                        "model_used": "Qwen4-35B-A3B",
                        "rounds": 2,
                        "cache_hit": False,
                        "attempts": [
                            {"model": "Qwen4-35B-A3B", "host": "token-api.fpt.ai", "round": 1, "ok": True, "error": "", "ms": 600, "fallback": False},
                            {"model": "Qwen4-35B-A3B", "host": "token-api.fpt.ai", "round": 2, "ok": True, "error": "", "ms": 500, "fallback": False},
                        ],
                        "tools": [
                            {"name": "search_products", "args": {"query": "kem dưỡng da"}, "ok": True, "summary": {"count": 0}},
                        ],
                        "verifier": {"ok": True, "reason": "ok", "repaired": False, "fallback": False},
                    },
                    ensure_ascii=False,
                ),
            ),
            # Turn 2: FPT timeout -> Groq failover + verifier repaired
            (
                "2026-12-27 10:05:00",
                "u1",
                "web",
                "assistant",
                "Dạ giá niêm yết 41.000đ ạ.",
                "product_price_recommend",
                "agent",
                "agent_fallback_model",
                8500,
                "[]",
                json.dumps(
                    {
                        "model_used": "qwen/qwen3.8-27b",
                        "rounds": 2,
                        "cache_hit": False,
                        "attempts": [
                            {"model": "Qwen4-35B-A3B", "host": "token-api.fpt.ai", "round": 1, "ok": False, "error": "timeout", "ms": 8000, "fallback": False},
                            {"model": "qwen/qwen3.8-27b", "host": "api.groq.com", "round": 1, "ok": True, "error": "", "ms": 450, "fallback": True},
                        ],
                        "tools": [
                            {"name": "lookup_knowledge", "args": {"query": "đổi trả"}, "ok": True, "summary": {"count": 0}},
                        ],
                        "verifier": {"ok": True, "reason": "price_mismatch", "repaired": True, "fallback": False},
                    },
                    ensure_ascii=False,
                ),
            ),
            # Turn 3: L2 cache hit
            (
                "2026-12-27 10:10:00",
                "u2",
                "messenger",
                "assistant",
                "Dạ chào anh/chị ạ!",
                "greeting_smalltalk",
                "agent",
                "agent_cache",
                15,
                "[]",
                json.dumps(
                    {
                        "model_used": "cache",
                        "rounds": 0,
                        "cache_hit": True,
                        "attempts": [],
                        "tools": [],
                        "verifier": {"ok": True, "reason": "ok", "repaired": False, "fallback": False},
                    },
                    ensure_ascii=False,
                ),
            ),
            # Turn 4: circuit open / fallback
            (
                "2026-12-27 10:15:00",
                "u2",
                "messenger",
                "assistant",
                "Dạ em gửi thông tin dự phòng ạ.",
                "company_qa",
                "agent",
                "agent_circuit_open",
                20,
                "[]",
                json.dumps(
                    {
                        "model_used": "fallback",
                        "rounds": 0,
                        "cache_hit": False,
                        "attempts": [],
                        "tools": [],
                        "verifier": {"ok": False, "reason": "circuit_open", "repaired": False, "fallback": True},
                    },
                    ensure_ascii=False,
                ),
            ),
        ]
        conn.executemany(
            """
            INSERT INTO chat_messages (
                created_at, user_id, channel, role, message, intent, matched_level, mode_used, latency_ms, cards_json, trace_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            rows,
        )
        conn.commit()

    db.create_bug_report(
        {
            "user_id": "u1",
            "channel": "messenger",
            "category": "product_price",
            "reporter": "Ken",
            "user_message": "mẫu số 1 có phù hợp cho bé không em",
            "bot_reply": "Dạ em xin lỗi...",
            "expected_reply": "Tư vấn đúng mẫu số 1 trong danh sách vừa gửi",
            "transcript": [
                {"role": "user", "message": "cho anh vài mẫu yến"},
                {"role": "assistant", "message": "1. KhaNest - Yến chưng đường phèn 70ml: 41.000đ"},
                {"role": "user", "message": "mẫu số 1 có phù hợp cho bé không em"},
            ],
        }
    )
    return db_file


def test_analyze_traces_aggregates_kpis_and_is_readonly(tmp_path: Path):
    from scripts.analyze_traces import analyze_database

    db_file = _seed_trace_db(tmp_path)
    before_stat = db_file.stat()

    report = analyze_database(db_file, agent_only=True)
    after_stat = db_file.stat()
    assert after_stat.st_mtime_ns == before_stat.st_mtime_ns
    assert after_stat.st_size == before_stat.st_size

    assert report["assistant_turns"] == 4
    assert report["traced_turns"] == 4
    assert report["latency_ms"]["max"] == 8500
    assert report["latency_ms"]["p50"] == 20
    assert report["latency_ms"]["p95"] == 8500

    assert report["cache_hits"] == 1
    assert report["cache_hit_rate"] == pytest.approx(0.25, abs=1e-4)
    assert report["circuit_open_turns"] == 1
    assert report["failover_turns"] == 1

    assert report["verifier"]["repaired"] == 1
    assert report["verifier"]["fallback"] == 1
    assert report["providers"]["token-api.fpt.ai"]["attempts"] == 3
    assert report["providers"]["token-api.fpt.ai"]["errors"]["timeout"] == 1
    assert report["providers"]["api.groq.com"]["attempts"] == 1

    assert report["tools"]["search_products"]["calls"] == 1
    assert report["tools"]["search_products"]["empty_hits"] == 1
    assert report["tools"]["lookup_knowledge"]["calls"] == 1
    assert report["tools"]["lookup_knowledge"]["empty_hits"] == 1
    assert len(report["empty_tool_hotspots"]) == 2
    assert report["bug_reports"]["open"] == 1


def test_export_bug_regression_formats_golden_and_pytest_stub(tmp_path: Path):
    from scripts.export_bug_regression import export_bug_cases, load_bug_cases

    db_file = _seed_trace_db(tmp_path)
    before_stat = db_file.stat()

    cases = load_bug_cases(db_file, status="open")
    assert len(cases) == 1

    golden_out = export_bug_cases(cases, fmt="golden-snippet")
    parsed = json.loads(golden_out)
    assert "qa_cases" in parsed and "product_cases" in parsed
    assert len(parsed["product_cases"]) == 1
    assert parsed["product_cases"][0]["args"]["query"] == "mẫu số 1 có phù hợp cho bé không em"

    stub_out = export_bug_cases(cases, fmt="pytest-stub")
    assert "def test_regression_bug_case_1" in stub_out
    assert "mẫu số 1 có phù hợp cho bé không em" in stub_out
    assert "Tư vấn đúng mẫu số 1" in stub_out

    after_stat = db_file.stat()
    assert after_stat.st_mtime_ns == before_stat.st_mtime_ns
