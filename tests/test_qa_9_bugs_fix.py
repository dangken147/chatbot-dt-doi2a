"""Regression & TDD tests for the 9 QA bugs (6 root causes) before 31/12 demo."""

from __future__ import annotations

import asyncio
import time
from pathlib import Path
from typing import Any

import pytest

from app import agent_core, llm_client
from app.agent_core import AgentCore, _build_static_system_prompt
from app.agent_tools import AgentToolExecutor
from app.database import Database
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


def _real_dt_catalog() -> list[dict[str, Any]]:
    """Mirror real dt_chatbot.db SKUs including renamed KN-YDP70 and 'Rong nho 250mg' in yến notes."""
    yen_note = (
        "Thành phần: Mỗi lọ 70ml chứa: Nước, Đường phèn 5,4g, Sợi yến tươi 3,6g, Rong nho 250mg. "
        "Hướng dẫn sử dụng: Lắc nhẹ trước khi dùng."
    )
    return [
        {
            "sku": "KN-YDP70",
            "name": "Yến chưng đường phèn 18% KHANEST - (Hũ lẻ)",
            "brand": "KhaNest",
            "category": "Yến sào",
            "retail_price": 41000,
            "target_users": ["gia đình"],
            "synonyms": ["Yến chưng đường phèn 70ml"],
            "notes": yen_note,
            "sales_channel": "online",
        },
        {
            "sku": "KN-YDP70L6",
            "name": "KhaNest - Lốc yến chưng đường phèn (6 hũ)",
            "brand": "KhaNest",
            "category": "Yến sào",
            "retail_price": 238000,
            "target_users": ["gia đình"],
            "synonyms": ["Lốc yến chưng đường phèn (6 hũ)", "lốc 6 hũ"],
            "notes": yen_note,
            "sales_channel": "online",
        },
        {
            "sku": "KN-YDP70HQ",
            "name": "KhaNest - Hộp quà yến chưng đường phèn (6 hũ)",
            "brand": "KhaNest",
            "category": "Yến sào",
            "retail_price": 264000,
            "target_users": ["quà tặng", "gia đình"],
            "synonyms": ["Hộp quà yến chưng đường phèn (6 hũ)", "hộp quà"],
            "notes": yen_note,
            "sales_channel": "online",
        },
        {
            "sku": "DT-YDP70",
            "name": "DTNest - Yến chưng đường phèn 70ml",
            "brand": "DTNest",
            "category": "Yến sào",
            "retail_price": 50000,
            "target_users": ["gia đình"],
            "synonyms": ["Yến chưng đường phèn 70ml"],
            "notes": yen_note,
            "sales_channel": "online",
        },
        {
            "sku": "DT-YDP70L6",
            "name": "DTNest - Lốc yến chưng đường phèn (6 hũ)",
            "brand": "DTNest",
            "category": "Yến sào",
            "retail_price": 290000,
            "target_users": ["gia đình"],
            "synonyms": ["Lốc yến chưng đường phèn (6 hũ)", "lốc 6 hũ"],
            "notes": yen_note,
            "sales_channel": "online",
        },
        {
            "sku": "DT-YKD70",
            "name": "DTNest - Yến chưng không đường 70ml",
            "brand": "DTNest",
            "category": "Yến sào",
            "retail_price": 50000,
            "target_users": ["người ăn kiêng", "người lớn tuổi", "gia đình"],
            "synonyms": ["Yến chưng không đường 70ml", "yến không đường"],
            "notes": yen_note,
            "sales_channel": "online",
        },
        {
            "sku": "DT-YKD70HQ",
            "name": "DTNest - Hộp quà yến chưng không đường (6 hũ)",
            "brand": "DTNest",
            "category": "Yến sào",
            "retail_price": 319000,
            "target_users": ["người ăn kiêng", "người lớn tuổi", "quà tặng", "gia đình"],
            "synonyms": ["Hộp quà yến chưng không đường (6 hũ)", "hộp quà", "yến không đường"],
            "notes": yen_note,
            "sales_channel": "online",
        },
        {
            "sku": "DT-RT100",
            "name": "Okinawa - Rong nho tách nước (Gói zip 100g)",
            "brand": "Okinawa",
            "category": "Rong nho",
            "retail_price": 77000,
            "target_users": ["Người lớn", "người ăn kiêng"],
            "synonyms": ["Rong nho tách nước", "gói zip"],
            "notes": "Thành phần: Rong nho 90%, nước muối bão hòa 10%",
            "sales_channel": "online",
        },
        {
            "sku": "DT-RH100",
            "name": "Okinawa - Rong nho tách nước 100gr (Hộp 5 gói)",
            "brand": "Okinawa",
            "category": "Rong nho",
            "retail_price": 94000,
            "target_users": ["gia đình"],
            "synonyms": ["Rong nho tách nước 100gr (Hộp 5 gói)", "rong nho tách nước"],
            "notes": "Thành phần: Rong nho 90%, nước muối bão hòa 10%",
            "sales_channel": "online",
        },
        {
            "sku": "DT-RH240",
            "name": "Okinawa - Rong nho tách nước 240gr (Hộp 12 gói)",
            "brand": "Okinawa",
            "category": "Rong nho",
            "retail_price": 209000,
            "target_users": ["gia đình"],
            "synonyms": ["Rong nho tách nước 240gr (Hộp 12 gói)", "rong nho tách nước"],
            "notes": "Thành phần: Rong nho 90%, nước muối bão hòa 10%",
            "sales_channel": "online",
        },
        {
            "sku": "TTRN",
            "name": "Thạch thanh rong nho 3 vị (15 cây/Hộp)",
            "brand": "DT Food",
            "category": "Thạch rong nho",
            "retail_price": 77000,
            "target_users": ["gia đình"],
            "synonyms": ["thạch rong nho"],
            "notes": "Thành phần: Có 3 vị, Rong nho 3g",
            "sales_channel": "online",
        },
        {
            "sku": "TTRN500",
            "name": "Thạch thanh rong nho 500gr",
            "brand": "DT Food",
            "category": "Thạch rong nho",
            "retail_price": 66000,
            "target_users": ["gia đình"],
            "synonyms": ["thạch rong nho"],
            "notes": "Thành phần: Có 3 vị, Rong nho 3g",
            "sales_channel": "online",
        },
        {
            "sku": "TM4V",
            "name": "Thạch mềm rong nho 4 vị",
            "brand": "DT Food",
            "category": "Thạch rong nho",
            "retail_price": 238000,
            "target_users": ["gia đình"],
            "synonyms": ["thạch rong nho"],
            "notes": "Thành phần: chiết xuất rong nho 5%",
            "sales_channel": "online",
        },
        {
            "sku": "CYRN",
            "name": "Chè Yến Rong nho (chén)",
            "brand": "DT Food",
            "category": "Chè yến",
            "retail_price": 175000,
            "target_users": ["bồi bổ", "người lớn tuổi", "gia đình"],
            "synonyms": ["chè yến"],
            "notes": "Thành phần: tổ yến 10%, tinh chất rong nho 5%",
            "sales_channel": "online",
        },
        {
            "sku": "CYH2",
            "name": "Hộp 2 chè yến cao cấp (1 rong nho, 1 ngũ vị)",
            "brand": "DT Food",
            "category": "Chè yến",
            "retail_price": 330000,
            "target_users": ["quà tặng", "bồi bổ", "người lớn tuổi", "gia đình"],
            "synonyms": ["chè yến"],
            "notes": "Thành phần: CHÈ YẾN RONG NHO",
            "sales_channel": "online",
        },
        {
            "sku": "HCYTT",
            "name": "Hộp chè yến cao cấp Premium (2 rong nho, 2 ngũ vị)",
            "brand": "DT Food",
            "category": "Chè yến",
            "retail_price": 660000,
            "target_users": ["quà tặng", "bồi bổ", "người lớn tuổi", "gia đình"],
            "synonyms": ["chè yến"],
            "notes": "Thành phần: CHÈ YẾN RONG NHO",
            "sales_channel": "online",
        },
    ]


def _real_dt_promotions() -> dict[str, Any]:
    return {
        "shipping_policy": {
            "status": "active",
            "note": "Xử lý đơn trong 24h, giao hàng 3-5 ngày; phí giao hàng tính theo khu vực và đơn vị vận chuyển thực tế (chưa áp dụng freeship toàn quốc mặc định).",
        },
        "sku_promos": [
            {
                "id": "ctkm_mua7_tang1",
                "title": "Yến hũ lẻ 70ml, Khay màng co, Lốc 6 hũ & Chè yến chén — Mua 7 tặng 1 cùng mã",
                "enabled": True,
                "skus": ["KN-YDP70", "KN-YDP70L6", "DT-YDP70", "DT-YDP70L6", "DT-YKD70", "CYRN"],
                "buy_qty": 7,
                "free_qty": 1,
                "gift_type": "same_sku",
                "gift_unit": "",
            },
            {
                "id": "ctkm_mua6_tang1_rong_nho",
                "title": "Rong nho tách nước Okinawa — Mua 6 tặng 1 cùng mã",
                "enabled": True,
                "skus": ["DT-RT100", "DT-RH100", "DT-RH240"],
                "buy_qty": 6,
                "free_qty": 1,
                "gift_type": "same_sku",
                "gift_unit": "",
            },
            {
                "id": "ctkm_mua5_tang1_hop_qua",
                "title": "Hộp quà yến 6 hũ & Hộp chè yến cao cấp — Mua 5 tặng 1 cùng mã",
                "enabled": True,
                "skus": ["KN-YDP70HQ", "DT-YKD70HQ", "CYH2", "HCYTT"],
                "buy_qty": 5,
                "free_qty": 1,
                "gift_type": "same_sku",
                "gift_unit": "",
            },
            {
                "id": "ctkm_mua4_tang1_thach_thanh",
                "title": "Thạch thanh rong nho — Mua 4 tặng 1 cùng mã",
                "enabled": True,
                "skus": ["TTRN", "TTRN500"],
                "buy_qty": 4,
                "free_qty": 1,
                "gift_type": "same_sku",
                "gift_unit": "",
            },
            {
                "id": "ctkm_mua1_tang2_goi",
                "title": "Thạch mềm rong nho 4 vị & Baby Joy (5 vị) — Mua 1 hộp tặng 2 gói cùng loại",
                "enabled": True,
                "skus": ["TM4V"],
                "buy_qty": 1,
                "free_qty": 2,
                "gift_type": "bonus_item",
                "gift_unit": "gói cùng loại",
            },
        ],
    }


def _make_real_executor(tmp_path: Path, raw_user_message: str = "") -> AgentToolExecutor:
    db = Database(tmp_path / "real_dt_test.db")
    db.upsert_products(_real_dt_catalog())
    db.upsert_qa(
        {
            "id": "DT58",
            "category": "mua_si_ngoai_43_sku",
            "question": "DT Group có chính sách hỗ trợ vận chuyển và đổi trả cho đại lý không?",
            "answer": "Có, hệ thống phân phối được thiết kế đồng bộ, đảm bảo giao hàng nhanh chóng, an toàn và cam kết chất lượng 100% trên từng lô hàng.",
            "exact_keywords": "hỗ trợ vận chuyển đại lý|đổi trả cho đại lý|chính sách đại lý",
            "expanded_keywords": "đại lý có được đổi trả hàng không|chính sách đại lý",
            "related_tags": "chinh_sach_van_chuyen|doi_tra_dai_ly|ho_tro_dai_ly",
            "is_trap": 0,
        }
    )
    session = db.get_session("u_real_dt")
    return AgentToolExecutor(
        db=db,
        user_id="u_real_dt",
        channel="messenger",
        session=session,
        turn_id=1,
        identity={"brand_name": "DT Food — DT Group", "hotline": "0833 83 11 83", "email": "info@dtvietnam.com"},
        company_profile={
            "dia_chi": "KCN Đắc Lộc, P. Bắc Nha Trang, Khánh Hòa",
            "lien_he": {"hotline": "0833 83 11 83", "pkd_si": "0833.41.6868", "email": "info@dtvietnam.com"},
        },
        promotions=_real_dt_promotions(),
        policies_cfg={
            "policies": {
                "doi_tra": {"title": "Đổi trả & Hoàn tiền", "enabled": False, "content": ""},
                "bao_hanh": {"title": "Chính sách bảo hành", "enabled": False, "content": ""},
                "kiem_hang": {"title": "Kiểm hàng & Thử hàng", "enabled": False, "content": ""},
                "van_chuyen": {
                    "title": "Vận chuyển & Giao nhận",
                    "enabled": True,
                    "content": "Xử lý đơn trong vòng 24h. Giao hàng dự kiến 3-5 ngày; phí ship theo đơn vị vận chuyển.",
                },
            }
        },
        products=db.get_all_products(),
        qa_list=db.get_all_qa(),
        raw_user_message=raw_user_message,
        dry_run=True,
    )


def test_case02_quote_cart_resolves_khanest_loc_6_hu_not_dtnest_single(tmp_path: Path) -> None:
    msg = "Anh muốn mua lốc KhaNest yến đường phèn 6 hũ, giá bao nhiêu ạ?"
    for raw_sku in (
        "lốc KhaNest yến đường phèn 6 hũ",
        "KhaNest yến đường phèn 6 hũ",
        "KhaNest yến chưng đường phèn 70ml",
    ):
        ex = _make_real_executor(tmp_path, raw_user_message=msg)
        res = ex.execute("quote_cart", {"items": [{"sku": raw_sku, "qty": 1}]})
        assert res["ok"] is True, f"Failed for {raw_sku}: {res}"
        assert res["items"][0]["sku"] == "KN-YDP70L6", f"For {raw_sku}, got {res['items'][0]}"
        assert res["total_price"] == 238000


def test_case08_quote_cart_resolves_khanest_hop_qua_6_hu_with_buy5_get1(tmp_path: Path) -> None:
    msg = "Mua 5 hộp quà KhaNest yến chưng đường phèn 6 hũ thì được tặng thêm không em?"
    for raw_sku in (
        "hộp quà KhaNest yến chưng đường phèn 6 hũ",
        "KhaNest yến chưng đường phèn 6 hũ",
        "hộp KhaNest yến chưng đường phèn 6 hũ",
    ):
        ex = _make_real_executor(tmp_path, raw_user_message=msg)
        res = ex.execute("quote_cart", {"items": [{"sku": raw_sku, "qty": 5}]})
        assert res["ok"] is True, f"Failed for {raw_sku}: {res}"
        assert res["items"][0]["sku"] == "KN-YDP70HQ", f"For {raw_sku}, got {res['items'][0]}"
        assert res["total_price"] == 1320000
        assert any("tặng 1 hộp cùng loại" in g.lower() for g in res["gifts"])


def test_resolve_sku_multi_item_no_cross_bleed_and_conflicting_pack_hint_ignored(tmp_path: Path) -> None:
    # Review Focus #1: multi-item cart must NOT bleed brand/pack from raw_user_message across items
    ex_multi = _make_real_executor(
        tmp_path, raw_user_message="cho anh đặt 1 lốc KhaNest đường phèn 6 hũ và 2 hũ DTNest đường phèn 70ml"
    )
    res_m = ex_multi.execute(
        "quote_cart",
        {
            "items": [
                {"sku": "lốc KhaNest yến đường phèn 6 hũ", "qty": 1},
                {"sku": "DTNest yến chưng đường phèn 70ml", "qty": 2},
            ]
        },
    )
    assert res_m["ok"] is True
    assert [it["sku"] for it in res_m["items"]] == ["KN-YDP70L6", "DT-YDP70"]
    assert res_m["total_price"] == 238000 + 100000

    # Review Focus #2: conflicting pack cues in user_hint ("lốc" AND "hũ lẻ") must NOT override raw_sku
    ex_swap = _make_real_executor(
        tmp_path, raw_user_message="đổi từ lốc sang hũ lẻ KhaNest yến chưng đường phèn nhé"
    )
    res_s = ex_swap.execute("quote_cart", {"items": [{"sku": "KhaNest yến chưng đường phèn hũ lẻ", "qty": 2}]})
    assert res_s["ok"] is True
    assert res_s["items"][0]["sku"] == "KN-YDP70"
    assert res_s["total_price"] == 82000


def test_case03_04_05_01_search_products_narrows_specific_sku_and_triggers_single_image(
    tmp_path: Path,
) -> None:
    # Case 03: DTNest yến chưng không đường hũ 70ml -> ONLY DT-YKD70 (NO hộp quà, NO rong nho DT-RT100)
    ex3 = _make_real_executor(tmp_path, raw_user_message="DTNest yến chưng không đường hũ 70ml giá bao nhiêu ạ?")
    r3 = ex3.execute("search_products", {"query": "DTNest yến chưng không đường hũ 70ml"})
    assert [p["sku"] for p in r3["products"]] == ["DT-YKD70"]
    assert len(ex3.resolved_output_cards()) == 1

    # Case 04: Rong nho Okinawa gói zip 100g -> ONLY DT-RT100 (NO CYRN, NO other packs)
    ex4 = _make_real_executor(
        tmp_path, raw_user_message="Rong nho Okinawa gói zip 100g bên mình bán bao nhiêu một gói vậy em?"
    )
    r4 = ex4.execute("search_products", {"query": "Rong nho Okinawa gói zip 100g"})
    assert [p["sku"] for p in r4["products"]] == ["DT-RT100"]
    assert len(ex4.resolved_output_cards()) == 1

    # Case 05: Hộp 5 gói rong nho Okinawa 100g -> ONLY DT-RH100 (NO CYH2/HCYTT, NO other packs)
    ex5 = _make_real_executor(
        tmp_path, raw_user_message="Hộp 5 gói rong nho Okinawa 100g giá hiện tại bao nhiêu vậy?"
    )
    r5 = ex5.execute("search_products", {"query": "Hộp 5 gói rong nho Okinawa 100g"})
    assert [p["sku"] for p in r5["products"]] == ["DT-RH100"]
    assert len(ex5.resolved_output_cards()) == 1

    # Case 01: KhaNest yến chưng đường phèn hũ 70ml -> ONLY KN-YDP70 (41.000đ)
    ex1 = _make_real_executor(
        tmp_path, raw_user_message="Chị ơi, KhaNest yến chưng đường phèn hũ 70ml giá bao nhiêu vậy?"
    )
    r1 = ex1.execute("search_products", {"query": "KhaNest yến chưng đường phèn hũ 70ml"})
    assert [p["sku"] for p in r1["products"]] == ["KN-YDP70"]


def test_case10_search_products_rong_nho_excludes_che_yen_and_includes_thach_groups(
    tmp_path: Path,
) -> None:
    ex = _make_real_executor(
        tmp_path, raw_user_message="Dạo này bên mình đang có ưu đãi gì cho các loại rong nho vậy em?"
    )
    r = ex.execute("search_products", {"query": "rong nho", "limit": 5})
    skus = [p["sku"] for p in r["products"]]
    assert skus[0] == "DT-RT100"
    assert not any(s in {"CYRN", "CYH2", "HCYTT"} for s in skus), f"Chè yến leaked into rong nho: {skus}"
    assert any(s in {"TTRN", "TTRN500"} for s in skus), f"Missing Thạch thanh rong nho: {skus}"
    assert "TM4V" in skus, f"Missing Thạch mềm rong nho 4 vị: {skus}"


def test_case11_escalate_wholesale_routes_to_pkd_and_asks_phone_region(tmp_path: Path) -> None:
    # Case 11 exact phrasing (with "chiết khấu")
    ex1 = _make_real_executor(
        tmp_path, raw_user_message="Anh lấy sỉ 20 lốc yến thì chiết khấu khoảng bao nhiêu?"
    )
    res1 = ex1.execute(
        "escalate_to_human",
        {"reason": "Khách hỏi mua sỉ 20 lốc yến, cần tư vấn chiết khấu và chính sách đại lý/sỉ."},
    )
    assert res1["ok"] is True
    assert res1.get("is_wholesale") is True
    assert res1.get("pkd_si") == "0833.41.6868"
    assert "0833.41.6868" in res1["message"]
    assert "phòng kinh doanh" in res1["message"].lower()
    assert "khu vực" in res1["message"].lower()
    assert "0833.41.6868" in ex1.fallback_render

    # Review Focus #3: wholesale phrasing WITHOUT "chiết khấu" ("lấy sỉ") still routes to PKD
    ex2 = _make_real_executor(tmp_path, raw_user_message="Anh lấy sỉ 20 lốc yến báo giá giúp anh")
    res2 = ex2.execute("escalate_to_human", {"reason": "Khách hỏi lấy sỉ 20 lốc yến"})
    assert res2.get("is_wholesale") is True
    assert res2.get("pkd_si") == "0833.41.6868"
    assert "0833.41.6868" in res2["message"]

    # Normal complaint MUST stay on general Hotline (NOT PKD)
    ex3 = _make_real_executor(tmp_path, raw_user_message="hũ yến nhận về bị vỡ rồi em ơi")
    res3 = ex3.execute("escalate_to_human", {"reason": "Khiếu nại hàng bị vỡ"})
    assert res3.get("is_wholesale") is False
    assert "0833 83 11 83" in res3["message"]
    assert "0833.41.6868" not in res3["message"]


def test_case13_disabled_policy_short_circuits_rag_and_blocks_dt58_and_brackets(
    tmp_path: Path,
) -> None:
    # Case 13: doi_tra disabled -> clean handoff ONLY, zero DT58 ("cam kết chất lượng 100%"), zero [Đổi trả...] bracket
    ex = _make_real_executor(
        tmp_path, raw_user_message="Nếu nhận hàng mà bị lỗi thì bên mình có đổi trả không ạ?"
    )
    res = ex.execute(
        "lookup_knowledge", {"query": "Nếu nhận hàng mà bị lỗi thì bên mình có đổi trả không ạ?", "topic": "policy"}
    )
    assert res["ok"] is True and res["found"] is True
    assert res.get("policy_disabled") is True
    assert "cam kết chất lượng 100%" not in res["facts"].lower()
    assert "hệ thống phân phối" not in res["facts"].lower()
    assert "[Đổi trả" not in ex.fallback_render
    assert "0833 83 11 83" in ex.fallback_render

    # Review Focus #4a: other disabled policies (bao_hanh, kiem_hang) also short-circuit cleanly
    for q in ("sản phẩm lỗi nhà sản xuất có bảo hành không", "giao tới có được đồng kiểm hàng không"):
        ex_p = _make_real_executor(tmp_path, raw_user_message=q)
        rp = ex_p.execute("lookup_knowledge", {"query": q, "topic": "policy"})
        assert rp.get("policy_disabled") is True
        assert "cam kết chất lượng 100%" not in rp["facts"].lower()
        assert "[" not in ex_p.fallback_render

    # Review Focus #4b: compound "phí ship và đổi trả" keeps shipping_policy + clean doi_tra handoff, zero DT58
    ex_cmp = _make_real_executor(tmp_path, raw_user_message="Phí ship bao nhiêu và nhận lỗi có đổi trả không?")
    rc = ex_cmp.execute("lookup_knowledge", {"query": "Phí ship bao nhiêu và nhận lỗi có đổi trả không?"})
    assert rc.get("policy_disabled") is True
    assert "3-5 ngày" in rc["facts"]
    assert "đổi trả" in rc["facts"].lower()
    assert "cam kết chất lượng 100%" not in rc["facts"].lower()


# --- Independent Review Fix Pass (Critical #1-#3, Important #4-#9) ---


def test_review_critical1_user_hint_no_overcharge_on_pack_swap_or_split_calls(tmp_path: Path) -> None:
    # Input A: swap from 6 hũ / lốc to 1 hũ without literal "lẻ" -> MUST stay single jar (NOT L6 5.8x overcharge!)
    ex_a1 = _make_real_executor(
        tmp_path, raw_user_message="lúc nãy anh hỏi lốc 6 hũ, giờ đổi sang 1 hũ KhaNest đường phèn nhé"
    )
    r_a1 = ex_a1.execute("quote_cart", {"items": [{"sku": "KhaNest yến chưng đường phèn 70ml", "qty": 1}]})
    assert r_a1["ok"] is True and r_a1["items"][0]["sku"] == "KN-YDP70" and r_a1["total_price"] == 41000

    ex_a2 = _make_real_executor(
        tmp_path, raw_user_message="đổi từ 6 hũ sang 1 hũ DTNest đường phèn"
    )
    r_a2 = ex_a2.execute("quote_cart", {"items": [{"sku": "DTNest yến chưng đường phèn 70ml", "qty": 1}]})
    assert r_a2["ok"] is True and r_a2["items"][0]["sku"] == "DT-YDP70" and r_a2["total_price"] == 50000

    # Input B: multi-brand message split into separate 1-item quote_cart call -> MUST NOT inherit "loc"
    ex_b = _make_real_executor(tmp_path, raw_user_message="1 lốc KhaNest + 2 hũ DTNest")
    r_b = ex_b.execute("quote_cart", {"items": [{"sku": "DTNest yến chưng đường phèn 70ml", "qty": 2}]})
    assert r_b["ok"] is True and r_b["items"][0]["sku"] == "DT-YDP70" and r_b["total_price"] == 100000


def test_review_critical2_generic_hop_6_hu_resolves_to_hop_qua_with_buy5_get1(tmp_path: Path) -> None:
    ex = _make_real_executor(tmp_path, raw_user_message="mua 5 hộp KhaNest yến chưng đường phèn 6 hũ")
    res = ex.execute("quote_cart", {"items": [{"sku": "KhaNest yến chưng đường phèn 6 hũ", "qty": 5}]})
    assert res["ok"] is True
    assert res["items"][0]["sku"] == "KN-YDP70HQ"
    assert res["total_price"] == 1320000
    assert any("tặng 1 hộp cùng loại" in g.lower() for g in res["gifts"])


def test_review_critical3_exact_offline_sku_name_cyh4_not_swapped_to_cyh2(tmp_path: Path) -> None:
    ex = _make_real_executor(tmp_path, raw_user_message="báo giá hộp chè yến cao cấp (2 rong nho, 2 ngũ vị)")
    ex.products.append(
        {
            "sku": "CYH4",
            "name": "Hộp chè yến cao cấp (2 rong nho, 2 ngũ vị)",
            "brand": "DTNest",
            "category": "Chè yến",
            "retail_price": 0,
            "target_users": ["qua_tang"],
            "synonyms": ["hộp chè yến 4 chén"],
            "notes": "",
            "sales_channel": "offline_only",
        }
    )
    ex.by_sku["CYH4"] = ex.products[-1]
    resolved = ex._resolve_sku("Hộp chè yến cao cấp (2 rong nho, 2 ngũ vị)")
    assert resolved is not None and resolved["sku"] == "CYH4"
    bad_quote = ex.execute("quote_cart", {"items": [{"sku": "Hộp chè yến cao cấp (2 rong nho, 2 ngũ vị)", "qty": 1}]})
    assert bad_quote["ok"] is False


def test_review_important4_compound_disabled_policy_note_and_address_preserved(tmp_path: Path) -> None:
    # Compound ship + doi_tra keeps shipping facts and note must NOT say "chỉ trả gọn phần chuyển nhân viên"
    ex_cmp = _make_real_executor(tmp_path, raw_user_message="Phí ship bao nhiêu và nhận lỗi có đổi trả không?")
    rc = ex_cmp.execute("lookup_knowledge", {"query": "Phí ship bao nhiêu và nhận lỗi có đổi trả không?"})
    assert rc.get("policy_disabled") is True
    assert "giữ đầy đủ thông tin" in str(rc.get("note") or "").lower()

    # Compound doi_tra + dia chi cong ty keeps company address while still blocking DT58
    ex_addr = _make_real_executor(tmp_path, raw_user_message="Chính sách đổi trả và địa chỉ công ty ở đâu?")
    ra = ex_addr.execute("lookup_knowledge", {"query": "Chính sách đổi trả và địa chỉ công ty ở đâu?"})
    assert "đắc lộc" in ra["facts"].lower()
    assert "cam kết chất lượng 100%" not in ra["facts"].lower()


def test_review_important5_hyphenated_brand_name_exact_match_narrows_to_single_sku(tmp_path: Path) -> None:
    ex = _make_real_executor(tmp_path, raw_user_message="DTNest yến chưng đường phèn 70ml giá bao nhiêu?")
    r = ex.execute("search_products", {"query": "DTNest yến chưng đường phèn 70ml"})
    assert [p["sku"] for p in r["products"]] == ["DT-YDP70"]
    assert len(ex.resolved_output_cards()) == 1


def test_review_important6_failover_empty_ready_sorts_by_cooldown_and_empty_response_short_cd(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _configure_fpt_primary_groq_backup(monkeypatch)
    now = time.monotonic()
    # FPT timed out (180s cooldown), Groq hit brief 429 (5s cooldown) -> empty ready MUST try Groq before FPT
    agent_core._MODEL_COOLDOWN_UNTIL[("https://token-api.fpt.ai/v1", "Qwen4-35B-A3B")] = now + 180.0
    agent_core._MODEL_COOLDOWN_UNTIL[("https://api.groq.com/openai/v1", "qwen/qwen3.8-27b")] = now + 5.0
    agent_core._MODEL_COOLDOWN_UNTIL[("https://api.groq.com/openai/v1", "openai/gpt-oss-120b")] = now + 10.0
    agent_core._MODEL_COOLDOWN_UNTIL[("https://api.groq.com/openai/v1", "openai/gpt-oss-20b")] = now + 10.0
    tried: list[str] = []

    async def fake_all_cd(messages, tools, *, model, timeout_sec, base_url="", api_key="", **kw):
        tried.append(model)
        return {"ok": True, "content": "Dạ ok ạ!", "tool_calls": [], "model": model, "status_code": 200, "error": None}

    monkeypatch.setattr(agent_core, "call_openai_with_tools", fake_all_cd)
    res, _ = asyncio.run(
        AgentCore()._call_with_failover([{"role": "user", "content": "hi"}], None, deadline=time.perf_counter() + 6.0)
    )
    assert res["ok"] is True
    assert tried[0] == "qwen/qwen3.8-27b", f"Should retry 5s-cooldown backup before 180s-cooldown primary, got {tried}"

    # empty_response should set short cooldown (<= 20s), NOT 180s outage cooldown
    _configure_fpt_primary_groq_backup(monkeypatch)

    async def fake_empty(messages, tools, *, model, timeout_sec, base_url="", api_key="", **kw):
        if "token-api.fpt.ai" in base_url:
            return {"ok": False, "content": "", "tool_calls": [], "model": model, "status_code": 200, "error": "empty_response"}
        return {"ok": True, "content": "Dạ ok ạ!", "tool_calls": [], "model": model, "status_code": 200, "error": None}

    monkeypatch.setattr(agent_core, "call_openai_with_tools", fake_empty)
    asyncio.run(
        AgentCore()._call_with_failover([{"role": "user", "content": "hi"}], None, deadline=time.perf_counter() + 6.0)
    )
    cd = agent_core._MODEL_COOLDOWN_UNTIL.get(("https://token-api.fpt.ai/v1", "Qwen4-35B-A3B"), 0.0) - time.monotonic()
    assert cd <= 20.0, f"empty_response should not trigger 180s global cooldown, got {cd:.1f}s"


def test_review_important7_negated_pack_form_in_user_hint_allows_loc_inheritance(tmp_path: Path) -> None:
    ex = _make_real_executor(tmp_path, raw_user_message="lấy 1 lốc KhaNest, không lấy hộp quà")
    res = ex.execute("quote_cart", {"items": [{"sku": "KhaNest yến chưng đường phèn", "qty": 1}]})
    assert res["ok"] is True and res["items"][0]["sku"] == "KN-YDP70L6" and res["total_price"] == 238000


def test_review_important8_wholesale_negation_and_so_luong_lon(tmp_path: Path) -> None:
    # Negated wholesale -> NOT wholesale
    ex_no1 = _make_real_executor(tmp_path, raw_user_message="Anh mua 2 hũ yến thôi, không phải mua sỉ đâu")
    r_no1 = ex_no1.execute("escalate_to_human", {"reason": "Khách cần nhân viên tư vấn"})
    assert r_no1.get("is_wholesale") is False

    ex_no2 = _make_real_executor(tmp_path, raw_user_message="Anh bán lẻ thôi, không lấy sỉ")
    r_no2 = ex_no2.execute("escalate_to_human", {"reason": "Khách cần hỗ trợ"})
    assert r_no2.get("is_wholesale") is False

    # Bulk "số lượng lớn" -> IS wholesale (PKD)
    ex_bulk = _make_real_executor(tmp_path, raw_user_message="Anh muốn mua số lượng lớn 50 thùng yến")
    r_bulk = ex_bulk.execute("escalate_to_human", {"reason": "Khách hỏi mua số lượng lớn 50 thùng"})
    assert r_bulk.get("is_wholesale") is True and r_bulk.get("pkd_si") == "0833.41.6868"


def test_review_important9_baby_joy_vi_vai_and_tat_ca_yen(tmp_path: Path) -> None:
    ex = _make_real_executor(tmp_path, raw_user_message="Baby Joy vị vải giá nhiêu")
    ex.products.extend(
        [
            {
                "sku": "BJVD",
                "name": "Baby Joy - Nước trái cây yến sào rong nho (vị dâu)",
                "brand": "Baby Joy",
                "category": "Nước Baby Joy",
                "retail_price": 330000,
                "target_users": ["trẻ em"],
                "synonyms": ["nước baby joy vị dâu"],
                "notes": "",
                "sales_channel": "online",
            },
            {
                "sku": "BJVV",
                "name": "Baby Joy - Nước trái cây yến sào rong nho (vị vải)",
                "brand": "Baby Joy",
                "category": "Nước Baby Joy",
                "retail_price": 330000,
                "target_users": ["trẻ em"],
                "synonyms": ["nước baby joy vị vải"],
                "notes": "",
                "sales_channel": "online",
            },
        ]
    )
    r_vai = ex.execute("search_products", {"query": "Baby Joy vị vải"})
    assert r_vai["products"][0]["sku"] == "BJVV"

    # "tất cả các loại yến" must NOT let "ca" match "trai cay" (Baby Joy) above Yến sào
    ex_all = _make_real_executor(tmp_path, raw_user_message="tất cả các loại yến")
    ex_all.products.extend(ex.products[-2:])
    r_all = ex_all.execute("search_products", {"query": "tất cả các loại yến", "limit": 5})
    assert all(not p["sku"].startswith("BJ") for p in r_all["products"][:3])





