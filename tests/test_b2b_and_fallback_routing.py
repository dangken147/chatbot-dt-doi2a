"""Regression tests cho Case #17 (B2B partnership -> PKD handoff) & Case #18 (context-aware fallback & smalltalk)."""

from __future__ import annotations

import asyncio
import json

import app.config as cfg
import app.engine as eng_mod
from app.database import Database
from app.engine import ChatEngine
from app.guardrails import is_b2b_partnership_inquiry
from app.pricing import normalize_text


def _setup_env(tmp_path, monkeypatch):
    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    (data_dir / "bot_identity.json").write_text(
        json.dumps(
            {
                "brand_name": "DT Food — DT Group",
                "short_name": "DT Food",
                "hotline": "0833 83 11 83",
                "website": "https://sieuthidt.com",
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    (data_dir / "company_profile.json").write_text(
        json.dumps(
            {
                "ten_phap_nhan": "Công ty Cổ phần DT Food",
                "lien_he": {
                    "hotline": "0833 83 11 83",
                    "pkd_si": "0833.41.6868",
                    "email": "info@dtvietnam.com",
                },
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    (data_dir / "promotions.json").write_text(json.dumps({}, ensure_ascii=False), encoding="utf-8")
    (data_dir / "policies.json").write_text(json.dumps({}, ensure_ascii=False), encoding="utf-8")

    monkeypatch.setattr(cfg, "DATA_DIR", data_dir)
    monkeypatch.setattr(cfg.settings, "llm_mode", "offline")

    db = Database(tmp_path / "b2b_test.db")
    db.upsert_products(
        [
            {
                "sku": "DT-YKD70",
                "stt": 1,
                "name": "DTNest - Yến chưng không đường 70ml",
                "brand": "DTNest",
                "category": "Yến sào",
                "retail_price": 50000,
                "synonyms": ["yến chưng không đường"],
                "target_users": ["người lớn tuổi"],
            }
        ]
    )
    engine = ChatEngine(db)
    return engine, db


def test_case_17_b2b_partnership_routes_to_pkd_handoff_and_creates_ticket(tmp_path, monkeypatch):
    engine, db = _setup_env(tmp_path, monkeypatch)
    prompts = [
        ("u_b2b_1", "bên mình có muốn hợp tác với doanh nghiệp bên anh k"),
        ("u_b2b_2", "anh muốn chào hàng nguyên liệu cho công ty em"),
        ("u_b2b_3", "công ty anh muốn gửi hồ sơ năng lực"),
    ]
    for uid, msg in prompts:
        res = asyncio.run(engine.chat(uid, msg))
        assert res["intent"] == "handoff", (msg, res)
        assert res["mode_used"] == "deterministic_handoff", (msg, res)
        assert res["support_saved"] is not None, (msg, res)
        assert "0833.41.6868" in res["reply"], res["reply"]
        assert "info@dtvietnam.com" in res["reply"], res["reply"]
        assert "chưa có thông tin khớp" not in res["reply"].lower(), res["reply"]
        assert "nhắn rõ tên sản phẩm" not in res["reply"].lower(), res["reply"]
        assert res["reply"].lower().count("hoặc") <= 1, res["reply"]

    assert len(db.list_support_tickets()) == 3


def test_b2b_guard_does_not_hijack_company_info_qa():
    assert is_b2b_partnership_inquiry(normalize_text("DT Group bắt đầu xuất khẩu với đối tác quốc tế từ năm nào?")) is False
    assert is_b2b_partnership_inquiry(normalize_text("DT Group hợp tác hỗ trợ nông dân địa phương như thế nào?")) is False
    assert is_b2b_partnership_inquiry(normalize_text("bên mình có muốn hợp tác với doanh nghiệp bên anh k")) is True


def test_non_retail_fallback_omits_product_name_prompt_and_includes_contact(tmp_path, monkeypatch):
    engine, _ = _setup_env(tmp_path, monkeypatch)

    # Non-retail inquiry -> keeps "chưa có thông tin khớp", gives Hotline + email, does NOT ask for product name
    r_hr = asyncio.run(engine.chat("u_hr_1", "bên mình có tuyển dụng kế toán tháng này không"))
    assert r_hr["mode_used"] == "deterministic_fallback", r_hr
    assert "chưa có thông tin khớp" in r_hr["reply"].lower(), r_hr["reply"]
    assert "0833 83 11 83" in r_hr["reply"], r_hr["reply"]
    assert "info@dtvietnam.com" in r_hr["reply"], r_hr["reply"]
    assert "nhắn rõ tên sản phẩm" not in r_hr["reply"].lower(), r_hr["reply"]

    # Retail/domain inquiry outside catalog -> still keeps product name prompt
    r_retail = asyncio.run(engine.chat("u_ret_1", "shop có bán sâm ngọc linh không"))
    assert r_retail["mode_used"] == "deterministic_fallback", r_retail
    assert "nhắn rõ tên sản phẩm" in r_retail["reply"].lower(), r_retail["reply"]


def test_case_18_ngay_mai_e_ranh_k_handles_b2b_continuity_and_standalone_smalltalk(tmp_path, monkeypatch):
    engine, db = _setup_env(tmp_path, monkeypatch)

    # Case 18A: After B2B handoff -> "ngày mai e rảnh k" keeps handoff continuity (no duplicate ticket)
    r1 = asyncio.run(engine.chat("u_c18_b2b", "bên mình có muốn hợp tác với doanh nghiệp bên anh k"))
    assert r1["intent"] == "handoff" and r1["support_saved"] is not None
    r2 = asyncio.run(engine.chat("u_c18_b2b", "ngày mai e rảnh k"))
    assert r2["intent"] == "handoff", r2
    assert r2["support_saved"] is None
    assert "chưa có thông tin khớp" not in r2["reply"].lower(), r2["reply"]
    assert len(db.list_support_tickets()) == 1

    # Case 18B: Standalone casual "ngày mai e rảnh k" -> smalltalk sandbox (no Hotline fallback)
    r_solo = asyncio.run(engine.chat("u_c18_solo", "ngày mai e rảnh k"))
    assert r_solo["intent"] == "greeting_smalltalk", r_solo
    assert "chưa có thông tin khớp" not in r_solo["reply"].lower(), r_solo["reply"]


def test_case_20_benefit_and_unmarked_questions_never_hijacked_by_smalltalk(tmp_path, monkeypatch):
    engine, _ = _setup_env(tmp_path, monkeypatch)

    # Case 20A: After featured list, "có cái nào ăn tốt cho da kh em" -> product consultation, NOT smalltalk
    r1 = asyncio.run(engine.chat("u_c20_a", "em liệt kê cho anh 1 vài sản phẩm nổi bật nhé"))
    assert r1["intent"] == "product_price_recommend"
    r2 = asyncio.run(engine.chat("u_c20_a", "có cái nào ăn tốt cho da kh em"))
    assert r2["intent"] == "product_price_recommend", r2
    assert r2["intent"] != "greeting_smalltalk", r2
    assert "trợ lý ai" not in r2["reply"].lower(), r2["reply"]

    # Case 20B: Turn 1 benefit question with empty last_products -> grounded product discovery, NOT smalltalk
    r_turn1 = asyncio.run(engine.chat("u_c20_b", "có cái nào ăn tốt cho da kh em"))
    assert r_turn1["intent"] == "product_price_recommend", r_turn1
    assert "trợ lý ai" not in r_turn1["reply"].lower(), r_turn1["reply"]

    # Case 20C: Unmarked no-'?' factual/capability questions must NOT be hijacked by smalltalk
    for idx, q in enumerate(
        (
            "có chứng nhận xuất khẩu sang Mỹ kh em",
            "giao hàng mất mấy ngày em",
            "người ăn chay dùng được kh em",
        )
    ):
        rq = asyncio.run(engine.chat(f"u_c20_q_{idx}", q))
        assert rq["intent"] != "greeting_smalltalk", (q, rq)

