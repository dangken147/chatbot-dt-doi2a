"""TDD tests cho Case #44 và 5 nhóm biên (search ranking, buy-X-get-Y verifier, last_products grounding, history poisoning)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from app import agent_core, llm_client
from app.agent_core import AgentCore
from app.agent_tools import AgentToolExecutor
from app.database import Database
from tests.test_agent_core import _enable_live_settings, _run_turn
from tests.test_agent_tools import (
    _sample_identity,
    _sample_policies,
    _sample_profile,
    _sample_promotions,
    _sample_qa,
)


def _realistic_catalog() -> list[dict[str, Any]]:
    """Danh mục mô phỏng cấu trúc thật của dt_chatbot.db với cả 5 category giao tên nhau."""
    return [
        {
            "sku": "KN-YDP70",
            "name": "KhaNest - Yến chưng đường phèn 70ml",
            "brand": "KhaNest",
            "category": "Yến sào",
            "retail_price": 41000,
            "target_users": ["gia đình"],
            "synonyms": ["yến sào", "yến chưng đường phèn"],
            "sales_channel": "online",
            "notes": "",
        },
        {
            "sku": "KN-YKT70",
            "name": "Khanest - Yến chưng dành cho trẻ em Taurine + Lysine",
            "brand": "KhaNest",
            "category": "Yến sào",
            "retail_price": 42000,
            "target_users": ["trẻ em", "gia đình"],
            "synonyms": ["yến trẻ em", "yến sào cho bé"],
            "sales_channel": "online",
            "notes": "",
        },
        {
            "sku": "DT-YKD70",
            "name": "DTNest - Yến chưng không đường 70ml",
            "brand": "DTNest",
            "category": "Yến sào",
            "retail_price": 50000,
            "target_users": ["người ăn kiêng", "người lớn tuổi", "gia đình"],
            "synonyms": ["yến không đường", "yến tiểu đường"],
            "sales_channel": "online",
            "notes": "",
        },
        {
            "sku": "DT-YKD70HQ",
            "name": "DTNest - Hộp quà yến chưng không đường (6 hũ)",
            "brand": "DTNest",
            "category": "Yến sào",
            "retail_price": 319000,
            "target_users": ["người ăn kiêng", "người lớn tuổi", "quà tặng", "gia đình"],
            "synonyms": ["hộp quà không đường"],
            "sales_channel": "online",
            "notes": "",
        },
        {
            "sku": "DT-YDP70",
            "name": "DTNest - Yến chưng đường phèn 70ml",
            "brand": "DTNest",
            "category": "Yến sào",
            "retail_price": 50000,
            "target_users": ["gia đình"],
            "synonyms": ["yến đường phèn"],
            "sales_channel": "online",
            "notes": "",
        },
        {
            "sku": "DT-YT800",
            "name": "DTNest - Yến tươi thố 800g",
            "brand": "DTNest",
            "category": "Yến sào",
            "retail_price": 1320000,
            "target_users": ["bồi bổ", "người lớn tuổi", "gia đình"],
            "synonyms": ["yến tươi"],
            "sales_channel": "online",
            "notes": "",
        },
        {
            "sku": "CYRN",
            "name": "Chè Yến Rong nho (chén)",
            "brand": "DTNest",
            "category": "Chè yến",
            "retail_price": 175000,
            "target_users": ["bồi bổ", "người lớn tuổi", "gia đình"],
            "synonyms": ["chè yến"],
            "sales_channel": "online",
            "notes": "",
        },
        {
            "sku": "DT-RT100",
            "name": "Okinawa - Rong nho tách nước (Gói zip 100g)",
            "brand": "Okinawa",
            "category": "Rong nho",
            "retail_price": 77000,
            "target_users": ["người lớn", "người ăn kiêng"],
            "synonyms": ["rong nho tách nước", "rong nho okinawa"],
            "sales_channel": "online",
            "notes": "",
        },
        {
            "sku": "TTRN500",
            "name": "Thạch thanh rong nho 500gr",
            "brand": "Okinawa",
            "category": "Thạch rong nho",
            "retail_price": 66000,
            "target_users": ["gia đình"],
            "synonyms": ["thạch rong nho", "thạch thanh"],
            "sales_channel": "online",
            "notes": "",
        },
        {
            "sku": "TM4V",
            "name": "Thạch mềm rong nho 4 vị",
            "brand": "Okinawa",
            "category": "Thạch rong nho",
            "retail_price": 238000,
            "target_users": ["trẻ em", "gia đình"],
            "synonyms": ["thạch mềm"],
            "sales_channel": "online",
            "notes": "",
        },
        {
            "sku": "BJVD",
            "name": "Baby Joy - Nước trái cây yến sào rong nho (vị dâu)",
            "brand": "Baby Joy",
            "category": "Nước Baby Joy",
            "retail_price": 330000,
            "target_users": ["trẻ em", "gia đình"],
            "synonyms": ["baby joy", "nước baby joy"],
            "sales_channel": "online",
            "notes": "",
        },
        {
            "sku": "BJVDL",
            "name": "Baby Joy - Nước trái cây yến sào rong nho (vị dưa lưới)",
            "brand": "Baby Joy",
            "category": "Nước Baby Joy",
            "retail_price": 330000,
            "target_users": ["trẻ em", "gia đình"],
            "synonyms": ["baby joy"],
            "sales_channel": "online",
            "notes": "",
        },
        {
            "sku": "BJVX",
            "name": "Baby Joy - Nước trái cây yến sào rong nho (vị xoài)",
            "brand": "Baby Joy",
            "category": "Nước Baby Joy",
            "retail_price": 330000,
            "target_users": ["trẻ em", "gia đình"],
            "synonyms": ["baby joy"],
            "sales_channel": "online",
            "notes": "",
        },
    ]


def _make_executor(tmp_path: Path, last_products: list[str] | None = None) -> tuple[AgentToolExecutor, dict[str, Any]]:
    db = Database(tmp_path / "case44.db")
    prods = _realistic_catalog()
    db.upsert_products(prods)
    session: dict[str, Any] = {
        "last_products": list(last_products or []),
        "order_state": {"turn_id": 1},
        "compact_state": {"customer_pronoun": "anh", "customer_region": "neutral"},
        "history": [],
    }
    ex = AgentToolExecutor(
        db=db,
        user_id="u_c44",
        channel="messenger",
        session=session,
        turn_id=1,
        identity=_sample_identity(),
        company_profile=_sample_profile(),
        promotions=_sample_promotions(),
        policies_cfg=_sample_policies(),
        products=db.get_all_products(),
        qa_list=_sample_qa(),
        dry_run=True,
    )
    return ex, session


def test_search_products_category_ranking_yen_sao_rong_nho_no_sugar_yen_tuoi_and_featured(tmp_path: Path) -> None:
    # 1. "Yến sào" phải ưu tiên danh mục Yến sào, KHÔNG trả toàn Baby Joy
    ex, _ = _make_executor(tmp_path)
    res_yen = ex.execute("search_products", {"query": "Yến sào", "limit": 5})
    yen_skus = [p["sku"] for p in res_yen["products"]]
    assert yen_skus[:3] and all(not s.startswith("BJ") for s in yen_skus[:3])

    # 2. "Rong nho" phải đưa Okinawa Rong nho tách nước lên #1 (trên Thạch thanh rong nho)
    ex, _ = _make_executor(tmp_path)
    res_rn = ex.execute("search_products", {"query": "Rong nho", "limit": 5})
    assert res_rn["products"][0]["sku"] == "DT-RT100"

    # 3. "không đường" TUYỆT ĐỐI không lẫn SKU đường phèn hay chè yến có đường
    ex, _ = _make_executor(tmp_path)
    res_kd = ex.execute("search_products", {"query": "không đường", "limit": 5})
    kd_skus = [p["sku"] for p in res_kd["products"]]
    assert {"DT-YKD70", "DT-YKD70HQ"}.issubset(set(kd_skus))
    assert all(s in {"DT-YKD70", "DT-YKD70HQ", "DT-RT100"} for s in kd_skus)

    # 4. "yến tươi" chỉ trả đúng dòng Yến tươi (không đệm yến chưng/chè yến)
    ex, _ = _make_executor(tmp_path)
    res_yt = ex.execute("search_products", {"query": "yến tươi", "limit": 5})
    assert [p["sku"] for p in res_yt["products"]] == ["DT-YT800"]

    # 5. "nổi bật" / "" trả đa dạng đại diện từ nhiều danh mục (>=4 category khác nhau)
    ex, _ = _make_executor(tmp_path)
    res_feat = ex.execute("search_products", {"query": "nổi bật", "limit": 5})
    by_sku = {p["sku"]: p["category"] for p in _realistic_catalog()}
    feat_cats = {by_sku[p["sku"]] for p in res_feat["products"]}
    assert len(feat_cats) >= 4


def test_search_products_resolves_ordinal_from_last_products_without_clobbering_list(tmp_path: Path) -> None:
    orig_list = ["BJVD", "BJVDL", "BJVX"]
    ex, session = _make_executor(tmp_path, last_products=orig_list)

    for q in ("sản phẩm số 1", "mẫu 1", "mẫu số 1", "2"):
        res = ex.execute("search_products", {"query": q})
        assert res["count"] == 1
        expected_sku = "BJVDL" if q == "2" else "BJVD"
        assert res["products"][0]["sku"] == expected_sku
        assert "trẻ em" in res["products"][0]["target_users"]
        # Không ghi đè mất danh sách 3 mẫu để khách còn hỏi tiếp "mẫu 2", "mẫu 3"
        assert session["last_products"] == orig_list


def test_verify_agent_reply_allows_equivalent_buy_get_shorthand_and_blocks_hallucination() -> None:
    src_bj = "1. Baby Joy - Nước trái cây yến sào rong nho (vị dâu): 330.000đ (Ưu đãi: Mua 1 hộp tặng 2 gói cùng loại)"
    src_yn = "1. KhaNest - Yến chưng đường phèn 70ml: 41.000đ (Ưu đãi: Mua 7 tặng 1 hũ cùng loại)"

    ok_bj, why_bj = llm_client.verify_agent_reply(
        "Dạ mẫu Baby Joy vị dâu giá 330.000đ, hiện có ưu đãi mua 1 tặng 2 cùng loại ạ.",
        src_bj,
        allow_long_summary=True,
    )
    assert ok_bj is True, f"Unexpected reject: {why_bj}"

    ok_yn, why_yn = llm_client.verify_agent_reply(
        "Dạ KhaNest đường phèn 70ml giá 41.000đ, đang có ưu đãi mua 7 hũ tặng 1 hũ cùng loại ạ.",
        src_yn,
        allow_long_summary=True,
    )
    assert ok_yn is True, f"Unexpected reject: {why_yn}"

    # Bịa sai tỷ lệ vẫn phải bị chặn cứng
    ok_bad, why_bad = llm_client.verify_agent_reply(
        "Dạ mẫu này đang có ưu đãi mua 1 tặng 1 hấp dẫn lắm ạ!",
        src_yn,
        allow_long_summary=True,
    )
    assert ok_bad is False
    assert "hallucinated_promo" in why_bad


def test_agent_dynamic_prompt_includes_target_users_and_grounds_prices_past_4_messages(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _enable_live_settings(monkeypatch)
    db = Database(tmp_path / "case44_ctx.db")
    db.upsert_products(_realistic_catalog())
    for q in _sample_qa():
        db.upsert_qa(q)

    session = db.get_session("u_ctx")
    session["last_products"] = ["BJVD", "BJVDL"]
    # 6 tin nhắn gần nhất KHÔNG còn chứa giá 330.000đ (đã trôi khỏi recent_history[-4:])
    session["history"] = [
        {"role": "user", "content": "giới thiệu mẫu 1"},
        {"role": "assistant", "content": "Dạ bên em có Baby Joy vị dâu và dưa lưới ạ."},
        {"role": "user", "content": "hạn dùng lâu không em"},
        {"role": "assistant", "content": "Dạ hạn dùng 12 tháng kể từ ngày sản xuất ạ."},
        {"role": "user", "content": "bảo quản sao em"},
        {"role": "assistant", "content": "Dạ bảo quản nơi khô ráo thoáng mát ạ."},
    ]
    captured_sys: list[str] = []

    async def fake_llm(messages, tools, *, model, timeout_sec, **kw):
        captured_sys.extend(str(m["content"]) for m in messages if m["role"] == "system")
        return {
            "ok": True,
            "content": "Dạ mẫu số 1 là Baby Joy vị dâu giá 330.000đ, rất phù hợp cho trẻ em và gia đình anh ạ!",
            "tool_calls": [],
            "model": model,
            "status_code": 200,
            "error": None,
        }

    monkeypatch.setattr(agent_core, "call_openai_with_tools", fake_llm)
    res = _run_turn(AgentCore(), db, session, "mẫu số 1 có phù hợp cho bé không em", turn_id=4)

    sys_blob = "\n".join(captured_sys)
    assert "trẻ em" in sys_blob
    assert "330.000đ" in res["reply"]
    assert "phù hợp cho trẻ em" in res["reply"].lower()
    assert not res["matched_level"].startswith("verifier_fallback:")


def test_agent_filters_poisoned_fallback_history_and_logs_verifier_reason(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _enable_live_settings(monkeypatch)
    db = Database(tmp_path / "case44_hist.db")
    db.upsert_products(_realistic_catalog())
    for q in _sample_qa():
        db.upsert_qa(q)

    session = db.get_session("u_hist")
    session["last_products"] = ["BJVD"]
    session["history"] = [
        {"role": "user", "content": "mẫu nào hợp cho bé"},
        {
            "role": "assistant",
            "content": "Dạ để đảm bảo thông tin chính xác nhất, anh nhắn rõ tên sản phẩm cần xem hoặc gọi Hotline 0833 83 11 83 để bên em hỗ trợ ngay nhé!",
        },
    ]

    captured_msgs: list[dict[str, Any]] = []

    async def fake_llm_bad_price(messages, tools, *, model, timeout_sec, **kw):
        captured_msgs.extend(messages)
        # Bịa giá 999.000đ cả lần đầu lẫn lần repair -> buộc rơi verifier fallback
        return {
            "ok": True,
            "content": "Dạ mẫu này giá 999.000đ ạ.",
            "tool_calls": [],
            "model": model,
            "status_code": 200,
            "error": None,
        }

    monkeypatch.setattr(agent_core, "call_openai_with_tools", fake_llm_bad_price)
    res = _run_turn(AgentCore(), db, session, "mẫu số 1 có phù hợp cho bé không em", turn_id=5)

    # Tin fallback cũ không được bơm vào messages gửi LLM
    sent_assistant_texts = [str(m.get("content") or "") for m in captured_msgs if m["role"] == "assistant"]
    assert all("để đảm bảo thông tin chính xác nhất" not in t.lower() for t in sent_assistant_texts)
    # Khi rơi fallback cuối phải gắn rõ verifier_fallback:<reason> vào matched_level
    assert res["matched_level"].startswith("verifier_fallback:unverified_price")
