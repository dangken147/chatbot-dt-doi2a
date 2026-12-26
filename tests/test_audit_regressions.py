"""Regression tests for pure-code cleanup rounds (0 live AI API calls)."""

from __future__ import annotations

import asyncio
import sqlite3

import httpx
import pytest

import app.config as cfg
import app.qa_rag as qa_rag
from app.database import Database


def test_database_connect_closes_connection_on_exit(tmp_path):
    """Mục 6: `with db._connect() as conn:` phải đóng hẳn SQLite handle khi thoát."""
    db = Database(tmp_path / "close_check.db")
    with db._connect() as conn:
        assert conn.execute("SELECT 1").fetchone()[0] == 1
    with pytest.raises(sqlite3.ProgrammingError):
        conn.execute("SELECT 1")


def test_qa_rag_closes_sqlite_connection(tmp_path, monkeypatch):
    """Mục 6: `_load_or_sync_vectors` phải đóng SQLite connection sau khi đồng bộ."""
    db = Database(tmp_path / "rag_close.db")
    opened: list[sqlite3.Connection] = []
    real_connect = sqlite3.connect

    def spy_connect(*args, **kwargs):
        conn = real_connect(*args, **kwargs)
        opened.append(conn)
        return conn

    monkeypatch.setattr(qa_rag.sqlite3, "connect", spy_connect)
    qa_list = [{"id": "Q1", "question": "Yến sào có đường không?", "answer": "Có dòng không đường."}]
    vecs = qa_rag._load_or_sync_vectors(qa_list, db_path=db.db_path)
    assert "Q1" in vecs
    assert len(opened) == 1
    with pytest.raises(sqlite3.ProgrammingError):
        opened[0].execute("SELECT 1")


def test_conftest_blocks_live_network_and_isolates_env():
    """Mục 11: pytest mặc định phải khóa offline, cô lập ENV_PATH/DB_PATH và chặn httpx thật."""
    assert cfg.settings.llm_mode == "offline"
    assert cfg.ENV_PATH != cfg.BASE_DIR / ".env"
    cfg.settings.reload()
    assert cfg.settings.db_path != cfg.BASE_DIR / "dt_chatbot.db"
    assert cfg.settings.llm_mode == "offline"

    async def _try_live_get():
        async with httpx.AsyncClient() as client:
            await client.get("https://example.com")

    with pytest.raises(RuntimeError, match="pytest"):
        asyncio.run(_try_live_get())


def _sample_catalog_round2() -> list[dict]:
    return [
        {
            "sku": "DT-YTT800",
            "stt": 1,
            "name": "DTNest - Yến tươi thố 800g",
            "brand": "DTNest",
            "retail_price": 1450000,
            "target_users": ["gia đình", "người lớn tuổi"],
            "notes": "Yến tươi chưng thố 800g",
            "sales_channel": "online",
        },
        {
            "sku": "DT-RT100",
            "stt": 2,
            "name": "Okinawa - Rong nho tách nước (Gói zip 100g)",
            "brand": "Okinawa",
            "retail_price": 77000,
            "target_users": ["người lớn", "ăn kiêng"],
            "notes": "Rong nho hữu cơ tách nước",
            "sales_channel": "online",
        },
        {
            "sku": "DT-YKD70",
            "stt": 3,
            "name": "DTNest - Yến chưng không đường 70ml",
            "brand": "DTNest",
            "retail_price": 50000,
            "target_users": ["người tiểu đường", "người lớn tuổi"],
            "notes": "Không đường",
            "sales_channel": "online",
        },
        {
            "sku": "CYRN",
            "stt": 4,
            "name": "Chè Yến Rong nho (chén)",
            "brand": "DTNest",
            "retail_price": 175000,
            "target_users": ["gia đình"],
            "notes": "Chè yến chén",
            "sales_channel": "online",
        },
    ]


def test_search_products_allows_yen_tho_800g_and_blocks_raw_yen_tho(tmp_path):
    """Mục 1A: 'yến thố' / 'yến thố 800g' phải tìm thấy SKU thố 800g; 'yến thô' mới bị chặn."""
    from app.agent_tools import AgentToolExecutor

    db = Database(tmp_path / "yentho.db")
    prods = _sample_catalog_round2()
    db.upsert_products(prods)
    ex = AgentToolExecutor(
        db=db,
        user_id="u_yentho",
        channel="web",
        turn_id=1,
        session=db.get_session("u_yentho"),
        products=prods,
        qa_list=[],
        promotions={},
        identity={"hotline": "0833 83 11 83"},
        company_profile={},
        policies_cfg={"policies": {}},
    )

    import unicodedata
    from app.llm_client import verify_agent_reply

    nfd_yen_tho = unicodedata.normalize("NFD", "yến thố")
    for allowed_q in ("yến thố", "yến thố 800g", "yen tho 800g", nfd_yen_tho):
        res = ex.execute("search_products", {"query": allowed_q})
        skus = [p["sku"] for p in (res.get("products") or [])]
        assert "DT-YTT800" in skus, f"Query '{allowed_q}' bị chặn nhầm: {res}"

    nfd_raw_nest = unicodedata.normalize("NFD", "yến thô 800g")
    for blocked_q in ("yến thô", "tổ yến thô", "yen tho", nfd_raw_nest):
        res = ex.execute("search_products", {"query": blocked_q})
        assert res["count"] == 0, f"Query '{blocked_q}' phải bị chặn hàng ngoài danh mục: {res}"

    facts_800 = "DTNest - Yến tươi thố 800g: 1.450.000đ"
    ok_bowl, rsn_bowl = verify_agent_reply("Dạ yến thố 800g bên em giá 1.450.000đ ạ.", facts_800)
    assert ok_bowl, rsn_bowl
    ok_raw, rsn_raw = verify_agent_reply("Dạ tổ yến thô bên em giá 1.450.000đ ạ.", facts_800)
    assert not ok_raw and "yen tho" in rsn_raw


def test_agent_l2_cache_preserves_diacritics_and_invalidates_on_policy_or_promo_edit(tmp_path):
    """Mục 1B: L2 key giữ dấu tiếng Việt và đổi ngay khi nội dung policy hoặc promotions thay đổi."""
    from app.agent_core import _build_agent_l2_key

    db = Database(tmp_path / "l2key.db")
    session = db.get_session("u_l2key")
    prods = _sample_catalog_round2()
    identity = {"hotline": "0833 83 11 83"}
    pol1 = {"policies": {"van_chuyen": {"enabled": True, "content": "Freeship đơn từ 500k"}}}
    pol2 = {"policies": {"van_chuyen": {"enabled": True, "content": "Freeship đơn từ 300k"}}}
    promo1 = {"sku_promos": [{"sku": "DT-RT100", "buy_qty": 6, "free_qty": 1}]}
    promo2 = {"sku_promos": [{"sku": "DT-RT100", "buy_qty": 5, "free_qty": 1}]}

    k_raw = _build_agent_l2_key(
        raw_text="yến thô giá bao nhiêu",
        session=session,
        db=db,
        identity=identity,
        policies_cfg=pol1,
        promotions=promo1,
        products=prods,
        qa_list=[],
    )
    k_bowl = _build_agent_l2_key(
        raw_text="yến thố giá bao nhiêu",
        session=session,
        db=db,
        identity=identity,
        policies_cfg=pol1,
        promotions=promo1,
        products=prods,
        qa_list=[],
    )
    assert k_raw != k_bowl

    k_bowl_punct = _build_agent_l2_key(
        raw_text="yến thố giá bao nhiêu?!",
        session=session,
        db=db,
        identity=identity,
        policies_cfg=pol1,
        promotions=promo1,
        products=prods,
        qa_list=[],
    )
    assert k_bowl == k_bowl_punct

    k_pol2 = _build_agent_l2_key(
        raw_text="yến thố giá bao nhiêu",
        session=session,
        db=db,
        identity=identity,
        policies_cfg=pol2,
        promotions=promo1,
        products=prods,
        qa_list=[],
    )
    assert k_bowl != k_pol2

    k_promo2 = _build_agent_l2_key(
        raw_text="yến thố giá bao nhiêu",
        session=session,
        db=db,
        identity=identity,
        policies_cfg=pol1,
        promotions=promo2,
        products=prods,
        qa_list=[],
    )
    assert k_bowl != k_promo2


def test_product_phrases_do_not_falsely_lock_customer_pronoun(tmp_path):
    """Mục 2: Cụm sản phẩm/địa danh không khóa nhầm xưng hô, còn họ tên thật vẫn nhận diện."""
    from app.engine import ChatEngine

    db = Database(tmp_path / "pron.db")
    db.upsert_products(_sample_catalog_round2())
    eng = ChatEngine(db)

    for idx, phrase in enumerate(
        (
            "rong nho hữu cơ",
            "hộp quà công ty",
            "ở siêu thị nào",
            "giao về đức trọng",
            "đồ hữu cơ",
            "đang ở công ty",
            "làm quà công ty",
            "đường phèn hữu cơ",
            "tặng Trần Văn Nam",
        )
    ):
        res = asyncio.run(eng.chat(f"u_phrase_{idx}", phrase))
        assert res["customer_pronoun"] == "anh/chị", f"'{phrase}' khóa nhầm -> {res['customer_pronoun']}"

    # Ngay cả khi đang có đơn active, tin nhắn địa chỉ không được khóa nhầm xưng hô
    sess_ord = db.get_session("u_ord_addr")
    db.save_session("u_ord_addr", sess_ord["history"], {"active": True})
    res_addr = asyncio.run(eng.chat("u_ord_addr", "huyện đức trọng"))
    assert res_addr["customer_pronoun"] == "anh/chị"

    res_name = asyncio.run(eng.chat("u_real_name", "Trần Văn Nam"))
    assert res_name["customer_pronoun"] == "anh"


def test_engine_chat_returns_slimmed_trace_with_masked_phones(tmp_path, monkeypatch):
    """Mục 8A: trace trả về từ engine.chat và summary['error'] phải che SĐT và giới hạn kích thước."""
    import json

    import app.agent_core as agent_core
    from app.engine import ChatEngine

    entry = agent_core._summarize_tool_trace_entry(
        "quote_cart",
        {"items": [{"sku": "0912345678", "qty": 1}]},
        {"ok": False, "error": "Không tìm thấy sản phẩm '0912345678'"},
    )
    assert "0912345678" not in json.dumps(entry, ensure_ascii=False)

    db = Database(tmp_path / "trace_mask.db")
    db.upsert_products(_sample_catalog_round2())
    eng = ChatEngine(db)

    async def fake_run_turn(self, **kwargs):
        return {
            "reply": "Dạ em đã ghi nhận ạ.",
            "intent": "general_chat",
            "matched_level": "agent_direct",
            "mode_used": "agent_live",
            "cards": [],
            "order_saved": None,
            "support_saved": None,
            "tool_calls_log": [],
            "trace": {
                "model_used": "test-model",
                "rounds": 1,
                "cache_hit": False,
                "attempts": [],
                "tools": [
                    {
                        "name": "quote_cart",
                        "args": {"note": "Gọi lại 0912345678 " + ("x" * 400)},
                        "ok": False,
                        "summary": {"error": "SĐT 0912345678 không hợp lệ"},
                    }
                ],
                "verifier": {"ok": True, "reason": "", "repaired": False, "fallback": False},
            },
        }

    monkeypatch.setattr(agent_core.AgentCore, "run_turn", fake_run_turn)
    res = asyncio.run(eng.chat("u_trace_1", "xin chào"))
    blob = json.dumps(res["trace"], ensure_ascii=False)
    assert "0912345678" not in blob
    assert len(res["trace"]["tools"][0]["args"]["note"]) <= 240


def test_agent_l2_cache_does_not_share_mutable_target_users_list(tmp_path, monkeypatch):
    """Mục 8B: L2 cache replay không chia sẻ chung list target_users giữa các lượt gọi."""
    import app.agent_core as agent_core

    monkeypatch.setattr(cfg.settings, "llm_mode", "live")
    monkeypatch.setattr(cfg.settings, "llm_api_key", "sk-test")
    monkeypatch.setattr(cfg.settings, "llm_base_url", "https://example.invalid/v1")
    monkeypatch.setattr(cfg.settings, "llm_model", "test-model")
    monkeypatch.setattr(cfg.settings, "llm_cache_ttl_sec", 300)

    db = Database(tmp_path / "l2_copy.db")
    prods = _sample_catalog_round2()
    db.upsert_products(prods)

    calls = {"n": 0}

    async def fake_llm(messages, tools, *, model, timeout_sec, **kw):
        calls["n"] += 1
        if calls["n"] == 1:
            return {
                "ok": True,
                "content": "",
                "tool_calls": [
                    {
                        "id": "c1",
                        "name": "search_products",
                        "arguments": {"query": "rong nho 100g"},
                        "raw_arguments": '{"query": "rong nho 100g"}',
                    }
                ],
                "model": model,
                "status_code": 200,
                "error": None,
            }
        return {
            "ok": True,
            "content": "Dạ Okinawa - Rong nho tách nước (Gói zip 100g) giá 77.000đ ạ.",
            "tool_calls": [],
            "model": model,
            "status_code": 200,
            "error": None,
        }

    monkeypatch.setattr(agent_core, "call_openai_with_tools", fake_llm)
    core = agent_core.AgentCore()

    r1 = asyncio.run(
        core.run_turn(
            db=db,
            user_id="u_copy_1",
            channel="web",
            raw_text="rong nho gói zip 100g giá sao",
            session=db.get_session("u_copy_1"),
            products=prods,
            qa_list=[],
            promotions={},
            identity={"hotline": "0833 83 11 83"},
            company_profile={},
            policies_cfg={"policies": {}},
        )
    )
    assert r1["cards"]
    r1["cards"][0]["target_users"].append("MUTATED")

    r2 = asyncio.run(
        core.run_turn(
            db=db,
            user_id="u_copy_2",
            channel="web",
            raw_text="rong nho gói zip 100g giá sao",
            session=db.get_session("u_copy_2"),
            products=prods,
            qa_list=[],
            promotions={},
            identity={"hotline": "0833 83 11 83"},
            company_profile={},
            policies_cfg={"policies": {}},
        )
    )
    assert r2["mode_used"] == "agent_l2_cache"
    assert "MUTATED" not in r2["cards"][0]["target_users"]


def test_verifier_tool_fallback_sets_reason_and_skips_l2_cache(tmp_path, monkeypatch):
    """Mục 8C: Khi rơi vào executor.fallback_render do Verifier từ chối, phải đánh dấu fallback và KHÔNG cache vào L2."""
    import app.agent_core as agent_core

    monkeypatch.setattr(cfg.settings, "llm_mode", "live")
    monkeypatch.setattr(cfg.settings, "llm_api_key", "sk-test")
    monkeypatch.setattr(cfg.settings, "llm_base_url", "https://example.invalid/v1")
    monkeypatch.setattr(cfg.settings, "llm_model", "test-model")
    monkeypatch.setattr(cfg.settings, "llm_cache_ttl_sec", 300)

    db = Database(tmp_path / "ver_fb.db")
    prods = _sample_catalog_round2()
    db.upsert_products(prods)

    step = {"n": 0}

    async def fake_llm(messages, tools, *, model, timeout_sec, **kw):
        step["n"] += 1
        if step["n"] in (1, 4):
            return {
                "ok": True,
                "content": "",
                "tool_calls": [
                    {
                        "id": f"c{step['n']}",
                        "name": "search_products",
                        "arguments": {"query": "rong nho 100g"},
                        "raw_arguments": '{"query": "rong nho 100g"}',
                    }
                ],
                "model": model,
                "status_code": 200,
                "error": None,
            }
        return {
            "ok": True,
            "content": "Dạ sản phẩm này giá bịa 999.000đ ạ.",
            "tool_calls": [],
            "model": model,
            "status_code": 200,
            "error": None,
        }

    monkeypatch.setattr(agent_core, "call_openai_with_tools", fake_llm)
    core = agent_core.AgentCore()

    r1 = asyncio.run(
        core.run_turn(
            db=db,
            user_id="u_vfb_1",
            channel="web",
            raw_text="rong nho 100g bao nhiêu",
            session=db.get_session("u_vfb_1"),
            products=prods,
            qa_list=[],
            promotions={},
            identity={"hotline": "0833 83 11 83"},
            company_profile={},
            policies_cfg={"policies": {}},
        )
    )
    assert r1["matched_level"].startswith("verifier_fallback:tool_fallback:")
    assert r1["trace"]["verifier"]["fallback"] is True

    r2 = asyncio.run(
        core.run_turn(
            db=db,
            user_id="u_vfb_2",
            channel="web",
            raw_text="rong nho 100g bao nhiêu",
            session=db.get_session("u_vfb_2"),
            products=prods,
            qa_list=[],
            promotions={},
            identity={"hotline": "0833 83 11 83"},
            company_profile={},
            policies_cfg={"policies": {}},
        )
    )
    assert r2["mode_used"] != "agent_l2_cache"


def test_no_tool_product_recovery_preserves_product_intent(tmp_path, monkeypatch):
    """Mục 8D: Recovery sản phẩm gần nhất khi LLM không gọi tool phải giữ intent product_price_recommend."""
    import app.agent_core as agent_core

    monkeypatch.setattr(cfg.settings, "llm_mode", "live")
    monkeypatch.setattr(cfg.settings, "llm_api_key", "sk-test")
    monkeypatch.setattr(cfg.settings, "llm_base_url", "https://example.invalid/v1")
    monkeypatch.setattr(cfg.settings, "llm_model", "test-model")

    db = Database(tmp_path / "rec_intent.db")
    prods = _sample_catalog_round2()
    db.upsert_products(prods)

    async def fake_llm(messages, tools, *, model, timeout_sec, **kw):
        return {
            "ok": True,
            "content": "Dạ yến sào chén không đường giá 850.000đ ạ.",
            "tool_calls": [],
            "model": model,
            "status_code": 200,
            "error": None,
        }

    monkeypatch.setattr(agent_core, "call_openai_with_tools", fake_llm)
    res = asyncio.run(
        agent_core.AgentCore().run_turn(
            db=db,
            user_id="u_rec_1",
            channel="web",
            raw_text="cho anh xem ảnh mẫu yến sào chén kh đường đi em",
            session=db.get_session("u_rec_1"),
            products=prods,
            qa_list=[],
            promotions={},
            identity={"hotline": "0833 83 11 83"},
            company_profile={},
            policies_cfg={"policies": {}},
        )
    )
    assert res["matched_level"].startswith("verifier_fallback:recovered:")
    assert res["intent"] == "product_price_recommend"


def test_save_promotions_preserves_shipping_policy_and_retail_note(tmp_path, monkeypatch):
    """Mục 4: Lưu khuyến mãi kèm sku_promos nhưng thiếu shipping_policy KHÔNG được xóa trắng ghi chú vận chuyển."""
    import json

    data_dir = tmp_path / "data"
    data_dir.mkdir()
    monkeypatch.setattr(cfg, "DATA_DIR", data_dir)
    (data_dir / "promotions.json").write_text(
        json.dumps(
            {
                "currency": "VNĐ",
                "allow_stacking": False,
                "shipping_policy": {"status": "active", "note": "Freeship đơn từ 500k"},
                "promo_rules_demo": {
                    "buy_x_get_y": {"enabled": False, "buy_qty": 0, "free_qty": 0},
                    "order_threshold_discount": {"enabled": False, "min_subtotal": 0, "discount_amount": 0},
                    "default_live_retail_promo": {"enabled": True, "note": "Ưu đãi bán lẻ trực tiếp"},
                },
                "sku_promos": [],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    saved = cfg.save_promotions(
        {
            "currency": "VNĐ",
            "allow_stacking": False,
            "promo_rules_demo": {
                "buy_x_get_y": {"enabled": False, "buy_qty": 0, "free_qty": 0},
                "order_threshold_discount": {"enabled": False, "min_subtotal": 0, "discount_amount": 0},
            },
            "sku_promos": [],
        }
    )
    assert saved["shipping_policy"]["note"] == "Freeship đơn từ 500k"
    assert saved["promo_rules_demo"]["default_live_retail_promo"]["note"] == "Ưu đãi bán lẻ trực tiếp"


def test_frontend_ngrok_polling_promotions_and_race_guards():
    """Mục 3, 4, 5 & A2: Lazy-load graphFrame, chống rò timer polling, vá live.note, chống race hội thoại, xóa ai_map.html."""
    import re
    from pathlib import Path

    root = Path(__file__).resolve().parent.parent
    index_html = (root / "static" / "index.html").read_text(encoding="utf-8")
    graph_html = (root / "static" / "graph.html").read_text(encoding="utf-8")
    sim_html = (root / "static" / "customer_sim.html").read_text(encoding="utf-8")

    # A2: Xóa hẳn static/ai_map.html và cầu nối chết
    assert not (root / "static" / "ai_map.html").exists()
    assert "function switchGraphSubtab" not in index_html
    assert 'ev.data.type === "nav_tab"' not in index_html

    # Mục 3: graphFrame phải tải lười data-src, đồng bộ load + graph_active, không nhúng src="/graph?embed=1" sẵn
    assert not re.search(r'<iframe[^>]*id="graphFrame"[^>]*\ssrc="/graph\?embed=1"', index_html)
    assert 'data-src="/graph?embed=1"' in index_html
    assert 'addEventListener("load", _syncGraphFrameActive)' in index_html
    assert "pollGen" in index_html
    assert "document.hidden" in graph_html and "graph_active" in graph_html
    assert "embedActive: !_isEmbedGraph" in graph_html
    assert "if (isPollingAllowed()) pollNow(false);" in graph_html
    assert "clearTimeout(pollTimer)" in sim_html and "visibilitychange" in sim_html
    assert "function escapeHtml(" not in sim_html

    # Mục 4: không còn ReferenceError live.note và savePromotions không gửi fallback ghi đè shipping_policy trên đĩa
    assert "|| live.note" not in index_html
    assert "shipping_policy: state.promotions?.shipping_policy" not in index_html

    # Mục 5: loadConversationDetail có biến chống đè phản hồi cũ và preserveActive
    assert "convLoadSeq" in index_html
    assert "preserveActive" in index_html


