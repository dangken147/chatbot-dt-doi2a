"""Bộ kiểm thử cô lập 100% (không chạm dt_chatbot.db hay data/*.json thật) ghim đủ 5 tình huống Review Focus."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import app.config as cfg
import app.main as main_mod
from app.database import Database
from app.engine import ChatEngine
from app.pricing import calculate_promo_trap


def run_async(coro):
    return asyncio.run(coro)


@pytest.fixture()
def isolated_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Cô lập hoàn toàn DB, thư mục data/, prompts/ và .env vào tmp_path."""
    data_dir = tmp_path / "data"
    prompts_dir = data_dir / "prompts"
    prompts_dir.mkdir(parents=True)

    (data_dir / "bot_identity.json").write_text(
        json.dumps(
            {
                "brand_name": "",
                "short_name": "",
                "hotline": "",
                "website": "",
                "tone_style": "",
                "persona_rules": "",
                "greeting_text": "",
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    (data_dir / "company_profile.json").write_text("{}", encoding="utf-8")
    (data_dir / "promotions.json").write_text(
        json.dumps(
            {
                "currency": "VNĐ",
                "allow_stacking": False,
                "shipping_policy": {"status": "", "note": ""},
                "promo_rules_demo": {
                    "buy_x_get_y": {"enabled": False, "buy_qty": 0, "free_qty": 0},
                    "order_threshold_discount": {"enabled": False, "min_subtotal": 0, "discount_amount": 0},
                    "default_live_retail_promo": {"enabled": False, "note": ""},
                },
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    env_file = tmp_path / ".env"
    env_file.write_text("LLM_MODE=offline\nMETA_VERIFY_TOKEN=test_verify_123\n", encoding="utf-8")

    monkeypatch.setattr(cfg, "DATA_DIR", data_dir)
    monkeypatch.setattr(cfg, "PROMPTS_DIR", prompts_dir)
    monkeypatch.setattr(cfg, "ENV_PATH", env_file)
    monkeypatch.setattr(cfg.settings, "llm_mode", "offline")
    monkeypatch.setattr(cfg.settings, "meta_verify_token", "test_verify_123")
    monkeypatch.setattr(cfg.settings, "prompt_version_file", None)

    temp_db = Database(db_path=tmp_path / "isolated.db")
    temp_engine = ChatEngine(temp_db)
    monkeypatch.setattr(main_mod, "db", temp_db)
    monkeypatch.setattr(main_mod, "engine", temp_engine)

    return TestClient(main_mod.app), temp_db, temp_engine


# =========================================================================
# TEST 0: XÁC NHẬN VỎ RỖNG THẬT SẠCH 100% (READ-ONLY)
# =========================================================================
def test_00_real_workspace_stays_empty_shell():
    assert not (cfg.STATIC_DIR / "shop_nhom1_demo.html").exists()
    assert not (cfg.STATIC_DIR / "widget.js").exists()
    assert not (cfg.DATA_DIR / "products_43sku.json").exists()
    assert not (cfg.DATA_DIR / "qa_knowledge.csv").exists()
    assert cfg.load_bot_identity()["brand_name"] == ""
    assert cfg.load_company_profile() == {}

    client = TestClient(main_mod.app)
    assert client.get("/").status_code == 200
    assert client.get("/graph").status_code == 200
    assert client.get("/shop-demo").status_code == 404
    h = client.get("/api/health").json()
    assert h["products_count"] == 0
    assert h["qa_count"] == 0
    assert h["conversations_count"] == 0
    assert h["orders_count"] == 0


# =========================================================================
# REVIEW FOCUS 1: VỎ RỖNG KHÔNG RÒ RỈ BẤT KỲ DỮ LIỆU CŨ NÀO
# =========================================================================
def test_01_empty_shell_zero_legacy_leakage(isolated_env):
    client, _, _ = isolated_env
    forbidden_tokens = ("Siêu Thị DT", "DT Food", "DT-YKD70", "0833", "43 SKU", "43 sản phẩm", "86.000đ")

    for msg in [
        "Xin chào",
        "Uống cái này chữa tiểu đường được không?",
        "Cho tôi gặp nhân viên",
        "Món 22k với món 42k tính sao?",
        "Đặt hàng giúp mình",
    ]:
        res = client.post(
            "/api/chat",
            json={"user_id": "empty_u", "message": msg, "channel": "messenger", "dry_run": True},
        ).json()
        for tok in forbidden_tokens:
            assert tok not in res["reply"], f"Rò rỉ '{tok}' khi nhắn '{msg}': {res['reply']}"


# =========================================================================
# REVIEW FOCUS 2: Q01 KHÔNG PHẢI CÂU CHÀO + ƯU TIÊN greeting_text TAB 1
# =========================================================================
def test_02_greeting_uses_identity_not_hardcoded_q01(isolated_env):
    client, _, _ = isolated_env
    # Đội tự đặt Q01 là câu giá sản phẩm (không phải lời chào)
    assert client.post(
        "/api/qa",
        json={
            "id": "Q01",
            "category": "gia",
            "question": "Trà hoa cúc giá bao nhiêu?",
            "exact_keywords": "tra hoa cuc",
            "answer": "Dạ trà hoa cúc 150.000đ/hộp ạ.",
        },
    ).status_code == 200
    assert client.put(
        "/api/context/identity",
        json={
            "brand_name": "Tiệm Trà Xanh",
            "greeting_text": "Chào bạn đến với {brand_name}! Bạn muốn tìm trà gì ạ?",
        },
    ).status_code == 200

    res = client.post(
        "/api/chat",
        json={"user_id": "u_greet", "message": "Xin chào shop", "channel": "messenger"},
    ).json()
    assert "Chào bạn đến với Tiệm Trà Xanh" in res["reply"]
    assert "150.000đ" not in res["reply"]


# =========================================================================
# REVIEW FOCUS 3: BỘ TÍNH GIỎ HÀNG ĐỘNG 100% THEO SKU MỚI TỰ THÊM
# =========================================================================
def test_03_dynamic_multi_sku_cart_without_hardcoded_patterns(isolated_env):
    client, _, _ = isolated_env
    client.post(
        "/api/products",
        json={
            "sku": "SP-A",
            "name": "Trà Ô Long Đặc Biệt",
            "retail_price": 50000,
            "synonyms": ["tra o long"],
        },
    )
    client.post(
        "/api/products",
        json={
            "sku": "SP-B",
            "name": "Mật Ong Rừng Nguyên Chất",
            "retail_price": 120000,
            "synonyms": ["mat ong rung"],
        },
    )

    # Test theo mã SKU mới
    r1 = client.post(
        "/api/chat",
        json={"user_id": "u_cart", "message": "Tính giúp mình 2 SP-A + 1 SP-B", "channel": "messenger"},
    ).json()
    assert r1["mode_used"] == "deterministic_pricing"
    assert "220.000đ" in r1["reply"]

    # Test theo tên sản phẩm mới nhập (không cần regex hardcode)
    r2 = client.post(
        "/api/chat",
        json={
            "user_id": "u_cart",
            "message": "Lấy 3 hộp trà ô long với 1 chai mật ong rừng tổng bao nhiêu?",
            "channel": "messenger",
        },
    ).json()
    assert r2["mode_used"] == "deterministic_pricing"
    assert "270.000đ" in r2["reply"]


# =========================================================================
# REVIEW FOCUS 4: HỒ SƠ CÔNG TY (company_profile.json) ĐI THẬT VÀO NÃO BOT
# =========================================================================
def test_04_company_profile_live_wired_into_replies(isolated_env):
    client, _, _ = isolated_env
    assert client.put(
        "/api/context/company",
        json={
            "ten_cong_ty": "Công ty Cổ phần Minh Tâm",
            "dia_chi": "88 Lê Thánh Tôn, Nha Trang",
            "chung_nhan": ["ISO 22000", "HACCP"],
        },
    ).status_code == 200

    res = client.post(
        "/api/chat",
        json={"user_id": "u_comp", "message": "Địa chỉ công ty ở đâu vậy shop?", "channel": "messenger"},
    ).json()
    assert res["intent"] == "company_profile"
    assert "88 Lê Thánh Tôn, Nha Trang" in res["reply"]


# =========================================================================
# REVIEW FOCUS 5: TAB 3 dry_run=true KHÔNG LÀM BẨN TAB 5 LỊCH SỬ CHAT
# =========================================================================
def test_05_promo_toggle_and_dry_run_keeps_history_clean(isolated_env):
    client, _, _ = isolated_env

    # Khi khuyến mãi đang TẮT -> không kích hoạt hard_pricing_promo_trap
    r_off = client.post(
        "/api/chat",
        json={
            "user_id": "promo_sandbox",
            "message": "2 món 22k + 1 món 42k tính sao?",
            "channel": "web",
            "dry_run": True,
        },
    ).json()
    assert r_off["intent"] != "hard_pricing_promo_trap"

    # Bật cả 2 quy tắc khuyến mãi ở Tab 3 (không cộng dồn) -> 86.000đ
    promo_on = {
        "currency": "VNĐ",
        "allow_stacking": False,
        "shipping_policy": {"status": "active", "note": "Ship 25k"},
        "promo_rules_demo": {
            "buy_x_get_y": {"enabled": True, "buy_qty": 2, "free_qty": 1},
            "order_threshold_discount": {"enabled": True, "min_subtotal": 50000, "discount_amount": 10000},
            "default_live_retail_promo": {"enabled": False, "note": ""},
        },
    }
    assert client.put("/api/promotions", json=promo_on).status_code == 200

    r_no_stack = client.post(
        "/api/chat",
        json={
            "user_id": "promo_sandbox",
            "message": "2 món 22k + 1 món 42k tính sao?",
            "channel": "web",
            "dry_run": True,
        },
    ).json()
    assert r_no_stack["intent"] == "hard_pricing_promo_trap"
    assert "86.000đ" in r_no_stack["reply"]

    # Bật cộng dồn -> 76.000đ
    promo_on["allow_stacking"] = True
    assert client.put("/api/promotions", json=promo_on).status_code == 200
    r_stack = client.post(
        "/api/chat",
        json={
            "user_id": "promo_sandbox",
            "message": "2 món 22k + 1 món 42k tính sao?",
            "channel": "web",
            "dry_run": True,
        },
    ).json()
    assert "76.000đ" in r_stack["reply"]

    # Quan trọng: Tab 5 Lịch sử chat vẫn phải SẠCH (0 hội thoại vì dry_run=true)
    assert client.get("/api/conversations").json()["total"] == 0


# =========================================================================
# TEST 6: META WEBHOOK (GET VERIFY + is_echo) + ĐẶT ĐƠN 6 BƯỚC + MARK SYNCED
# =========================================================================
def test_06_webhook_is_echo_and_order_flow_6_steps(isolated_env):
    client, db, eng = isolated_env

    # Meta GET Verify
    assert (
        client.get(
            "/webhook",
            params={
                "hub.mode": "subscribe",
                "hub.verify_token": "test_verify_123",
                "hub.challenge": "CH_777",
            },
        ).text
        == "CH_777"
    )
    assert (
        client.get(
            "/webhook",
            params={"hub.mode": "subscribe", "hub.verify_token": "BAD", "hub.challenge": "1"},
        ).status_code
        == 403
    )

    # Meta Simulator lọc is_echo=true & lưu lịch sử kênh messenger
    sim_echo = client.post(
        "/api/webhook/simulate",
        json={"sender_id": "PAGE_1", "text": "tin page", "is_echo": True},
    ).json()
    assert sim_echo["skipped_echo"] == 1
    assert sim_echo["processed_count"] == 0

    sim_ok = client.post(
        "/api/webhook/simulate",
        json={"sender_id": "CUST_99", "text": "Xin chào", "is_echo": False},
    ).json()
    assert sim_ok["processed_count"] == 1
    assert client.get("/api/conversations?channel=messenger").json()["total"] == 1

    # Đặt đơn 6 bước + kiểm tra SĐT 10 số + mark_order_synced
    db.upsert_product({"sku": "HOP-01", "name": "Hộp Quà Tết", "retail_price": 250000})
    uid = "u_ord_6"
    r1 = run_async(eng.chat(uid, "Đặt cho mình 2 hộp HOP-01"))
    assert "Bước 1/6" in r1["reply"]
    run_async(eng.chat(uid, "Trần Văn B"))
    assert "chưa hợp lệ" in run_async(eng.chat(uid, "0912345"))["reply"]
    run_async(eng.chat(uid, "0912345678"))
    r_conf = run_async(eng.chat(uid, "12 Nguyễn Thiện Thuật, Nha Trang"))
    assert "500.000đ" in r_conf["reply"]
    r_done = run_async(eng.chat(uid, "Xác nhận"))
    saved = r_done["order_saved"]
    assert saved is not None
    assert saved["total_price"] == 500000

    # Kiểm chứng helper mark_order_synced
    db.mark_order_synced(saved["id"])
    assert db.list_orders()[0]["sheet_synced"] == 1
    assert calculate_promo_trap([(22000, 2), (42000, 1)], allow_stacking=False)["payable"] == 86000


# =========================================================================
# SUITE CHỐNG LOẠN CONTEXT & CHỐNG BỊA CHO MODEL 4B ("NGU")
# =========================================================================
def _patch_mock_4b(monkeypatch: pytest.MonkeyPatch, reply_text: str, captured: list[dict] | None = None):
    """Giả lập server OpenAI-compatible của Model 4B và ghi lại payload gửi lên."""
    import httpx

    monkeypatch.setattr(cfg.settings, "llm_mode", "live")
    monkeypatch.setattr(cfg.settings, "llm_base_url", "http://mock-4b.local/v1")
    monkeypatch.setattr(cfg.settings, "llm_api_key", "mock-key")
    monkeypatch.setattr(cfg.settings, "llm_model", "mock-4b")

    class FakeResp:
        status_code = 200

        def raise_for_status(self):
            return None

        def json(self):
            return {"choices": [{"message": {"content": reply_text}}]}

    async def fake_post(self, url, headers=None, json=None):
        if captured is not None:
            captured.append({"url": url, "json": json})
        return FakeResp()

    monkeypatch.setattr(httpx.AsyncClient, "post", fake_post)


def test_07_output_verifier_blocks_hallucinated_price(isolated_env, monkeypatch):
    client, db, _ = isolated_env
    db.upsert_product({"sku": "SP-60", "name": "Sản phẩm mẫu 60k", "retail_price": 60000})
    captured: list[dict] = []
    # Giả lập Model 4B "ngu" tự bịa sai giá thành 40.000đ
    _patch_mock_4b(monkeypatch, "Dạ sản phẩm này giá chỉ 40.000đ thôi ạ!", captured)

    res = client.post(
        "/api/chat",
        json={"user_id": "u_v1", "message": "SP-60 giá bao nhiêu?", "channel": "messenger"},
    ).json()
    assert res["mode_used"] == "verified_fallback"
    assert "60.000đ" in res["reply"]
    assert "40.000đ" not in res["reply"]
    # Xác nhận đã gửi temperature=0.1 và <reminder> ở đáy prompt
    assert captured[0]["json"]["temperature"] == 0.1
    assert "<reminder>" in captured[0]["json"]["messages"][-1]["content"]


def test_08_output_verifier_blocks_unsafe_medical_and_freeship(isolated_env, monkeypatch):
    client, db, _ = isolated_env
    db.upsert_product({"sku": "SP-80", "name": "Trà thảo mộc 80k", "retail_price": 80000})

    # Ca 1: Model 4B bịa "freeship" không có trong dữ liệu
    _patch_mock_4b(monkeypatch, "Dạ SP-80 giá 80.000đ và freeship toàn quốc ạ!")
    r1 = client.post(
        "/api/chat",
        json={"user_id": "u_v2", "message": "SP-80 giá sao?", "channel": "messenger"},
    ).json()
    assert r1["mode_used"] == "verified_fallback"
    assert "freeship" not in r1["reply"].lower()

    # Ca 2: Model 4B bịa công dụng chữa khỏi bệnh
    _patch_mock_4b(monkeypatch, "Dạ SP-80 giá 80.000đ uống vào chữa khỏi bệnh tiểu đường ngay ạ!")
    r2 = client.post(
        "/api/chat",
        json={"user_id": "u_v3", "message": "SP-80 giá sao?", "channel": "messenger"},
    ).json()
    assert r2["mode_used"] == "verified_fallback"
    assert "chữa khỏi" not in r2["reply"].lower()


def test_09_output_verifier_blocks_rambling_over_450_chars(isolated_env, monkeypatch):
    client, db, _ = isolated_env
    db.upsert_product({"sku": "SP-90", "name": "Hộp mẫu 90k", "retail_price": 90000})
    _patch_mock_4b(monkeypatch, "Dạ SP-90 giá 90.000đ ạ. " + ("Nội dung lan man dài dòng. " * 25))

    res = client.post(
        "/api/chat",
        json={"user_id": "u_v4", "message": "SP-90 giá bao nhiêu?", "channel": "messenger"},
    ).json()
    assert res["mode_used"] == "verified_fallback"
    assert len(res["reply"]) <= 450


def test_10_bypass_llm_on_exact_and_trap_qa(isolated_env, monkeypatch):
    client, db, _ = isolated_env
    db.upsert_qa(
        {
            "id": "Q10",
            "category": "gia",
            "question": "Giá SP-10 bao nhiêu?",
            "exact_keywords": "gia sp-10",
            "answer": "Dạ SP-10 giá chuẩn 150.000đ ạ.",
        }
    )
    called: list[dict] = []
    _patch_mock_4b(monkeypatch, "Model 4B không được phép chạy ở đây", called)

    res = client.post(
        "/api/chat",
        json={"user_id": "u_v5", "message": "giá sp-10", "channel": "messenger"},
    ).json()
    assert res["mode_used"] == "deterministic_exact_qa"
    assert "150.000đ" in res["reply"]
    assert len(called) == 0


def test_11_intent_scoped_context_separates_product_and_company(isolated_env, monkeypatch):
    client, db, _ = isolated_env
    db.upsert_product({"sku": "SP-100", "name": "Hộp Trà Xanh 100k", "retail_price": 100000})
    client.put(
        "/api/context/company",
        json={"ten_cong_ty": "Công ty Alpha", "dia_chi": "99 Trần Phú, Nha Trang"},
    )

    # Nhánh 1: Hỏi giá sản phẩm -> context KHÔNG chứa hồ sơ công ty
    cap_prod: list[dict] = []
    _patch_mock_4b(monkeypatch, "Dạ Hộp Trà Xanh SP-100 có giá 100.000đ ạ.", cap_prod)
    r_prod = client.post(
        "/api/chat",
        json={"user_id": "u_sc1", "message": "SP-100 bao nhiêu tiền?", "channel": "messenger"},
    ).json()
    assert r_prod["mode_used"] == "live_llm"
    sys_prod = cap_prod[0]["json"]["messages"][0]["content"]
    assert "SP-100" in sys_prod
    assert "99 Trần Phú" not in sys_prod

    # Nhánh 2: Hỏi địa chỉ công ty -> context chứa hồ sơ công ty, KHÔNG chứa bảng SKU
    cap_comp: list[dict] = []
    _patch_mock_4b(monkeypatch, "Dạ công ty ở 99 Trần Phú, Nha Trang ạ.", cap_comp)
    r_comp = client.post(
        "/api/chat",
        json={"user_id": "u_sc2", "message": "Địa chỉ công ty ở đâu ạ?", "channel": "messenger"},
    ).json()
    assert r_comp["mode_used"] == "live_llm"
    sys_comp = cap_comp[0]["json"]["messages"][0]["content"]
    assert "99 Trần Phú" in sys_comp
    assert "SP-100" not in sys_comp


# =========================================================================
# SUITE DETERMINISTIC AUTO-COMPACT & MIGRATION DB CŨ
# =========================================================================
def test_12_auto_compact_triggers_and_preserves_early_slots_and_raw_log(isolated_env, monkeypatch):
    client, db, _ = isolated_env
    monkeypatch.setattr(cfg.settings, "compact_after_messages", 4)
    monkeypatch.setattr(cfg.settings, "compact_keep_recent", 2)
    db.upsert_product({"sku": "SP-01", "name": "Sữa Hạt Cho Bé", "retail_price": 120000})

    uid = "fb_long_chat"
    # Lượt 1: khách nêu ngân sách 300k, đối tượng trẻ em và SP-01
    client.post(
        "/api/chat",
        json={"user_id": uid, "message": "Mình có ngân sách 300k muốn mua SP-01 cho bé 5 tuổi", "channel": "messenger"},
    )
    # Lượt 2: hỏi tiếp
    client.post(
        "/api/chat",
        json={"user_id": uid, "message": "Có dễ uống không shop?", "channel": "messenger"},
    )
    # Lượt 3 (tổng 6 tin > ngưỡng 4) -> kích hoạt Auto-Compact
    r3 = client.post(
        "/api/chat",
        json={"user_id": uid, "message": "Giao hàng mất mấy ngày ạ?", "channel": "messenger"},
    ).json()

    assert r3["compacted"] is True
    assert "300.000đ" in r3["compact_summary"]
    assert "trẻ em" in r3["compact_summary"]
    assert "SP-01" in r3["compact_summary"]

    sess = db.get_session(uid)
    assert len(sess["history"]) == 2
    assert sess["compact_state"]["compacted_count"] >= 4
    assert sess["compact_state"]["budget"] == "300.000đ"
    assert sess["compact_state"]["audience"] == "trẻ em"
    assert "SP-01" in sess["compact_state"]["skus"]

    # Bảng chat_messages (Tab 5) vẫn phải giữ nguyên đủ 6 tin gốc không mất tin nào
    detail = client.get(f"/api/conversations/{uid}").json()
    assert detail["total"] == 6
    assert "300.000đ" in detail["compact_summary"]


def test_13_compacted_summary_injected_into_4b_and_accepted_by_verifier(isolated_env, monkeypatch):
    client, db, _ = isolated_env
    monkeypatch.setattr(cfg.settings, "compact_after_messages", 4)
    monkeypatch.setattr(cfg.settings, "compact_keep_recent", 2)
    db.upsert_product({"sku": "SP-02", "name": "Hộp Trà Quà Tặng", "retail_price": 280000})

    uid = "fb_compact_4b"
    client.post(
        "/api/chat",
        json={"user_id": uid, "message": "Ngân sách 300k mua SP-02 đi biếu sếp", "channel": "messenger"},
    )
    client.post("/api/chat", json={"user_id": uid, "message": "Hộp nhìn sang không shop?", "channel": "messenger"})
    client.post("/api/chat", json={"user_id": uid, "message": "Bảo quản sao ạ?", "channel": "messenger"})

    # Lượt 4: bật mock Model 4B nhắc lại ngân sách 300.000đ từ thẻ nén lượt 1
    captured: list[dict] = []
    _patch_mock_4b(
        monkeypatch,
        "Dạ với ngân sách 300.000đ anh/chị đã nêu, SP-02 giá 280.000đ rất hợp đi biếu ạ!",
        captured,
    )
    r4 = client.post(
        "/api/chat",
        json={"user_id": uid, "message": "Tư vấn lại giúp mình SP-02 nhé", "channel": "messenger"},
    ).json()

    assert r4["mode_used"] == "live_llm"
    assert "300.000đ" in r4["reply"]
    sys_prompt_sent = captured[0]["json"]["messages"][0]["content"]
    assert "[TÓM TẮT NGỮ CẢNH ĐÃ NÉN]" in sys_prompt_sent
    assert "300.000đ" in sys_prompt_sent


def test_14_disable_auto_compact_when_threshold_is_zero(isolated_env, monkeypatch):
    client, db, _ = isolated_env
    monkeypatch.setattr(cfg.settings, "compact_after_messages", 0)
    monkeypatch.setattr(cfg.settings, "compact_keep_recent", 2)

    uid = "fb_no_compact"
    for i in range(4):
        res = client.post(
            "/api/chat",
            json={"user_id": uid, "message": f"Câu hỏi số {i + 1}", "channel": "messenger"},
        ).json()
        assert res["compacted"] is False

    sess = db.get_session(uid)
    assert len(sess["history"]) == 8
    assert sess["compact_state"] == {}


def test_15_sqlite_legacy_sessions_auto_migration(tmp_path: Path):
    import sqlite3

    legacy_db = tmp_path / "legacy.db"
    with sqlite3.connect(str(legacy_db)) as conn:
        conn.execute(
            """
            CREATE TABLE sessions (
                user_id TEXT PRIMARY KEY,
                history_json TEXT DEFAULT '[]',
                order_state_json TEXT DEFAULT '{}',
                last_products_json TEXT DEFAULT '[]',
                updated_at TEXT
            )
            """
        )
        conn.execute(
            "INSERT INTO sessions (user_id, history_json) VALUES (?, ?)",
            ("old_user", '[{"role":"user","content":"hello"}]'),
        )

    db = Database(db_path=legacy_db)
    sess = db.get_session("old_user")
    assert len(sess["history"]) == 1
    assert sess["compact_state"] == {}
