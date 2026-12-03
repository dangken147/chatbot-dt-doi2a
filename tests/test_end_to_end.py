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
