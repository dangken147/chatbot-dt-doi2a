"""Bộ kiểm thử tự động cho hệ thống Chatbot Fanpage vỏ rỗng + Quản trị 5 phân hệ."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.config import (
    DATA_DIR,
    PROMPTS_DIR,
    STATIC_DIR,
    load_bot_identity,
    load_company_profile,
    load_promotions,
    save_bot_identity,
    save_promotions,
    settings,
)
from app.database import Database
from app.engine import ChatEngine
from app.main import app, db as main_db
from app.pricing import calculate_promo_trap


@pytest.fixture()
def isolated_engine(tmp_path: Path):
    """Tạo DB SQLite rỗng độc lập cho mỗi test case."""
    temp_db = Database(db_path=tmp_path / "test_empty.db")
    return ChatEngine(temp_db), temp_db


def run_async(coro):
    return asyncio.run(coro)


def test_01_empty_shell_clean_state():
    """Xác nhận hệ thống khởi tạo hoàn toàn rỗng: 0 SKU, 0 Q&A, 0 hội thoại, không còn file mẫu hay web giả."""
    assert not (STATIC_DIR / "shop_nhom1_demo.html").exists()
    assert not (STATIC_DIR / "widget.js").exists()
    assert not (DATA_DIR / "products_43sku.json").exists()
    assert not (DATA_DIR / "qa_knowledge.csv").exists()
    assert list(PROMPTS_DIR.glob("*.txt")) == []

    ident = load_bot_identity()
    assert ident["brand_name"] == ""
    assert load_company_profile() == {}

    client = TestClient(app)
    assert client.get("/").status_code == 200
    assert client.get("/shop-demo").status_code == 404

    health = client.get("/api/health").json()
    assert health["status"] == "ok"
    assert health["products_count"] == 0
    assert health["qa_count"] == 0
    assert health["conversations_count"] == 0
    assert health["orders_count"] == 0
    assert health["support_count"] == 0


def test_02_crud_5_modules_and_cleanup():
    """Kiểm chứng CRUD đầy đủ trên cả 5 phân hệ rồi dọn sạch trả về trạng thái rỗng."""
    client = TestClient(app)
    orig_ident = load_bot_identity()
    orig_promo = load_promotions()

    try:
        # 1. Context tài liệu: đổi thương hiệu + CRUD Q&A
        assert client.put("/api/context/identity", json={"brand_name": "Demo Brand"}).status_code == 200
        assert client.post(
            "/api/qa",
            json={
                "id": "Q01",
                "category": "gia",
                "question": "Sản phẩm A giá bao nhiêu?",
                "exact_keywords": "san pham a",
                "answer": "Dạ sản phẩm A có giá 100.000đ ạ.",
            },
        ).status_code == 200
        assert client.get("/api/qa").json()["total"] == 1

        # 2. SKU CRUD
        assert client.post(
            "/api/products",
            json={"sku": "SP-001", "name": "Sản phẩm mẫu A", "retail_price": 100000},
        ).status_code == 200
        assert client.put(
            "/api/products/SP-001",
            json={"sku": "SP-001", "name": "Sản phẩm mẫu A", "retail_price": 120000},
        ).json()["item"]["retail_price"] == 120000

        # 3. Khuyến mãi hot-update
        mod_promo = {**orig_promo, "allow_stacking": True}
        assert client.put("/api/promotions", json=mod_promo).status_code == 200
        assert client.get("/api/promotions").json()["allow_stacking"] is True

        # 4. API & Webhook Simulator (lọc is_echo=true & xử lý tin khách thật)
        sim_echo = client.post(
            "/api/webhook/simulate",
            json={"sender_id": "PAGE_1", "text": "echo", "is_echo": True},
        ).json()
        assert sim_echo["skipped_echo"] == 1
        assert sim_echo["processed_count"] == 0

        sim_ok = client.post(
            "/api/webhook/simulate",
            json={"sender_id": "USER_1", "text": "Sản phẩm A giá bao nhiêu?", "is_echo": False},
        ).json()
        assert sim_ok["processed_count"] == 1
        assert "100.000đ" in sim_ok["processed"][0]["reply"]

        # 5. Lịch sử chat lưu đúng kênh messenger
        convs = client.get("/api/conversations?channel=messenger").json()["items"]
        assert any(c["user_id"] == "fb_USER_1" for c in convs)
        assert client.get("/api/conversations/fb_USER_1").json()["total"] == 2
    finally:
        # Khôi phục trạng thái rỗng tuyệt đối
        save_bot_identity(orig_ident)
        save_promotions(orig_promo)
        client.delete("/api/qa/Q01")
        client.delete("/api/products/SP-001")
        client.delete("/api/conversations/fb_USER_1")

    h_after = client.get("/api/health").json()
    assert h_after["products_count"] == 0
    assert h_after["qa_count"] == 0
    assert h_after["conversations_count"] == 0


def test_03_order_flow_and_promo_math_on_isolated_db(isolated_engine):
    """Kiểm chứng máy trạng thái đặt đơn 6 bước + kiểm tra SĐT 10 số + toán khuyến mãi trên DB tạm."""
    eng, db = isolated_engine
    db.upsert_product({"sku": "TEST-01", "name": "Hộp quà mẫu", "retail_price": 250000})

    # Kiểm chứng hàm tính khuyến mãi
    assert calculate_promo_trap([(22000, 2), (42000, 1)], allow_stacking=False)["payable"] == 86000
    assert calculate_promo_trap([(22000, 2), (42000, 1)], allow_stacking=True)["payable"] == 76000

    uid = "u_order"
    r1 = run_async(eng.chat(uid, "Đặt cho mình 2 hộp TEST-01"))
    assert "Bước 1/6" in r1["reply"]
    run_async(eng.chat(uid, "Nguyễn Văn A"))
    r_bad = run_async(eng.chat(uid, "0912345"))
    assert "chưa hợp lệ" in r_bad["reply"]
    run_async(eng.chat(uid, "0912345678"))
    r_conf = run_async(eng.chat(uid, "15 Trần Phú, Nha Trang"))
    assert "500.000đ" in r_conf["reply"]
    r_done = run_async(eng.chat(uid, "Xác nhận"))
    assert r_done["order_saved"] is not None
    assert db.list_orders()[0]["total_price"] == 500000
