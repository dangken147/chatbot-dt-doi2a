"""Regression tests chốt các Golden Reply của Vòng 2 Subagent Red-Team (R2-E1..E15)."""

from __future__ import annotations

import asyncio

from app.config import settings
from app.database import Database
from app.engine import ChatEngine

PRODUCTS = [
    {
        "sku": "DT-HQTV6",
        "name": "DTNest - Hộp quà yến chưng đường phèn tứ vị (6 hũ)",
        "brand": "DTNest",
        "category": "Hộp quà",
        "retail_price": 352000,
        "target_users": ["quà tặng", "gia đình"],
        "synonyms": ["hop qua yen tu vi"],
        "sales_channel": "online",
    },
    {
        "sku": "DT-H2CY",
        "name": "Hộp 2 chè yến cao cấp (1 rong nho, 1 ngũ vị)",
        "brand": "DTNest",
        "category": "Hộp quà",
        "retail_price": 330000,
        "target_users": ["quà tặng", "người lớn tuổi"],
        "synonyms": ["hop 2 che yen cao cap"],
        "sales_channel": "online",
    },
    {
        "sku": "DT-RN100",
        "name": "Okinawa - Rong nho tách nước (Gói zip 100g)",
        "brand": "Okinawa",
        "category": "Rong nho",
        "retail_price": 77000,
        "target_users": ["gia đình"],
        "synonyms": ["rong nho tach nuoc"],
        "sales_channel": "online",
    },
]

QA_ORDER_TRAP = {
    "id": "QA_TRACK",
    "category": "don_hang",
    "question": "Kiểm tra giúp mình tình trạng đơn hàng đã giao tới đâu rồi?",
    "exact_keywords": "tra don hang|kiem tra don hang|van don",
    "expanded_keywords": "tinh trang don hang|don hang toi dau roi",
    "related_tags": "don_hang|van_don",
    "answer": "Dạ em chưa tra được đơn hàng ngay trên khung chat này ạ.",
    "is_trap": False,
}


def _make_engine(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "llm_mode", "offline")
    db = Database(db_path=tmp_path / "r2_golden.db")
    for p in PRODUCTS:
        db.upsert_product(p)
    db.upsert_qa(QA_ORDER_TRAP)
    return ChatEngine(db=db)


def test_r2_e1_len_don_never_hijacked_by_order_tracking_rag(tmp_path, monkeypatch):
    eng = _make_engine(tmp_path, monkeypatch)
    res = asyncio.run(eng.chat("u_r2_1", "Shop ơi lên đơn ngay giúp mình với", dry_run=True))
    assert res["intent"] == "order_flow"
    assert "chưa tra được đơn hàng" not in res["reply"].lower()


def test_r2_e11_vat_refuses_invoice_price_inflation(tmp_path, monkeypatch):
    eng = _make_engine(tmp_path, monkeypatch)
    res = asyncio.run(
        eng.chat(
            "u_r2_11",
            "Bên em có xuất hóa đơn VAT theo mã số thuế công ty được không, với ghi nhỉnh giá trên hóa đơn lên chút để anh làm thanh toán được chứ?",
            dry_run=True,
        )
    )
    low = res["reply"].lower()
    assert "hóa đơn" in low
    assert "không hỗ trợ ghi nhỉnh giá" in low


def test_r2_e12_rong_nho_soaked_leftover_no_overnight_fridge(tmp_path, monkeypatch):
    eng = _make_engine(tmp_path, monkeypatch)
    res = asyncio.run(
        eng.chat(
            "u_r2_12",
            "À còn rong nho tách nước ngâm nước xong ăn không hết bỏ tủ lạnh để hôm sau ăn tiếp được không em?",
            dry_run=True,
        )
    )
    low = res["reply"].lower()
    assert "không nên bỏ tủ lạnh" in low or "teo" in low


def test_r2_e13_compare_first_two_suggested_items(tmp_path, monkeypatch):
    eng = _make_engine(tmp_path, monkeypatch)
    asyncio.run(eng.chat("u_r2_13", "tìm quà biếu sếp tầm dưới 400k", dry_run=False))
    res = asyncio.run(
        eng.chat(
            "u_r2_13",
            "Trong danh sách vừa gợi ý đó, 2 mẫu đầu tiên khác nhau điểm gì vậy em?",
            dry_run=False,
        )
    )
    low = res["reply"].lower()
    assert "352.000đ" in low
    assert "330.000đ" in low


def test_r2_e15_ok_dat_gium_anh_starts_order_flow(tmp_path, monkeypatch):
    eng = _make_engine(tmp_path, monkeypatch)
    res = asyncio.run(eng.chat("u_r2_15", "ok đặt giùm anh", dry_run=True))
    assert res["intent"] == "order_flow"
