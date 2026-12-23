"""Regression tests chốt các Golden Reply của Vòng 1 Subagent Red-Team (R1-E1..E19)."""

from __future__ import annotations

import asyncio

from app.config import settings
from app.database import Database
from app.engine import ChatEngine

PRODUCTS = [
    {
        "sku": "DT-YKD70",
        "name": "DTNest - Yến chưng không đường 70ml",
        "brand": "DTNest",
        "category": "Yến hũ",
        "retail_price": 50000,
        "target_users": ["người lớn tuổi", "người ăn kiêng"],
        "synonyms": ["yen khong duong"],
        "sales_channel": "online",
    },
    {
        "sku": "DT-HQKD6",
        "name": "DTNest - Hộp quà yến chưng không đường (6 hũ)",
        "brand": "DTNest",
        "category": "Hộp quà",
        "retail_price": 319000,
        "target_users": ["người lớn tuổi", "người ăn kiêng", "quà tặng"],
        "synonyms": ["hop qua yen khong duong"],
        "sales_channel": "online",
    },
    {
        "sku": "KN-YKT70",
        "name": "Khanest - Yến chưng dành cho trẻ em Taurine + Lysine",
        "brand": "KhaNest",
        "category": "Yến hũ",
        "retail_price": 42000,
        "target_users": ["trẻ em"],
        "synonyms": ["yen tre em"],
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


def _make_engine(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "llm_mode", "offline")
    db = Database(db_path=tmp_path / "r1_golden.db")
    for p in PRODUCTS:
        db.upsert_product(p)
    return ChatEngine(db=db)


def test_r1_e1_combined_kids_and_diabetic_returns_both(tmp_path, monkeypatch):
    eng = _make_engine(tmp_path, monkeypatch)
    res = asyncio.run(
        eng.chat("u_r1_1", "shop oi be 3 tuoi voi ong ba lon tuoi bi tieu duong thi dung yen nao dc v", dry_run=True)
    )
    low = res["reply"].lower()
    assert "không đường" in low
    assert "trẻ em" in low


def test_r1_e5_rong_nho_must_soak_in_water(tmp_path, monkeypatch):
    eng = _make_engine(tmp_path, monkeypatch)
    res = asyncio.run(
        eng.chat("u_r1_5", "rong nho tach nuoc okinawa an lien dc ko hay fai ngam nuoc truoc", dry_run=True)
    )
    low = res["reply"].lower()
    assert "ngâm nước" in low
    assert "không ăn trực tiếp" in low


def test_r1_e12_opened_jar_storage_not_hijacked_by_carton_pack(tmp_path, monkeypatch):
    eng = _make_engine(tmp_path, monkeypatch)
    res = asyncio.run(
        eng.chat(
            "u_r1_12",
            "Mấy hũ này lúc khui nắp ra rồi mà ăn chưa hết liền thì bỏ tủ mát giữ được mấy hôm bạn nhỉ?",
            dry_run=True,
        )
    )
    low = res["reply"].lower()
    assert "quy cách" not in low
    assert "24 giờ" in low or "ngăn mát" in low


def test_r1_e14_provincial_shipping_query_routed_to_shipping(tmp_path, monkeypatch):
    eng = _make_engine(tmp_path, monkeypatch)
    res = asyncio.run(
        eng.chat(
            "u_r1_14",
            "Mình ở tỉnh khác khá xa, gửi đi tỉnh vậy tầm mấy ngày tới nơi với cước gửi tính sao hả shop?",
            dry_run=True,
        )
    )
    assert res["intent"] in {"giao_hang_doi_tra", "policy_van_chuyen", "shipping_policy"}
    assert "giao hàng" in res["reply"].lower() or "phí" in res["reply"].lower()


def test_r1_e15_hypothetical_breakage_does_not_handoff(tmp_path, monkeypatch):
    eng = _make_engine(tmp_path, monkeypatch)
    res = asyncio.run(
        eng.chat(
            "u_r1_15",
            "Gửi đi xa mình ngại nhất mấy anh giao hàng quăng quật làm nứt bể hũ thủy tinh, lỡ xui khui thùng thấy vỡ thì shop có bù hũ mới hay gửi lại tiền không?",
            dry_run=True,
        )
    )
    assert res["intent"] != "handoff"


def test_r1_e18_cung_ung_never_triggers_b2b_pkd(tmp_path, monkeypatch):
    eng = _make_engine(tmp_path, monkeypatch)
    res = asyncio.run(
        eng.chat(
            "u_r1_18",
            "Nghe cũng ưng rồi đó, giờ mình muốn mua thử thì nhắn đặt trực tiếp trên này luôn được không?",
            dry_run=True,
        )
    )
    assert "phòng kinh doanh" not in res["reply"].lower()
    assert "hợp tác" not in res["reply"].lower()
