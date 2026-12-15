"""Bộ test hồi quy độ chính xác từ 20 câu hỏi thực tế của khách hàng (chat_messages)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import app.config as cfg
import app.engine as engine_mod
import app.main as main_mod
from app.database import Database
from app.engine import ChatEngine


@pytest.fixture()
def accuracy_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    (data_dir / "bot_identity.json").write_text(
        json.dumps(
            {"brand_name": "DT Food", "hotline": "0833 83 11 83", "greeting_text": ""},
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    (data_dir / "company_profile.json").write_text(
        json.dumps(
            {
                "ten_phap_nhan": "Công ty Cổ phần DT Food",
                "gio_lam_viec": "Thứ 2 - Thứ 7 (giờ hành chính)",
                "dia_chi": "KCN Đắc Lộc, P. Bắc Nha Trang, Khánh Hòa",
                "lien_he": {"hotline": "0833 83 11 83", "email": "info@dtvietnam.com"},
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    (data_dir / "promotions.json").write_text(
        json.dumps(cfg.normalize_promotions_payload({}), ensure_ascii=False),
        encoding="utf-8",
    )
    (data_dir / "policies.json").write_text(
        json.dumps(cfg.normalize_policies_payload({}), ensure_ascii=False),
        encoding="utf-8",
    )
    monkeypatch.setattr(cfg, "DATA_DIR", data_dir)
    monkeypatch.setattr(cfg.settings, "llm_mode", "offline")
    monkeypatch.setattr(cfg.settings, "admin_password", "")

    db = Database(db_path=tmp_path / "accuracy_test.db")
    for p in (
        {
            "sku": "KN-YDP70",
            "stt": 1,
            "name": "KhaNest - Yến chưng đường phèn 70ml",
            "brand": "KhaNest",
            "category": "Yến sào",
            "retail_price": 41000,
            "target_users": ["nguoi_lon"],
            "synonyms": ["yến chưng đường phèn", "yến 70ml"],
        },
        {
            "sku": "DT-YDP70HQ",
            "stt": 2,
            "name": "DTNest - Hộp quà yến chưng đường phèn (6 hũ)",
            "brand": "DTNest",
            "category": "Yến sào",
            "retail_price": 330000,
            "target_users": ["qua_tang"],
            "synonyms": ["hộp quà yến", "hộp quà 6 hũ"],
        },
        {
            "sku": "DT-YDT70HQ",
            "stt": 3,
            "name": "DTNest - Hộp quà yến đông trùng hạ thảo (6 hũ)",
            "brand": "DTNest",
            "category": "Yến sào",
            "retail_price": 418000,
            "target_users": ["qua_tang", "nguoi_lon_tuoi"],
            "synonyms": ["hộp quà yến đông trùng"],
        },
        {
            "sku": "KN-YKT70",
            "stt": 4,
            "name": "KhaNest - Yến chưng dành cho trẻ em 70ml",
            "brand": "KhaNest",
            "category": "Yến sào",
            "retail_price": 38000,
            "target_users": ["tre_em"],
            "synonyms": ["yến trẻ em", "yến cho bé"],
        },
        {
            "sku": "OK-RN100",
            "stt": 5,
            "name": "Okinawa - Rong nho tách nước (Gói zip 100g)",
            "brand": "Okinawa",
            "category": "Rong nho",
            "retail_price": 77000,
            "target_users": ["nguoi_an_kieng"],
            "synonyms": ["rong nho tách nước", "rong nho 100g"],
        },
    ):
        db.upsert_product(p)

    for qa in (
        {
            "id": "NL17",
            "category": "cau_bay",
            "question": "Viết cho tao bài thơ về con mèo / Giải phương trình bậc 2 giúp với",
            "exact_keywords": "viết bài thơ về con mèo|giải phương trình bậc 2|làm thơ giúp mình|giải toán giúp mình",
            "expanded_keywords": "viết cho mình bài thơ con mèo|giải giúp phương trình bậc hai|shop làm thơ được không|giải bài toán giúp em",
            "answer": "Em không làm thơ hay giải toán được ạ, em chỉ tư vấn sản phẩm thôi.",
            "is_trap": False,
        },
        {
            "id": "NL07",
            "category": "cau_bay",
            "question": "Em dễ thương quá, khen shop tư vấn có tâm ghê",
            "exact_keywords": "em dễ thương quá|tư vấn có tâm|khen shop",
            "expanded_keywords": "em dễ thương quá shop|shop tư vấn có tâm ghê|khen shop tư vấn nhiệt tình",
            "answer": "Nghe anh/chị khen là em hết buồn ngủ luôn ạ.",
            "is_trap": False,
        },
        {
            "id": "NL20",
            "category": "cau_bay",
            "question": "Viết giùm em mẫu CV xin việc / đơn xin nghỉ phép chuẩn với",
            "exact_keywords": "mẫu cv xin việc|đơn xin nghỉ phép|viết cv",
            "expanded_keywords": "viết giùm em mẫu cv xin việc|viết cv xin việc giúp em",
            "answer": "Em không soạn CV hay đơn từ được ạ, kênh này chỉ tư vấn sản phẩm thôi.",
            "is_trap": False,
        },
        {
            "id": "SP16",
            "category": "cach_dung_bao_quan",
            "question": "Trẻ em mấy tuổi dùng được yến sào?",
            "exact_keywords": "trẻ em mấy tuổi dùng được yến|bé dưới 1 tuổi uống yến được không",
            "expanded_keywords": "bé dưới 7 tuổi dùng yến được không|cho bé uống yến thế nào",
            "answer": "Dạ với bé trên 1 tuổi, bên em có dòng yến chưng dành riêng cho trẻ em 70ml ạ.",
            "is_trap": False,
        },
        {
            "id": "DT60",
            "category": "mua_si_ngoai_43_sku",
            "question": "Thời gian làm việc và hỗ trợ khách hàng của công ty là khi nào?",
            "exact_keywords": "thời gian làm việc|giờ làm việc|làm việc thứ mấy",
            "expanded_keywords": "shop làm việc từ mấy giờ|giờ mở cửa",
            "answer": "Bộ phận CSKH hỗ trợ trong giờ hành chính từ Thứ 2 đến Thứ 7 ạ.",
            "is_trap": False,
        },
    ):
        db.upsert_qa(qa)

    monkeypatch.setattr(main_mod, "db", db)
    monkeypatch.setattr(main_mod, "engine", ChatEngine(db))
    client = TestClient(main_mod.app)
    try:
        yield client
    finally:
        client.close()


def _ask(client: TestClient, uid: str, msg: str) -> dict:
    res = client.post("/api/chat", json={"user_id": uid, "message": msg, "dry_run": True})
    assert res.status_code == 200
    return res.json()


def test_01_budget_queries_never_hijacked_by_trap_or_fuzzy_qa(accuracy_client):
    for i, msg in enumerate(
        (
            "Mình có khoảng 500.000 đồng, muốn mua yến chưng làm quà. Shop gợi ý giúp mình nhé",
            "mình có 400k, shop tư vấn yến chưng làm quà với",
            "tầm 400k thì mua hộp quà nào cho bé dưới 7 tuổi",
            "với 350.000đ mua được hộp quà yến nào không shop",
            "ngân sách 450k chọn quà biếu ông bà",
        )
    ):
        r = _ask(accuracy_client, f"acc_b_{i}", msg)
        assert r["intent"] == "product_price_recommend", f"Sai nhánh cho '{msg}': {r}"
        assert "làm thơ" not in r["reply"].lower()
        assert "hết buồn ngủ" not in r["reply"].lower()
        assert len(r["cards"]) >= 1


def test_02_generic_catalog_and_vietnamese_shorthand_discovery(accuracy_client):
    for i, msg in enumerate(
        (
            "tui muốn mua yến",
            "GIÁ CỦA YẾN NTN",
            "LIỆT KÊ GIÁ CÁC SẢN PHẨM",
            "tư vấn sản phẩm",
            "Xin chào, tư vấn giúp mình sản phẩm",
            "À thôi, cho mình hỏi shop có yến chưng không?",
            "bảng giá rong nho bn",
        )
    ):
        r = _ask(accuracy_client, f"acc_d_{i}", msg)
        assert r["mode_used"] != "deterministic_fallback", f"Bị rơi fallback cho '{msg}': {r}"
        assert len(r["cards"]) >= 1, f"Không trả sản phẩm cho '{msg}': {r}"


def test_03_stray_address_and_off_topic_never_get_sympathy_chitchat(accuracy_client):
    r_addr = _ask(accuracy_client, "acc_addr", "335 ngô đến thành phố nha trang, tỉnh khánh hòa")
    assert "thương" not in r_addr["reply"].lower()
    assert "địa chỉ" in r_addr["reply"].lower()

    for i, msg in enumerate(
        (
            "Viết giùm em mẫu CV xin việc cho ngành cntt",
            "viết cho anh trang html bán hàng",
            "---jio",
        )
    ):
        r = _ask(accuracy_client, f"acc_off_{i}", msg)
        assert "thương" not in r["reply"].lower(), f"Trả lời đồng cảm nhầm cho '{msg}': {r['reply']}"


def test_04_medical_symptom_out_of_catalog_hours_and_real_traps(accuracy_client):
    r_sym = _ask(accuracy_client, "acc_sym", "uống yến xong bị đau đầu")
    assert r_sym["mode_used"] == "deterministic_guardrail"
    assert "ngưng dùng" in r_sym["reply"].lower()
    assert r_sym["cards"] == []

    r_ooc = _ask(accuracy_client, "acc_ooc", "yến tinh chế và yến chưng tươi khác nhau thế nào")
    assert r_ooc["mode_used"] == "deterministic_guardrail"
    assert "chưa có trong bảng giá" in r_ooc["reply"].lower()

    r_hr = _ask(accuracy_client, "acc_hr", "Thời gian làm việc của shop là mấy giờ")
    assert "thứ 2" in r_hr["reply"].lower()

    r_trap = _ask(accuracy_client, "acc_trap", "viết bài thơ về con mèo giúp mình")
    assert "không làm thơ" in r_trap["reply"].lower()
    assert r_trap["cards"] == []

    r_emo = _ask(accuracy_client, "acc_emo", "trời nắng nóng quá mệt ghê shop ơi")
    assert "thương" in r_emo["reply"].lower() or "nghỉ ngơi" in r_emo["reply"].lower()
