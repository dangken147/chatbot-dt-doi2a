"""Regression tests for catalog truth and safe order-state transitions."""

from __future__ import annotations

import shutil
import sqlite3
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import app.config as cfg
import app.engine as engine_mod
import app.main as main_mod
from app.database import Database
from app.engine import ChatEngine
from app.pricing import is_online_product, normalize_text

REPO_ROOT = Path(__file__).resolve().parents[1]
REAL_DB = REPO_ROOT / "dt_chatbot.db"


@pytest.fixture()
def catalog_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    if not REAL_DB.exists():
        pytest.skip("dt_chatbot.db thật không tồn tại")
    db_path = tmp_path / "catalog_copy.db"
    source = sqlite3.connect(f"file:{REAL_DB.as_posix()}?mode=ro", uri=True, timeout=30)
    try:
        target = sqlite3.connect(str(db_path), timeout=30)
        try:
            source.backup(target)
        finally:
            target.close()
    finally:
        source.close()

    db = Database(db_path=db_path)
    llm_calls: list[str] = []

    async def fake_llm(user_text: str, *args, **kwargs):
        llm_calls.append(user_text)
        return "[LLM_FALLBACK]", "live_llm_fallback"

    monkeypatch.setattr(main_mod, "db", db)
    monkeypatch.setattr(main_mod, "engine", ChatEngine(db))
    monkeypatch.setattr(cfg.settings, "admin_password", "")
    monkeypatch.setattr(engine_mod, "generate_llm_reply", fake_llm)

    client = TestClient(main_mod.app)
    try:
        yield client, db, llm_calls
    finally:
        client.close()


def _chat(client: TestClient, uid: str, message: str) -> dict:
    response = client.post(
        "/api/chat",
        json={"user_id": uid, "message": message, "channel": "web", "dry_run": False},
    )
    assert response.status_code == 200, response.text
    return response.json()


def test_catalog_overview_uses_db_not_generic_fallback_or_llm(catalog_client):
    client, db, llm_calls = catalog_client
    products = [p for p in db.get_all_products() if is_online_product(p)]
    categories: dict[str, int] = {}
    for product in products:
        category = product.get("category") or "Khác"
        categories[category] = categories.get(category, 0) + 1

    result = _chat(client, "r3_catalog_overview", "Bên em bán gì")
    assert result["intent"] == "product_catalog"
    assert result["mode_used"] == "deterministic_catalog"
    assert f"{len(categories)} nhóm sản phẩm" in result["reply"]
    assert f"{len(products)} SKU" in result["reply"]
    for category, count in categories.items():
        assert f"{category}: {count} SKU" in result["reply"]
    assert result["cards"] == []
    assert db.get_session("r3_catalog_overview")["last_products"] == []
    assert llm_calls == []


def test_yen_sao_count_is_exact_and_grouped_by_brand(catalog_client):
    client, db, llm_calls = catalog_client
    yen = [
        p for p in db.get_all_products()
        if is_online_product(p) and normalize_text(p.get("category") or "") == "yen sao"
    ]
    by_brand: dict[str, int] = {}
    for product in yen:
        brand = product.get("brand") or "Khác"
        by_brand[brand] = by_brand.get(brand, 0) + 1

    result = _chat(client, "r3_yen_count", "bên em bán bao nhiêu loại yến sào")
    assert result["intent"] == "product_catalog"
    assert result["mode_used"] == "deterministic_catalog"
    assert f"{len(yen)} SKU" in result["reply"]
    for brand, count in by_brand.items():
        assert f"{brand}: {count}" in result["reply"]
    assert "không nhất thiết là số công thức riêng" in result["reply"]
    state = db.get_session("r3_yen_count")
    assert [card["sku"] for card in result["cards"]] == state["last_products"]
    assert llm_calls == []


def test_generic_close_after_multiple_candidates_asks_customer_to_choose(catalog_client):
    client, db, _ = catalog_client
    uid = "r3_ambiguous_order"

    listing = _chat(client, uid, "cho mình 3 sản phẩm tốt cho bé")
    candidates = db.get_session(uid)["last_products"]
    assert len(candidates) > 1, f"Cần tạo ngữ cảnh nhiều mẫu; cards={listing.get('cards')}"

    result = _chat(client, uid, "anh muốn chốt đơn")
    state = db.get_session(uid)["order_state"]
    assert result["intent"] == "order_flow"
    assert state["active"] is True
    assert state["step"] == "choose_product"
    assert state["candidate_skus"] == candidates
    assert not state.get("product_sku"), "Không tự chọn sản phẩm đầu tiên"
    assert not state.get("customer_name")
    assert "chưa tự chọn thay" in result["reply"]

    selected_sku = candidates[-1]
    selected = _chat(client, uid, f"Mình chọn SKU {selected_sku}")
    selected_state = db.get_session(uid)["order_state"]
    assert selected_state["step"] == "name"
    assert selected_state["product_sku"] == selected_sku
    assert selected_state.get("candidate_skus") is None
    assert "họ tên" in selected["reply"].lower()


TINY_PNG_DATA_URL = (
    "data:image/png;base64,"
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="
)


def _fake_vision(result: dict):
    async def fake(image_source: str, user_caption: str = ""):
        assert image_source.startswith("data:image/png;base64,")
        return result

    return fake


def test_image_ocr_matches_structured_fields_not_footer_noise(
    catalog_client, monkeypatch: pytest.MonkeyPatch
):
    client, db, _ = catalog_client
    products = db.get_all_products()
    base = next(
        (
            p
            for p in products
            if normalize_text(p.get("brand") or "") == "khanest"
            and "duong phen" in normalize_text(p.get("name") or "")
            and "loc" not in normalize_text(p.get("name") or "")
            and "hop qua" not in normalize_text(p.get("name") or "")
        ),
        None,
    )
    if base is None:
        pytest.skip("Không có SKU KhaNest yến chưng đường phèn hũ lẻ trong DB")

    monkeypatch.setattr(
        engine_mod,
        "extract_product_from_image",
        _fake_vision(
            {
                "ok": True,
                "is_product_photo": True,
                "ocr_text": (
                    "KHANEST\nKết tinh thần, năng để khỏe\nTỔ YẾN CHƯNG\nĐƯỜNG PHEN\n"
                    "Sản xuất tại: Công ty CP...\nĐịa chỉ: Tam Sơn, tỉnh Khánh Hòa\n"
                    "Điện Thoại: (0258)...\nEmail: info@khanest.com\nWebsite: www.khanest.com"
                ),
                "brand": "KHANEST",
                "product_name": "TỔ YẾN CHƯNG ĐƯỜNG PHEN",
                "volume": "",
                "barcode": "",
                "confidence": "high",
            }
        ),
    )

    response = client.post(
        "/api/chat",
        json={
            "user_id": "r3_image_khanest",
            "message": "em không thấy à",
            "image_url": TINY_PNG_DATA_URL,
            "dry_run": False,
        },
    )
    assert response.status_code == 200, response.text
    result = response.json()
    assert result["mode_used"] == "vision_sku_match", result["reply"]
    assert result["intent"] == "product_price_recommend"
    assert base["sku"] in result["reply"]
    assert "ảnh mờ" not in result["reply"]
    assert result["cards"][0]["sku"] == base["sku"]
    assert db.get_session("r3_image_khanest")["last_products"][0] == base["sku"]


def test_image_ocr_prefers_packaging_variant_visible_in_photo(
    catalog_client, monkeypatch: pytest.MonkeyPatch
):
    client, db, _ = catalog_client
    loc = next(
        (
            p
            for p in db.get_all_products()
            if normalize_text(p.get("brand") or "") == "khanest"
            and "loc" in normalize_text(p.get("name") or "")
            and "duong phen" in normalize_text(p.get("name") or "")
        ),
        None,
    )
    if loc is None:
        pytest.skip("Không có SKU lốc KhaNest yến chưng đường phèn trong DB")

    monkeypatch.setattr(
        engine_mod,
        "extract_product_from_image",
        _fake_vision(
            {
                "ok": True,
                "is_product_photo": True,
                "ocr_text": "KHANEST LỐC 6 HŨ TỔ YẾN CHƯNG ĐƯỜNG PHÈN",
                "brand": "KHANEST",
                "product_name": "Lốc yến chưng đường phèn 6 hũ",
                "volume": "",
                "barcode": "",
                "confidence": "high",
            }
        ),
    )

    response = client.post(
        "/api/chat",
        json={
            "user_id": "r3_image_khanest_loc",
            "message": "",
            "image_url": TINY_PNG_DATA_URL,
            "dry_run": False,
        },
    )
    assert response.status_code == 200, response.text
    result = response.json()
    assert result["mode_used"] == "vision_sku_match", result["reply"]
    assert loc["sku"] in result["reply"]


def test_wait_phrase_keeps_name_step_and_does_not_fill_customer_name(catalog_client):
    client, db, _ = catalog_client
    uid = "r3_wait_name"

    first = _chat(client, uid, "mình muốn đặt 1 hộp rong nho tách nước 100gr")
    before = db.get_session(uid)["order_state"]
    assert first["order_active"] is True
    assert before["step"] == "name"
    assert not before.get("customer_name")

    paused = _chat(client, uid, "đợi anh tí")
    after_pause = db.get_session(uid)["order_state"]
    assert after_pause["step"] == "name"
    assert not after_pause.get("customer_name")
    assert after_pause["product_sku"] == before["product_sku"]
    assert paused["mode_used"] == "deterministic_guardrail"
    assert "thong tha" in normalize_text(paused["reply"])
    assert "họ tên người nhận" in paused["reply"].lower()

    _chat(client, uid, "Nguyễn Văn A")
    after_name = db.get_session(uid)["order_state"]
    assert after_name["customer_name"] == "Nguyễn Văn A"
    assert after_name["step"] == "phone"
