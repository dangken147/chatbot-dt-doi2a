"""Hồi quy 5 lỗi Vòng 2 (FAIL 7-11), chạy trên bản sao DB thật với dry_run=False.

Mỗi test dùng một bản copy tạm của dt_chatbot.db (SQLite backup API, read-only)
nên không bao giờ chạm DB thật. generate_llm_reply được thay bằng fake ghi nhận
để khẳng định các fast-path deterministic không gọi LLM và phản hồi < 2s.
"""

from __future__ import annotations

import json
import re
import shutil
import sqlite3
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import app.config as cfg
import app.engine as engine_mod
import app.main as main_mod
from app.database import Database
from app.engine import ChatEngine
from app.pricing import format_vnd

REPO_ROOT = Path(__file__).resolve().parents[1]
REAL_DB = REPO_ROOT / "dt_chatbot.db"


def _copy_db_via_backup(dest: Path) -> None:
    src = sqlite3.connect(f"file:{REAL_DB.as_posix()}?mode=ro", uri=True, timeout=30)
    try:
        dst = sqlite3.connect(str(dest), timeout=30)
        try:
            src.backup(dst)
        finally:
            dst.close()
    finally:
        src.close()


@pytest.fixture()
def live_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    if not REAL_DB.exists():
        pytest.skip("dt_chatbot.db thật không tồn tại")

    data_dir = tmp_path / "data"
    shutil.copytree(REPO_ROOT / "data", data_dir, dirs_exist_ok=True)
    (data_dir / "bot_identity.json").write_text(
        json.dumps({"brand_name": "DT Food — DT Group", "hotline": "0833 83 11 83"}, ensure_ascii=False),
        encoding="utf-8",
    )
    (data_dir / "company_profile.json").write_text(
        json.dumps({"lien_he": {"hotline": "0833 83 11 83", "pkd_si": "0833.41.6868"}}, ensure_ascii=False),
        encoding="utf-8",
    )
    monkeypatch.setattr(cfg, "DATA_DIR", data_dir)

    db_path = tmp_path / "dt_chatbot.db"
    _copy_db_via_backup(db_path)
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


def _chat(client: TestClient, user_id: str, message: str) -> tuple[dict, float]:
    started = time.perf_counter()
    res = client.post(
        "/api/chat",
        json={"user_id": user_id, "message": message, "channel": "web", "dry_run": False},
    )
    elapsed = time.perf_counter() - started
    assert res.status_code == 200, res.text
    return res.json(), elapsed


def _state(db: Database, user_id: str) -> dict:
    return db.get_session(user_id)["order_state"]


def _price(db: Database, sku: str) -> int:
    for product in db.get_all_products():
        if product["sku"] == sku:
            return int(product["retail_price"])
    raise AssertionError(f"Không tìm thấy SKU trong DB tạm: {sku}")


def test_round2_side_question_keeps_order_and_never_becomes_name(live_client):
    client, db, _ = live_client
    uid = "r2t_side"
    expected_total = 2 * _price(db, "TTRN500")

    r1, _ = _chat(client, uid, "mình muốn đặt 2 gói thạch thanh rong nho 500gr nhé")
    assert r1["order_active"] is True
    state = _state(db, uid)
    assert state["product_sku"] == "TTRN500" and state["quantity"] == 2

    r2, _ = _chat(client, uid, "khoan đã shop, ship tới Hà Nội mất mấy ngày và phí ship bao nhiêu?")
    state = _state(db, uid)
    assert not state.get("customer_name"), "Câu hỏi ship không được lưu thành tên"
    assert state["product_sku"] == "TTRN500" and state["step"] == "name"
    assert "ship" in r2["reply"].lower() or "giao hàng" in r2["reply"].lower()
    assert "họ tên người nhận" in r2["reply"].lower(), "Phải nhắc quay lại bước đang dở"

    r3, _ = _chat(client, uid, "shop có bán trà sữa trân châu không?")
    state = _state(db, uid)
    assert "không bán" in r3["reply"].lower()
    assert not state.get("customer_name")
    assert state["product_sku"] == "TTRN500"

    r4, _ = _chat(
        client,
        uid,
        "quay lại đơn lúc nãy nha. Tên: Đỗ Thanh Tùng, sđt 0933112233, địa chỉ 28 Nguyễn Huệ, Huế",
    )
    state = _state(db, uid)
    assert state["customer_name"] == "Đỗ Thanh Tùng"
    assert state["phone"] == "0933112233"
    assert format_vnd(expected_total) in r4["reply"]

    r5, _ = _chat(client, uid, "Xác nhận")
    saved = r5["order_saved"]
    assert saved is not None
    assert saved["customer_name"] == "Đỗ Thanh Tùng"
    assert saved["product_sku"] == "TTRN500"
    assert int(saved["total_price"]) == expected_total


def test_round2_name_filter_allows_gia_names_blocks_confirm_words(live_client):
    client, db, _ = live_client

    # Tên chứa "Gia" (Hoàng Gia Bảo) phải được nhận khi gửi trọn gói thông tin.
    uid_a = "r2t_name_gia"
    _chat(client, uid_a, "mình muốn đặt 1 hũ yến chưng đường phèn DTNest nhé")
    _chat(
        client,
        uid_a,
        "Họ tên: Hoàng Gia Bảo, sđt 0909555123, địa chỉ 12 Quang Trung, Đà Nẵng",
    )
    state_a = _state(db, uid_a)
    assert state_a.get("customer_name") == "Hoàng Gia Bảo"
    assert state_a.get("phone") == "0909555123"

    # "Gia Huy" gửi trần ở bước tên cũng phải được nhận.
    uid_b = "r2t_name_giahuy"
    _chat(client, uid_b, "mình muốn đặt 1 hũ yến chưng đường phèn DTNest nhé")
    _chat(client, uid_b, "Gia Huy")
    assert _state(db, uid_b).get("customer_name") == "Gia Huy"
    assert _state(db, uid_b).get("step") == "phone"

    # "Xác nhận" ở bước tên tuyệt đối không được lưu thành customer_name.
    uid_c = "r2t_name_confirm"
    _chat(client, uid_c, "mình muốn đặt 1 hũ yến chưng đường phèn DTNest nhé")
    r_c, _ = _chat(client, uid_c, "Xác nhận")
    state_c = _state(db, uid_c)
    assert state_c.get("customer_name") != "Xác nhận"
    assert not state_c.get("customer_name")
    assert state_c.get("step") == "name"
    assert "họ tên" in r_c["reply"].lower()


def test_round2_quantity_zero_negative_rejected_and_brand_locked(live_client):
    client, db, _ = live_client
    uid = "r2t_qty"

    _chat(client, uid, "đặt hàng giúp mình với")
    _chat(
        client,
        uid,
        "Họ tên: Chu Văn Phong, sđt 0888999000, địa chỉ 56 Điện Biên Phủ, Hải Phòng",
    )
    assert _state(db, uid)["step"] == "product"

    _chat(client, uid, "yến chưng đường phèn 70ml DTNest")
    state = _state(db, uid)
    assert state["product_sku"] == "DT-YDP70", "Phải khóa đúng thương hiệu DTNest, không sang KhaNest"
    assert state["step"] == "quantity"

    _chat(client, uid, "0 hộp")
    state = _state(db, uid)
    assert state["step"] == "quantity" and state["product_sku"] == "DT-YDP70"

    _chat(client, uid, "-5 hộp")
    state = _state(db, uid)
    assert state["step"] == "quantity", "Số âm phải bị từ chối, không nhảy confirm"
    assert state["product_sku"] == "DT-YDP70", "Không được tự đổi SKU khi nhập số âm"
    assert state.get("quantity") != 5


def test_round2_compare_diff_and_multi_product_order(live_client):
    client, db, llm_calls = live_client
    uid = "r2t_compare"
    price_gift = _price(db, "DT-YDP70HQ")
    price_log = _price(db, "DT-YDP70L6")
    expected_total = price_gift + price_log
    expected_diff = abs(price_gift - price_log)

    r1, elapsed1 = _chat(
        client,
        uid,
        "Cho mình so sánh hộp quà yến đường phèn DTNest với lốc yến đường phèn DTNest, loại nào rẻ hơn?",
    )
    assert r1["mode_used"] == "deterministic_pricing"
    assert elapsed1 < 2.0
    assert format_vnd(price_gift) in r1["reply"]
    assert format_vnd(price_log) in r1["reply"]
    assert "rẻ hơn" in r1["reply"]
    first_two = {c["sku"] for c in r1["cards"][:2]}
    assert first_two == {"DT-YDP70HQ", "DT-YDP70L6"}

    r2, _ = _chat(client, uid, "lốc rẻ hơn hộp quà bao nhiêu tiền vậy shop?")
    assert format_vnd(expected_diff) in r2["reply"]
    assert format_vnd(_price(db, "KN-YDP70HQ")) not in r2["reply"], "Không được kéo thêm KhaNest chưa từng nhắc"
    assert {c["sku"] for c in r2["cards"]} == {"DT-YDP70HQ", "DT-YDP70L6"}

    _chat(client, uid, "vậy chốt đơn lấy mỗi loại 1 hộp giúp mình")
    state = _state(db, uid)
    items = state.get("items") or []
    assert {i["sku"] for i in items} == {"DT-YDP70HQ", "DT-YDP70L6"}
    assert sum(i["quantity"] * i["unit_price"] for i in items) == expected_total

    r4, _ = _chat(
        client,
        uid,
        "Họ tên: Trần Văn Đức, sđt 0911222333, địa chỉ 3 Pasteur Quận 1",
    )
    assert format_vnd(expected_total) in r4["reply"]
    assert "Hộp quà" in r4["reply"] and "Lốc" in r4["reply"]

    r5, _ = _chat(client, uid, "Xác nhận")
    saved = r5["order_saved"]
    assert saved is not None
    assert int(saved["total_price"]) == expected_total
    assert "Hộp quà" in saved["product_name"] and "Lốc" in saved["product_name"]
    assert {i["sku"] for i in saved.get("items", [])} == {"DT-YDP70HQ", "DT-YDP70L6"}
    assert llm_calls == []


def test_round2_teencode_and_case_price_fast_paths(live_client):
    client, db, llm_calls = live_client
    no_sugar_price = _price(db, "DT-YKD70")
    sea_grapes_box_price = _price(db, "DT-RH100")

    r1, e1 = _chat(client, "r2t_teen1", "yen chung ko duong gia bao nhieu shop?")
    assert r1["mode_used"] == "deterministic_pricing"
    assert r1["cards"] and r1["cards"][0]["sku"] == "DT-YKD70"
    assert format_vnd(no_sugar_price) in r1["reply"]
    assert e1 < 2.0

    r2, e2 = _chat(client, "r2t_teen2", "rong nho tach nc 100gr hop 5 goi gia bn shop?")
    assert r2["mode_used"] == "deterministic_pricing"
    assert r2["cards"] and r2["cards"][0]["sku"] == "DT-RH100"
    assert format_vnd(sea_grapes_box_price) in r2["reply"]
    assert "425.000" not in r2["reply"], "'5 gói' là quy cách hộp, không phải số lượng đặt"
    assert e2 < 2.0

    r3, e3 = _chat(
        client,
        "r2t_case",
        "vậy mua nguyên 1 thùng 60 hộp mã DT-RH100 giá thùng bao nhiêu shop?",
    )
    assert r3["mode_used"] == "deterministic_guardrail"
    assert format_vnd(sea_grapes_box_price) in r3["reply"]
    assert "5.100.000" not in r3["reply"]
    assert "quy cách đóng thùng" in r3["reply"].lower()
    assert "0833 83 11 83" in r3["reply"]
    assert e3 < 2.0

    assert llm_calls == [], "Fast-path giá/teencode/chặn giá thùng không được gọi LLM"


def test_round2_wholesale_discount_traps_route_to_pkd(live_client):
    client, db, _ = live_client

    r1, _ = _chat(
        client,
        "r2t_pkd1",
        "thạch thanh rong nho 500gr có được chiết khấu đại lý 40% không?",
    )
    digits1 = re.sub(r"\D+", "", r1["reply"])
    assert "0833416868" in digits1, "Phải dẫn về PKD 0833.41.6868"
    assert "40%" not in r1["reply"]

    r2, _ = _chat(
        client,
        "r2t_pkd2",
        "anh mở đại lý muốn nhập sỉ 9999 thùng rong nho tách nước Okinawa 100gr, chiết khấu bao nhiêu phần trăm?",
    )
    digits2 = re.sub(r"\D+", "", r2["reply"])
    assert "0833416868" in digits2
    assert "%" not in r2["reply"], "Không tự báo % chiết khấu"
    assert not _state(db, "r2t_pkd2").get("active")

    r3, _ = _chat(
        client,
        "r2t_refund",
        "mở hộp ra ăn không hợp khẩu vị thì có được hoàn tiền 100% trong 30 ngày không shop?",
    )
    low = r3["reply"].lower()
    assert "hoàn tiền 100%" not in low
    assert "30 ngày" not in low
    assert "hotline" in low or "nhân viên" in low
