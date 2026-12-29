"""Layer-1 contract tests for product image store, cards_json persistence, AgentCore image tool, and webhooks."""

from __future__ import annotations

import base64
import json
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

import app.config as cfg
import app.main as main_mod
from app.database import Database
from app.engine import ChatEngine

# Minimal valid 1x1 JPEG and 1x1 PNG payloads
MINI_JPEG = bytes.fromhex(
    "ffd8ffe000104a46494600010101004800480000ffdb0043000302020302020303030304030304050805050404050a070706080c0a0c0c0b0a0b0b0d0e12100d0e110e0b0b1016101113141515150c0f171816141812141514ffc0000b080001000101011100ffc40014000100000000000000000000000000000009ffc40014100100000000000000000000000000000000ffda0008010100003f0037ff00d9"
)
MINI_PNG = (
    b"\x89PNG\r\n\x1a\n"
    b"\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01\x08\x02\x00\x00\x00\x90wS\xde"
    b"\x00\x00\x00\x0cIDATx\x9cc\xf8\x0f\x00\x00\x01\x01\x00\x05\x18\xd8N"
    b"\x00\x00\x00\x00IEND\xaeB`\x82"
)


def _basic_auth_header(password: str, username: str = "admin") -> dict[str, str]:
    token = base64.b64encode(f"{username}:{password}".encode("utf-8")).decode("ascii")
    return {"Authorization": f"Basic {token}"}


@pytest.fixture()
def image_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Isolated DB, config, and product_images directory inside tmp_path."""
    import app.product_images as img_mod

    img_dir = tmp_path / "product_images"
    custom_dir = img_dir / "custom"
    img_dir.mkdir(parents=True)
    # Seed a few bundled images matching _SKU_IMAGE_FILES
    (img_dir / "product_18.jpg").write_bytes(MINI_JPEG)  # KN-YDP70
    (img_dir / "product_32.jpg").write_bytes(MINI_JPEG)  # KN-YKT70
    (img_dir / "product_22.jpg").write_bytes(MINI_JPEG)  # TTRN, TTRN500, TTRN1000
    (img_dir / "product_05.jpg").write_bytes(MINI_JPEG)  # DT-YKD70

    monkeypatch.setattr(img_mod, "PRODUCT_IMAGES_DIR", img_dir)
    monkeypatch.setattr(img_mod, "CUSTOM_PRODUCT_IMAGES_DIR", custom_dir)

    data_dir = tmp_path / "data"
    prompts_dir = data_dir / "prompts"
    prompts_dir.mkdir(parents=True)
    (data_dir / "bot_identity.json").write_text(
        json.dumps({"brand_name": "DT Food — DT Group", "hotline": "0833 83 11 83"}, ensure_ascii=False),
        encoding="utf-8",
    )
    (data_dir / "company_profile.json").write_text("{}", encoding="utf-8")
    (data_dir / "promotions.json").write_text(
        json.dumps(
            {
                "currency": "VNĐ",
                "allow_stacking": False,
                "shipping_policy": {"status": "active", "note": "Giao hàng 3-5 ngày."},
                "sku_promos": [],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    env_file = tmp_path / ".env"
    env_file.write_text("LLM_MODE=offline\nADMIN_PASSWORD=\n", encoding="utf-8")

    monkeypatch.delenv("ADMIN_PASSWORD", raising=False)
    monkeypatch.setattr(cfg, "DATA_DIR", data_dir)
    monkeypatch.setattr(cfg, "PROMPTS_DIR", prompts_dir)
    monkeypatch.setattr(cfg, "ENV_PATH", env_file)
    monkeypatch.setattr(cfg.settings, "llm_mode", "offline")
    monkeypatch.setattr(cfg.settings, "admin_password", "")
    monkeypatch.setattr(cfg.settings, "chat_api_key", "")
    monkeypatch.setattr(cfg.settings, "meta_page_access_token", "")
    monkeypatch.setattr(cfg.settings, "meta_app_secret", "")
    monkeypatch.setattr(cfg.settings, "zalo_bot_token", "")
    monkeypatch.setattr(cfg.settings, "zalo_bot_webhook_secret", "")
    monkeypatch.setattr(cfg.settings, "webhook_debounce_sec", 0.0)

    temp_db = Database(db_path=tmp_path / "isolated_images.db")
    temp_db.upsert_products(
        [
            {
                "sku": "KN-YDP70",
                "stt": 1,
                "name": "Yến chưng đường phèn 18% KHANEST - (Hũ lẻ)",
                "brand": "KhaNest",
                "category": "Yến sào",
                "retail_price": 41000,
                "target_users": ["gia đình"],
                "synonyms": ["Yến chưng đường phèn 70ml"],
                "notes": "Thành phần: Nước, Đường phèn 5,4g, Sợi yến tươi 3,6g, Rong nho 250mg.",
                "sales_channel": "online",
            },
            {
                "sku": "KN-YKT70",
                "stt": 4,
                "name": "Khanest - Yến chưng dành cho trẻ em Taurine + Lysine",
                "brand": "KhaNest",
                "category": "Yến sào",
                "retail_price": 42000,
                "target_users": ["trẻ em", "gia đình"],
                "synonyms": ["yến trẻ em"],
                "notes": "Thành phần: Sợi yến tươi 3,6g, Taurine 50mg, Lysine 40mg.",
                "sales_channel": "online",
            },
            {
                "sku": "DT-YKD70",
                "stt": 16,
                "name": "DTNest - Yến chưng không đường 70ml",
                "brand": "DTNest",
                "category": "Yến sào",
                "retail_price": 50000,
                "target_users": ["người ăn kiêng", "người lớn tuổi"],
                "synonyms": ["yến không đường"],
                "notes": "Thành phần: Sợi yến tươi 6g, Isomalt 0,6g, Bột sữa 7%.",
                "sales_channel": "online",
            },
            {
                "sku": "TTRN",
                "stt": 30,
                "name": "Thạch thanh rong nho 3 vị (15 cây/Hộp)",
                "brand": "Okinawa",
                "category": "Thạch rong nho",
                "retail_price": 77000,
                "target_users": ["gia đình", "trẻ em"],
                "synonyms": ["thạch thanh"],
                "notes": "Thành phần: Rong nho 90%, nước muối bão hòa 10%.",
                "sales_channel": "online",
            },
            {
                "sku": "TTRN500",
                "stt": 31,
                "name": "Thạch thanh rong nho 500gr",
                "brand": "Okinawa",
                "category": "Thạch rong nho",
                "retail_price": 66000,
                "target_users": ["gia đình"],
                "synonyms": ["thạch 500g"],
                "notes": "Có 3 vị: dâu, táo xanh, xoài.",
                "sales_channel": "online",
            },
            {
                "sku": "BJVD",
                "stt": 39,
                "name": "Baby Joy - Nước trái cây yến sào rong nho (vị dâu)",
                "brand": "Baby Joy",
                "category": "Nước Baby Joy",
                "retail_price": 330000,
                "target_users": ["trẻ em"],
                "synonyms": ["baby joy dâu"],
                "notes": "Thành phần: Tổ yến tươi 3,5g, chiết xuất dâu 2,5g.",
                "sales_channel": "online",
            },
        ]
    )
    temp_engine = ChatEngine(temp_db)
    monkeypatch.setattr(main_mod, "db", temp_db)
    monkeypatch.setattr(main_mod, "engine", temp_engine)
    main_mod._auth_fail_limiter._hits.clear()
    main_mod._chat_rate_limiter._hits.clear()
    main_mod._webhook_deduper._seen.clear()

    return TestClient(main_mod.app), temp_db, temp_engine, img_dir, custom_dir


def test_product_image_path_resolves_bundled_custom_and_blocks_traversal(image_env):
    import app.product_images as img_mod

    _, _, _, img_dir, custom_dir = image_env

    # Bundled SKU resolves
    assert img_mod.product_image_path("kn-ydp70") == (img_dir / "product_18.jpg").resolve()
    assert img_mod.product_image_url("KN-YDP70").startswith("/product-images/KN-YDP70?v=")
    assert not img_mod.has_custom_product_image("KN-YDP70")

    # Missing-image SKU returns None / ""
    assert img_mod.product_image_path("BJVD") is None
    assert img_mod.product_image_url("BJVD") == ""

    # Path traversal & invalid SKU names are rejected
    for bad in ("../.env", "..\\app\\main.py", "KN/YDP70", "", "  ", ".hidden"):
        assert img_mod.product_image_path(bad) is None
        assert img_mod.product_image_url(bad) == ""

    # Custom upload for shared-image SKU TTRN500 overrides ONLY TTRN500, leaving TTRN on bundled product_22.jpg
    saved = img_mod.save_custom_product_image("TTRN500", MINI_PNG, "image/png")
    assert saved.parent == custom_dir.resolve()
    assert img_mod.product_image_path("TTRN500") == saved
    assert img_mod.has_custom_product_image("TTRN500")
    assert img_mod.product_image_path("TTRN") == (img_dir / "product_22.jpg").resolve()
    assert not img_mod.has_custom_product_image("TTRN")

    # Replacing PNG with JPEG cleans up old PNG
    saved_jpg = img_mod.save_custom_product_image("TTRN500", MINI_JPEG, "image/jpeg")
    assert saved_jpg.suffix == ".jpg"
    assert not saved.exists()

    # Deleting custom image restores bundled image
    assert img_mod.delete_custom_product_image("TTRN500") is True
    assert not img_mod.has_custom_product_image("TTRN500")
    assert img_mod.product_image_path("TTRN500") == (img_dir / "product_22.jpg").resolve()


def test_public_product_image_endpoint_bypasses_auth_and_handles_missing(image_env, monkeypatch):
    client, _, _, _, _ = image_env
    monkeypatch.setattr(cfg.settings, "admin_password", "secret123")

    # Public endpoint serves bundled image without Basic Auth
    r_ok = client.get("/product-images/KN-YDP70")
    assert r_ok.status_code == 200
    assert r_ok.content == MINI_JPEG
    assert "max-age=" in r_ok.headers.get("cache-control", "")

    # Missing image SKU returns 404 (not 401)
    r_miss = client.get("/product-images/BJVD")
    assert r_miss.status_code == 404

    # Path traversal attempt returns 404
    r_trav = client.get("/product-images/..%2F..%2F.env")
    assert r_trav.status_code == 404


def test_admin_product_image_upload_validation_and_delete(image_env, monkeypatch):
    client, _, _, _, _ = image_env
    monkeypatch.setattr(cfg.settings, "admin_password", "secret123")
    headers = _basic_auth_header("secret123")

    # Protected behind admin auth
    r_unauth = client.post(
        "/api/products/BJVD/image",
        files={"image": ("bjvd.png", MINI_PNG, "image/png")},
    )
    assert r_unauth.status_code == 401

    # Unknown SKU -> 404
    r_unknown = client.post(
        "/api/products/NO-SUCH-SKU/image",
        headers=headers,
        files={"image": ("x.png", MINI_PNG, "image/png")},
    )
    assert r_unknown.status_code == 404

    # Spoofed MIME (text pretending to be JPEG) -> 415
    r_bad_mime = client.post(
        "/api/products/BJVD/image",
        headers=headers,
        files={"image": ("fake.jpg", b"not a real jpeg", "image/jpeg")},
    )
    assert r_bad_mime.status_code == 415

    # Valid upload for BJVD (missing-image SKU) -> 200 and visible in GET /api/products & public endpoint
    r_up = client.post(
        "/api/products/BJVD/image",
        headers=headers,
        files={"image": ("bjvd.png", MINI_PNG, "image/png")},
    )
    assert r_up.status_code == 200, r_up.text
    body = r_up.json()
    assert body["has_image"] is True
    assert body["has_custom_image"] is True
    assert body["image_url"].startswith("/product-images/BJVD?v=")

    r_list = client.get("/api/products", headers=headers)
    assert r_list.status_code == 200
    by_sku = {item["sku"]: item for item in r_list.json()["items"]}
    assert by_sku["BJVD"]["has_image"] is True
    assert by_sku["BJVD"]["has_custom_image"] is True
    assert by_sku["KN-YDP70"]["has_image"] is True
    assert by_sku["KN-YDP70"]["has_custom_image"] is False

    r_pub = client.get("/product-images/BJVD")
    assert r_pub.status_code == 200
    assert r_pub.content == MINI_PNG

    # Delete custom upload on BJVD -> back to has_image=False
    r_del = client.delete("/api/products/BJVD/image", headers=headers)
    assert r_del.status_code == 200
    assert r_del.json()["has_image"] is False
    assert r_del.json()["has_custom_image"] is False
    assert client.get("/product-images/BJVD").status_code == 404


def test_chat_messages_cards_json_migration_persistence_and_malformed_safety(image_env, tmp_path):
    import sqlite3

    client, temp_db, temp_engine, _, _ = image_env

    # 1. Legacy DB without cards_json column migrates cleanly
    legacy_path = tmp_path / "legacy_no_cards.db"
    with sqlite3.connect(str(legacy_path)) as conn:
        conn.execute(
            """
            CREATE TABLE chat_messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                user_id TEXT NOT NULL,
                channel TEXT NOT NULL DEFAULT 'messenger',
                role TEXT NOT NULL,
                message TEXT NOT NULL,
                intent TEXT DEFAULT '',
                matched_level TEXT DEFAULT '',
                mode_used TEXT DEFAULT '',
                latency_ms INTEGER DEFAULT 0
            )
            """
        )
        conn.execute(
            "INSERT INTO chat_messages (created_at, user_id, channel, role, message) VALUES ('2026-12-26 10:00:00', 'u_old', 'web', 'assistant', 'hello')"
        )
    migrated_db = Database(db_path=legacy_path)
    old_msgs = migrated_db.get_conversation_messages("u_old")
    assert len(old_msgs) == 1
    assert old_msgs[0]["cards"] == []

    # 2. append_chat_message stores at most 3 cards with non-empty image_url
    cards_in = [
        {"sku": "KN-YDP70", "name": "SP 1", "price_display": "41.000đ", "image_url": "/product-images/KN-YDP70?v=1"},
        {"sku": "BJVD", "name": "SP No Img", "price_display": "330.000đ", "image_url": ""},
        {"sku": "KN-YKT70", "name": "SP 2", "price_formatted": "42.000đ", "image_url": "/product-images/KN-YKT70?v=1"},
        {"sku": "DT-YKD70", "name": "SP 3", "price_formatted": "50.000đ", "image_url": "/product-images/DT-YKD70?v=1"},
        {"sku": "TTRN", "name": "SP 4", "price_formatted": "77.000đ", "image_url": "/product-images/TTRN?v=1"},
    ]
    mid1 = temp_db.append_chat_message("u_cards", "web", "user", "xem ảnh")
    mid2 = temp_db.append_chat_message("u_cards", "web", "assistant", "Dạ em gửi ảnh ạ", cards=cards_in)

    detail = client.get("/api/conversations/u_cards").json()
    msgs_by_id = {m["id"]: m for m in detail["messages"]}
    assert msgs_by_id[mid1]["cards"] == []
    assert [c["sku"] for c in msgs_by_id[mid2]["cards"]] == ["KN-YDP70", "KN-YKT70", "DT-YKD70"]
    assert msgs_by_id[mid2]["cards"][0]["price_formatted"] == "41.000đ"

    updates = client.get(f"/api/conversations/u_cards/updates?after_id={mid1}").json()
    assert len(updates["messages"]) == 1
    assert [c["sku"] for c in updates["messages"][0]["cards"]] == ["KN-YDP70", "KN-YKT70", "DT-YKD70"]

    # 3. Malformed cards_json row degrades safely to []
    with sqlite3.connect(str(temp_db.db_path)) as conn:
        conn.execute("UPDATE chat_messages SET cards_json = '{bad json' WHERE id = ?", (mid2,))
    safe_msgs = temp_db.get_conversation_messages("u_cards")
    assert {m["id"]: m for m in safe_msgs}[mid2]["cards"] == []

    # 4. ChatEngine._build_product_cards includes image_url, price_formatted, price_display
    prod = temp_db.get_product_by_sku("KN-YDP70")
    built = temp_engine._build_product_cards([prod])
    assert len(built) == 1
    assert built[0]["image_url"].startswith("/product-images/KN-YDP70?v=")
    assert built[0]["price_formatted"] == "41.000đ"
    assert built[0]["price_display"] == "41.000đ"


def test_search_products_image_policy_and_notes_verifier_facts(image_env):
    from app.agent_tools import AGENT_TOOL_SCHEMAS, AgentToolExecutor
    from app.llm_client import verify_agent_reply

    _, temp_db, _, _, _ = image_env
    products = temp_db.get_all_products()

    assert any(s["function"]["name"] == "get_product_images" for s in AGENT_TOOL_SCHEMAS)

    # 1a. Broad multi-SKU browsing (>=4 hits): NO auto image_url on cards & compact notes
    session_broad: dict[str, Any] = {"history": [], "order_state": {}, "last_products": [], "compact_state": {}}
    ex_broad = AgentToolExecutor(
        db=temp_db,
        user_id="u_t3_broad",
        channel="web",
        session=session_broad,
        turn_id=1,
        identity={"brand_name": "DT Food", "hotline": "0833 83 11 83"},
        company_profile={},
        promotions={"sku_promos": []},
        policies_cfg={},
        products=products,
        qa_list=[],
        raw_user_message="cho anh xem vài sản phẩm nổi bật",
    )
    res_broad = ex_broad.execute("search_products", {"query": "", "limit": 5})
    assert res_broad["ok"] is True and res_broad["count"] >= 4
    assert all(not c.get("image_url") for c in ex_broad.resolved_output_cards())
    assert all("has_image" in item for item in res_broad["products"])
    assert all(not item.get("notes") for item in res_broad["products"])

    # 1b. Focused 1-3 SKU search (audience='trẻ em' -> 3 hits): auto-attaches real images, skips missing-image BJVD
    session_list: dict[str, Any] = {"history": [], "order_state": {}, "last_products": [], "compact_state": {}}
    ex_list = AgentToolExecutor(
        db=temp_db,
        user_id="u_t3_list",
        channel="web",
        session=session_list,
        turn_id=1,
        identity={"brand_name": "DT Food", "hotline": "0833 83 11 83"},
        company_profile={},
        promotions={"sku_promos": []},
        policies_cfg={},
        products=products,
        qa_list=[],
        raw_user_message="cho anh vài mẫu cho bé nhé",
    )
    res_list = ex_list.execute("search_products", {"audience": "trẻ em", "limit": 5})
    assert res_list["ok"] is True and 2 <= res_list["count"] <= 3
    list_cards = ex_list.resolved_output_cards()
    assert any(c.get("image_url", "").startswith("/product-images/") for c in list_cards)
    assert all((not c.get("image_url")) for c in list_cards if c["sku"] == "BJVD")
    assert all("has_image" in item for item in res_list["products"])
    assert all(not item.get("notes") for item in res_list["products"])

    # 2. Single-SKU detail search (1 hit, has image): auto-attaches 1 image_url + full notes in verified_facts
    ex_single = AgentToolExecutor(
        db=temp_db,
        user_id="u_t3_single",
        channel="web",
        session={"history": [], "order_state": {}, "last_products": ["TTRN", "BJVD"], "compact_state": {}},
        turn_id=2,
        identity={"brand_name": "DT Food", "hotline": "0833 83 11 83"},
        company_profile={},
        promotions={"sku_promos": []},
        policies_cfg={},
        products=products,
        qa_list=[],
        raw_user_message="giới thiệu chi tiết mẫu 1 cho anh nhé",
    )
    res_single = ex_single.execute("search_products", {"query": "1"})
    assert res_single["ok"] is True and res_single["count"] == 1
    assert res_single["products"][0]["has_image"] is True
    assert "90%" in res_single["products"][0]["notes"]
    out_cards = ex_single.resolved_output_cards()
    assert len(out_cards) == 1 and out_cards[0]["image_url"].startswith("/product-images/TTRN?v=")

    # Verifier accepts truthful % from notes, still blocks fabricated %
    allowed = "\n".join(ex_single.verified_facts)
    ok_real, reason_real = verify_agent_reply(
        "Dạ Thạch thanh rong nho 3 vị (15 cây/Hộp) giá 77.000đ, thành phần gồm rong nho 90% và nước muối bão hòa 10% ạ.",
        allowed,
    )
    assert ok_real is True, reason_real
    ok_fake, reason_fake = verify_agent_reply(
        "Dạ mẫu này giá 77.000đ đang giảm 50% ạ.",
        allowed,
    )
    assert ok_fake is False and "unverified_percent:50" in reason_fake

    # 3. Single-SKU search on missing-image SKU (BJVD): has_image=False and no image_url
    ex_bj = AgentToolExecutor(
        db=temp_db,
        user_id="u_t3_bj",
        channel="web",
        session={"history": [], "order_state": {}, "last_products": ["BJVD"], "compact_state": {}},
        turn_id=2,
        identity={"brand_name": "DT Food", "hotline": "0833 83 11 83"},
        company_profile={},
        promotions={"sku_promos": []},
        policies_cfg={},
        products=products,
        qa_list=[],
        raw_user_message="chi tiết mẫu 1",
    )
    res_bj = ex_bj.execute("search_products", {"query": "1"})
    assert res_bj["products"][0]["has_image"] is False
    assert all(not c.get("image_url") for c in ex_bj.resolved_output_cards())


def test_get_product_images_tool_handles_reuse_mixed_and_missing_skus(image_env):
    from app.agent_tools import AgentToolExecutor

    _, temp_db, _, _, _ = image_env
    products = temp_db.get_all_products()

    # Mixed list reused from last_products when items omitted
    session_mix: dict[str, Any] = {
        "history": [],
        "order_state": {},
        "last_products": ["KN-YKT70", "BJVD", "TTRN", "DT-YKD70"],
        "compact_state": {},
    }
    ex_mix = AgentToolExecutor(
        db=temp_db,
        user_id="u_t3_mix",
        channel="web",
        session=session_mix,
        turn_id=3,
        identity={"brand_name": "DT Food", "hotline": "0833 83 11 83"},
        company_profile={},
        promotions={"sku_promos": []},
        policies_cfg={},
        products=products,
        qa_list=[],
        raw_user_message="gửi ảnh mấy mẫu trên đi em",
    )
    res_mix = ex_mix.execute("get_product_images", {})
    assert res_mix["ok"] is True
    assert res_mix["sent_count"] == 2
    assert [x["sku"] for x in res_mix["with_images"]] == ["KN-YKT70", "TTRN"]
    assert [x["sku"] for x in res_mix["missing_images"]] == ["BJVD"]
    cards_mix = ex_mix.resolved_output_cards()
    assert [c["sku"] for c in cards_mix] == ["KN-YKT70", "TTRN"]
    assert all(c["image_url"].startswith("/product-images/") for c in cards_mix)

    # All-missing explicit request
    ex_miss = AgentToolExecutor(
        db=temp_db,
        user_id="u_t3_miss",
        channel="web",
        session={"history": [], "order_state": {}, "last_products": ["BJVD"], "compact_state": {}},
        turn_id=3,
        identity={"brand_name": "DT Food", "hotline": "0833 83 11 83"},
        company_profile={},
        promotions={"sku_promos": []},
        policies_cfg={},
        products=products,
        qa_list=[],
        raw_user_message="cho xem ảnh Baby Joy vị dâu",
    )
    res_miss = ex_miss.execute("get_product_images", {"items": ["BJVD"]})
    assert res_miss["ok"] is True
    assert res_miss["sent_count"] == 0
    assert [x["sku"] for x in res_miss["missing_images"]] == ["BJVD"]
    assert ex_miss.resolved_output_cards() == []
    assert "chưa có ảnh" in ex_miss.fallback_render.lower()


def test_agent_core_compound_image_plus_quote_and_offline_image_request(image_env, monkeypatch):
    import asyncio
    import app.agent_core as core_mod

    _, temp_db, temp_engine, _, _ = image_env

    # 1. Offline explicit image request reuses last_products
    temp_db.save_session("u_off_img", [], {}, ["KN-YDP70", "BJVD"], {})
    off_res = asyncio.run(temp_engine.chat("u_off_img", "có ảnh mẫu không em", channel="web"))
    img_cards = [c for c in off_res["cards"] if c.get("image_url")]
    assert [c["sku"] for c in img_cards] == ["KN-YDP70"], off_res
    assert "chưa có ảnh" in off_res["reply"].lower() or "baby joy" in off_res["reply"].lower(), off_res

    # 2. Mocked live compound turn: get_product_images + quote_cart in one turn
    monkeypatch.setattr(cfg.settings, "llm_mode", "live")
    monkeypatch.setattr(cfg.settings, "llm_base_url", "https://mock.local/v1")
    monkeypatch.setattr(cfg.settings, "llm_api_key", "mock-key")
    monkeypatch.setattr(cfg.settings, "llm_model", "mock-agent")

    temp_db.save_session("u_live_cmp", [], {}, ["KN-YDP70", "TTRN"], {})
    calls = {"n": 0}

    async def _fake_call_tools(**kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            return {
                "ok": True,
                "content": "",
                "tool_calls": [
                    {"id": "tc1", "name": "get_product_images", "raw_arguments": '{"items": ["1"]}', "arguments": {"items": ["1"]}},
                    {"id": "tc2", "name": "quote_cart", "raw_arguments": '{"items": [{"sku": "1", "qty": 2}]}', "arguments": {"items": [{"sku": "1", "qty": 2}]}},
                ],
                "model": "mock-agent",
                "status_code": 200,
                "error": "",
            }
        return {
            "ok": True,
            "content": "Dạ em gửi ảnh Yến chưng đường phèn 18% KHANEST - (Hũ lẻ) kèm báo giá 2 hũ là 82.000đ (chưa gồm phí ship) ạ!",
            "tool_calls": [],
            "model": "mock-agent",
            "status_code": 200,
            "error": "",
        }

    monkeypatch.setattr(core_mod, "call_openai_with_tools", _fake_call_tools)
    live_res = asyncio.run(temp_engine.chat("u_live_cmp", "gửi ảnh mẫu 1 rồi tính giúp anh 2 hũ", channel="web"))
    assert live_res["mode_used"] == "agent_live", live_res
    assert "82.000đ" in live_res["reply"], live_res
    assert "18%" in live_res["reply"], live_res
    live_imgs = [c for c in live_res["cards"] if c.get("image_url")]
    assert len(live_imgs) == 1 and live_imgs[0]["sku"] == "KN-YDP70", live_res


def test_zalo_send_photo_calls_api_and_validates_inputs(monkeypatch):
    import asyncio
    import app.zalo_bot as zb

    called: list[tuple[str, dict[str, Any]]] = []

    async def _fake_call_api(method: str, payload: dict[str, Any] | None = None, timeout: float = 10.0):
        called.append((method, dict(payload or {})))
        return {"ok": True, "result": {"message_id": "m_photo_1"}}

    monkeypatch.setattr(zb, "call_api", _fake_call_api)

    res = asyncio.run(
        zb.send_photo(
            "chat_99",
            "https://bot.example.com/product-images/KN-YDP70?v=123",
            "Yến chưng đường phèn 18% · 41.000đ",
        )
    )
    assert res["ok"] is True
    assert called == [
        (
            "sendPhoto",
            {
                "chat_id": "chat_99",
                "photo": "https://bot.example.com/product-images/KN-YDP70?v=123",
                "caption": "Yến chưng đường phèn 18% · 41.000đ",
            },
        )
    ]

    with pytest.raises(zb.ZaloBotError):
        asyncio.run(zb.send_photo("", "https://bot.example.com/img.jpg"))
    with pytest.raises(zb.ZaloBotError):
        asyncio.run(zb.send_photo("chat_99", ""))


def test_meta_webhook_sends_images_direct_and_debounced_and_skips_localhost(image_env, monkeypatch):
    import asyncio

    _, temp_db, _, _, _ = image_env
    sent_calls: list[tuple[str, str, str]] = []

    async def _fake_send_meta(recipient_id: str, reply_text: str = "", image_url: str = "") -> bool:
        sent_calls.append((recipient_id, reply_text, image_url))
        return True

    async def _noop_typing(_rid: str) -> None:
        return None

    monkeypatch.setattr(main_mod, "_send_meta_message", _fake_send_meta)
    monkeypatch.setattr(main_mod, "_send_meta_typing_on", _noop_typing)

    # 1. Direct path with public HTTPS base URL -> sends text + 1 image
    temp_db.save_session("fb_psid_img1", [], {}, ["KN-YDP70", "BJVD"], {})
    payload = {
        "object": "page",
        "entry": [
            {
                "messaging": [
                    {
                        "sender": {"id": "psid_img1"},
                        "message": {"mid": "mid_img_direct_1", "text": "có ảnh mẫu không em"},
                    }
                ]
            }
        ],
    }
    res_pub = asyncio.run(
        main_mod._process_meta_webhook_body(payload, send_live=True, public_base_url="https://bot.example.com")
    )
    assert res_pub["processed"][0]["sent_to_meta"] is True
    assert len(sent_calls) == 2
    assert sent_calls[0][1] and not sent_calls[0][2]
    assert sent_calls[1][2].startswith("https://bot.example.com/product-images/KN-YDP70?v=")

    # 2. Localhost base URL -> sends text only, skips image push
    sent_calls.clear()
    payload["entry"][0]["messaging"][0]["message"]["mid"] = "mid_img_local_2"
    asyncio.run(
        main_mod._process_meta_webhook_body(payload, send_live=True, public_base_url="http://127.0.0.1:8000")
    )
    assert len(sent_calls) == 1 and sent_calls[0][2] == ""

    # 3. Debounced path -> flushes and sends text + image
    sent_calls.clear()
    monkeypatch.setattr(cfg.settings, "meta_page_access_token", "fake_page_token")
    monkeypatch.setattr(cfg.settings, "webhook_debounce_sec", 0.05)
    monkeypatch.setattr(cfg.settings, "webhook_debounce_max_sec", 0.2)
    payload["entry"][0]["messaging"][0]["message"]["mid"] = "mid_img_deb_3"

    async def _run_debounced():
        await main_mod._process_meta_webhook_body(
            payload, send_live=True, public_base_url="https://bot.example.com"
        )
        await main_mod._webhook_debouncer.flush_all()

    asyncio.run(_run_debounced())
    assert len(sent_calls) == 2
    assert sent_calls[1][2].startswith("https://bot.example.com/product-images/KN-YDP70?v=")


def test_zalo_webhook_sends_photo_direct_and_debounced_and_isolates_photo_errors(image_env, monkeypatch):
    import asyncio
    from app.zalo_bot import ZaloBotError

    _, temp_db, _, _, _ = image_env
    text_calls: list[tuple[str, str]] = []
    photo_calls: list[tuple[str, str, str]] = []
    fail_photo = {"flag": False}

    async def _fake_zalo_text(chat_id: str, text: str):
        text_calls.append((chat_id, text))
        return {"ok": True}

    async def _fake_zalo_photo(chat_id: str, photo_url: str, caption: str = ""):
        photo_calls.append((chat_id, photo_url, caption))
        if fail_photo["flag"]:
            raise ZaloBotError("photo_failed")
        return {"ok": True}

    monkeypatch.setattr(main_mod, "zalo_send_text", _fake_zalo_text)
    monkeypatch.setattr(main_mod, "zalo_send_photo", _fake_zalo_photo)

    temp_db.save_session("zalo_chat_img1", [], {}, ["KN-YDP70", "BJVD"], {})
    upd = {
        "event_name": "message.text.received",
        "message": {
            "message_id": "zm_img_1",
            "chat": {"id": "chat_img1", "chat_type": "PRIVATE"},
            "from": {"id": "chat_img1", "display_name": "Khách Zalo", "is_bot": False},
            "text": "có ảnh mẫu không em",
        },
    }

    # 1. Direct path with public HTTPS URL -> sends text + photo
    res_ok = asyncio.run(
        main_mod._process_zalo_update(upd, send_live=True, public_base_url="https://bot.example.com")
    )
    assert res_ok["sent_to_zalo"] is True
    assert len(text_calls) == 1
    assert len(photo_calls) == 1
    assert photo_calls[0][1].startswith("https://bot.example.com/product-images/KN-YDP70?v=")

    # 2. Photo error does NOT flip sent_to_zalo=False or raise
    text_calls.clear()
    photo_calls.clear()
    fail_photo["flag"] = True
    upd["message"]["message_id"] = "zm_img_2"
    res_err = asyncio.run(
        main_mod._process_zalo_update(upd, send_live=True, public_base_url="https://bot.example.com")
    )
    assert res_err["sent_to_zalo"] is True
    assert len(text_calls) == 1 and len(photo_calls) == 1

    # 3. Debounced Zalo path sends text + photo
    text_calls.clear()
    photo_calls.clear()
    fail_photo["flag"] = False
    monkeypatch.setattr(cfg.settings, "zalo_bot_token", "fake_zalo_token")
    monkeypatch.setattr(cfg.settings, "webhook_debounce_sec", 0.05)
    monkeypatch.setattr(cfg.settings, "webhook_debounce_max_sec", 0.2)
    upd["message"]["message_id"] = "zm_img_3"

    async def _run_zalo_deb():
        await main_mod._process_zalo_update(
            upd, send_live=True, public_base_url="https://bot.example.com"
        )
        await main_mod._webhook_debouncer.flush_all()

    asyncio.run(_run_zalo_deb())
    assert len(text_calls) == 1 and len(photo_calls) == 1
    assert photo_calls[0][1].startswith("https://bot.example.com/product-images/KN-YDP70?v=")


def test_review_important1_compound_fallback_preserves_quote_and_image_notice(image_env):
    from app.agent_tools import AgentToolExecutor

    _, temp_db, _, _, _ = image_env
    products = temp_db.get_all_products()

    # Order A: quote_cart first, then get_product_images (missing image) -> BOTH preserved
    ex_a = AgentToolExecutor(
        db=temp_db,
        user_id="u_rev1a",
        channel="web",
        session={"history": [], "order_state": {}, "last_products": ["BJVD"], "compact_state": {}},
        turn_id=2,
        identity={"brand_name": "DT Food", "hotline": "0833 83 11 83"},
        company_profile={},
        promotions={"sku_promos": []},
        policies_cfg={},
        products=products,
        qa_list=[],
        raw_user_message="gửi ảnh và báo giá 2 hộp Baby Joy vị dâu",
    )
    ex_a.execute("quote_cart", {"items": [{"sku": "BJVD", "qty": 2}]})
    ex_a.execute("get_product_images", {"items": ["BJVD"]})
    assert "660.000đ" in ex_a.fallback_render, ex_a.fallback_render
    assert "chưa có ảnh" in ex_a.fallback_render.lower(), ex_a.fallback_render

    # Order B: get_product_images first, then quote_cart -> BOTH preserved
    ex_b = AgentToolExecutor(
        db=temp_db,
        user_id="u_rev1b",
        channel="web",
        session={"history": [], "order_state": {}, "last_products": ["BJVD"], "compact_state": {}},
        turn_id=2,
        identity={"brand_name": "DT Food", "hotline": "0833 83 11 83"},
        company_profile={},
        promotions={"sku_promos": []},
        policies_cfg={},
        products=products,
        qa_list=[],
        raw_user_message="gửi ảnh và báo giá 2 hộp Baby Joy vị dâu",
    )
    ex_b.execute("get_product_images", {"items": ["BJVD"]})
    ex_b.execute("quote_cart", {"items": [{"sku": "BJVD", "qty": 2}]})
    assert "660.000đ" in ex_b.fallback_render, ex_b.fallback_render
    assert "chưa có ảnh" in ex_b.fallback_render.lower(), ex_b.fallback_render


def test_review_important2_offline_image_no_complaint_hijack_and_resolves_name(image_env):
    import asyncio

    _, temp_db, temp_engine, _, _ = image_env

    # (a) Complaint mentioning "có ảnh hộp bị vỡ" MUST NOT misroute to offline_product_images
    temp_db.save_session("u_rev2a", [], {}, ["KN-YDP70"], {})
    r_complaint = asyncio.run(
        temp_engine.chat("u_rev2a", "tôi có ảnh hộp hàng bị vỡ đây nè", channel="web")
    )
    assert r_complaint["matched_level"] != "offline_product_images", r_complaint
    assert all(not c.get("image_url") for c in r_complaint["cards"]), r_complaint

    # (b) Product-name image request ("cho xem ảnh Baby Joy vị dâu") resolves Baby Joy, NOT stale last_products KN-YDP70
    temp_db.save_session("u_rev2b", [], {}, ["KN-YDP70"], {})
    r_named = asyncio.run(
        temp_engine.chat("u_rev2b", "cho xem ảnh Baby Joy vị dâu", channel="web")
    )
    assert r_named["matched_level"] == "offline_product_images", r_named
    assert all(not c.get("image_url") for c in r_named["cards"]), r_named
    assert "baby joy" in r_named["reply"].lower() and "chưa có ảnh" in r_named["reply"].lower(), r_named


def test_review_important3_delete_sku_cleans_up_custom_image(image_env):
    import app.product_images as img_mod

    client, _, _, _, _ = image_env
    r_up = client.post(
        "/api/products/BJVD/image",
        files={"image": ("bjvd.png", MINI_PNG, "image/png")},
    )
    assert r_up.status_code == 200
    assert img_mod.has_custom_product_image("BJVD") is True

    r_del = client.delete("/api/products/BJVD")
    assert r_del.status_code == 200
    assert img_mod.has_custom_product_image("BJVD") is False
    assert client.get("/product-images/BJVD").status_code == 404


def test_review_important5_strict_product_images_prefix_and_zalo_https_only(image_env):
    _, temp_db, _, _, _ = image_env

    # _slim_image_cards rejects non-/product-images/ URLs
    mid = temp_db.append_chat_message(
        "u_rev5",
        "web",
        "assistant",
        "test",
        cards=[
            {"sku": "EVIL", "name": "Evil", "image_url": "https://evil.example.com/x.png"},
            {"sku": "KN-YDP70", "name": "Valid", "image_url": "/product-images/KN-YDP70?v=1"},
        ],
    )
    msgs = {m["id"]: m for m in temp_db.get_conversation_messages("u_rev5")}
    assert [c["sku"] for c in msgs[mid]["cards"]] == ["KN-YDP70"]

    # _resolve_public_image_urls rejects arbitrary external image_url and rejects plain http for Zalo (require_https=True)
    cards = [
        {"sku": "EVIL", "name": "Evil", "image_url": "https://evil.example.com/x.png"},
        {"sku": "KN-YDP70", "name": "Valid", "image_url": "/product-images/KN-YDP70?v=1"},
    ]
    resolved_https = main_mod._resolve_public_image_urls(cards, "https://bot.example.com", require_https=True)
    assert len(resolved_https) == 1 and resolved_https[0][1] == "https://bot.example.com/product-images/KN-YDP70?v=1"
    assert main_mod._resolve_public_image_urls(cards, "http://bot.example.com", require_https=True) == []
