"""Offline regression tests covering 5 high-risk production paths (Mục 18, 0 live AI/network calls)."""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
import hashlib
import hmac
import json
import sqlite3
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

import app.config as cfg
import app.main as main_mod
import app.product_images as product_images
import app.sheets_sync as sheets_sync
import app.zalo_bot as zalo_bot
from app.database import Database
from app.debouncer import MessageDebouncer
from app.pricing import build_sku_upsell_offer, calculate_cart, calculate_promo_trap


def _sign_meta(secret: str, raw_body: bytes) -> str:
    return "sha256=" + hmac.new(secret.encode("utf-8"), raw_body, hashlib.sha256).hexdigest()


# =========================================================================
# 1. Webhooks (Meta & Zalo) + Rate Limiter
# =========================================================================
def test_meta_webhook_get_rejects_wrong_token_and_mode(monkeypatch):
    monkeypatch.setattr(cfg.settings, "meta_verify_token", "verify_secret_123")
    client = TestClient(main_mod.app)

    r_bad_tok = client.get(
        "/webhook",
        params={"hub.mode": "subscribe", "hub.verify_token": "wrong", "hub.challenge": "ch_1"},
    )
    assert r_bad_tok.status_code == 403

    r_bad_mode = client.get(
        "/webhook",
        params={
            "hub.mode": "unsubscribe",
            "hub.verify_token": "verify_secret_123",
            "hub.challenge": "ch_1",
        },
    )
    assert r_bad_mode.status_code == 403

    r_ok = client.get(
        "/webhook",
        params={
            "hub.mode": "subscribe",
            "hub.verify_token": "verify_secret_123",
            "hub.challenge": "ch_ok_42",
        },
    )
    assert r_ok.status_code == 200
    assert r_ok.text == "ch_ok_42"


def test_meta_webhook_post_enforces_hmac_signature_and_json(monkeypatch):
    secret = "meta_secret_abc"
    monkeypatch.setattr(cfg.settings, "meta_app_secret", secret)
    monkeypatch.setattr(cfg.settings, "meta_page_access_token", "")
    client = TestClient(main_mod.app)

    raw_valid = json.dumps({"entry": []}).encode("utf-8")

    r_missing = client.post("/webhook", content=raw_valid, headers={"Content-Type": "application/json"})
    assert r_missing.status_code == 403

    r_invalid = client.post(
        "/webhook",
        content=raw_valid,
        headers={"Content-Type": "application/json", "X-Hub-Signature-256": "sha256=deadbeef"},
    )
    assert r_invalid.status_code == 403

    bad_json = b"{broken_json"
    r_bad_json = client.post(
        "/webhook",
        content=bad_json,
        headers={
            "Content-Type": "application/json",
            "X-Hub-Signature-256": _sign_meta(secret, bad_json),
        },
    )
    assert r_bad_json.status_code == 400

    r_ok = client.post(
        "/webhook",
        content=raw_valid,
        headers={
            "Content-Type": "application/json",
            "X-Hub-Signature-256": _sign_meta(secret, raw_valid),
        },
    )
    assert r_ok.status_code == 200
    assert r_ok.json()["status"] == "EVENT_RECEIVED"


def test_chat_rate_limiter_returns_429_with_cors_on_flood(tmp_path, monkeypatch):
    iso_db = Database(tmp_path / "rate_limit.db")
    monkeypatch.setattr(main_mod, "db", iso_db)
    monkeypatch.setattr(cfg.settings, "admin_password", "")
    monkeypatch.setattr(
        main_mod,
        "_chat_rate_limiter",
        main_mod._SlidingWindowCounter(limit=2, window_sec=60.0),
    )

    async def _fast_chat(**kwargs):
        return {
            "reply": "Dạ chào anh ạ.",
            "intent": "greeting",
            "matched_level": "offline",
            "mode_used": "offline_stub",
            "latency_ms": 1,
            "cards": [],
        }

    monkeypatch.setattr(main_mod.engine, "chat", _fast_chat)
    client = TestClient(main_mod.app)

    for _ in range(2):
        r = client.post("/api/chat", json={"user_id": "flood_u1", "message": "chào"})
        assert r.status_code == 200
        assert r.headers.get("access-control-allow-origin") == "*"

    r_flood = client.post("/api/chat", json={"user_id": "flood_u1", "message": "chào"})
    assert r_flood.status_code == 429
    assert r_flood.headers.get("access-control-allow-origin") == "*"


def test_zalo_webhook_invalid_json_dedup_and_queued_dispatch(tmp_path, monkeypatch):
    iso_db = Database(tmp_path / "zalo_wh.db")
    monkeypatch.setattr(main_mod, "db", iso_db)
    monkeypatch.setattr(cfg.settings, "zalo_bot_webhook_secret", "zalo_sec_42")
    monkeypatch.setattr(cfg.settings, "zalo_bot_token", "")
    monkeypatch.setattr(cfg.settings, "admin_password", "")

    chat_calls: list[str] = []

    async def _stub_chat(**kwargs):
        chat_calls.append(kwargs.get("message", ""))
        return {
            "reply": "Dạ em hỗ trợ anh ạ.",
            "intent": "general_chat",
            "matched_level": "offline",
            "mode_used": "offline_stub",
            "latency_ms": 1,
            "cards": [],
        }

    async def _noop_send(*args, **kwargs):
        return None

    monkeypatch.setattr(main_mod.engine, "chat", _stub_chat)
    monkeypatch.setattr(main_mod, "_send_zalo_reply_with_images", _noop_send)

    client = TestClient(main_mod.app)
    headers = {"X-Bot-Api-Secret-Token": "zalo_sec_42", "Content-Type": "application/json"}

    r_no_sec = client.post("/webhook/zalo", content=b"{}", headers={"Content-Type": "application/json"})
    assert r_no_sec.status_code == 403

    r_bad_sec = client.post(
        "/webhook/zalo",
        content=b"{}",
        headers={"X-Bot-Api-Secret-Token": "wrong_sec", "Content-Type": "application/json"},
    )
    assert r_bad_sec.status_code == 403

    r_bad = client.post("/webhook/zalo", content=b"{invalid", headers=headers)
    assert r_bad.status_code == 400

    update_payload = {
        "event_name": "message.text.received",
        "message": {
            "message_id": "z_mid_unique_1",
            "text": "cho anh hỏi giá yến",
            "from": {"id": "z_user_1", "display_name": "Ken", "is_bot": False},
            "chat": {"id": "z_chat_1", "chat_type": "PRIVATE"},
        },
    }
    r1 = client.post("/webhook/zalo", json=update_payload, headers=headers)
    assert r1.status_code == 200
    assert r1.json()["processed_count"] == 1
    assert len(chat_calls) == 1

    # Duplicate message_id must be deduplicated without calling engine again.
    r2 = client.post("/webhook/zalo", json=update_payload, headers=headers)
    assert r2.status_code == 200
    assert r2.json()["processed_count"] == 0
    assert r2.json()["skipped_count"] == 1
    assert len(chat_calls) == 1

    # When ZALO_BOT_TOKEN is configured, webhook queues background dispatch immediately.
    queued_calls: list[dict[str, Any]] = []

    async def _spy_process_zalo(body, send_live=True, public_base_url=""):
        queued_calls.append({"body": body, "send_live": send_live})
        return {"status": "EVENT_RECEIVED", "processed_count": 1, "skipped_count": 0, "processed": []}

    monkeypatch.setattr(cfg.settings, "zalo_bot_token", "fake_zalo_tok")
    monkeypatch.setattr(main_mod, "_process_zalo_body", _spy_process_zalo)

    r_q = client.post("/webhook/zalo", json=update_payload, headers=headers)
    assert r_q.status_code == 200
    assert r_q.json() == {"status": "EVENT_RECEIVED", "queued": True}
    assert len(queued_calls) == 1
    assert queued_calls[0]["send_live"] is True


# =========================================================================
# 2. Promo Trap & Next-Tier Upsell Math
# =========================================================================
def test_calculate_promo_trap_non_stacking_and_stacking_branches():
    # Branch A: BOGO (30k) > threshold discount (10k) -> picks BOGO, payable unchanged.
    res_bogo = calculate_promo_trap(
        [(30000, 2)],
        buy_x=2,
        get_y=1,
        threshold=50000,
        threshold_discount=10000,
        allow_stacking=False,
    )
    assert res_bogo["gross_subtotal"] == 60000
    assert res_bogo["free_items_value"] == 30000
    assert res_bogo["threshold_discount"] == 10000
    assert res_bogo["payable"] == 60000
    assert "Mua 2 tặng 1" in res_bogo["applied_rule"]

    # Branch B: threshold discount (15k) > BOGO (10k) -> picks threshold, subtracts 15k.
    res_thresh = calculate_promo_trap(
        [(10000, 2), (40000, 1)],
        buy_x=2,
        get_y=1,
        threshold=50000,
        threshold_discount=15000,
        allow_stacking=False,
    )
    assert res_thresh["gross_subtotal"] == 60000
    assert res_thresh["free_items_value"] == 10000
    assert res_thresh["threshold_discount"] == 15000
    assert res_thresh["payable"] == 45000
    assert "Giảm 15.000đ" in res_thresh["applied_rule"]

    # Branch C: allow_stacking=True combines both.
    res_stack = calculate_promo_trap(
        [(10000, 2), (40000, 1)],
        buy_x=2,
        get_y=1,
        threshold=50000,
        threshold_discount=15000,
        allow_stacking=True,
    )
    assert res_stack["payable"] == 45000
    assert res_stack["free_items_value"] == 10000
    assert "Cộng dồn" in res_stack["applied_rule"]

    # Branch D: neither threshold nor buy_x reached.
    res_none = calculate_promo_trap(
        [(10000, 1)],
        buy_x=2,
        get_y=1,
        threshold=50000,
        threshold_discount=10000,
        allow_stacking=False,
    )
    assert res_none["payable"] == 10000
    assert "Chưa đạt" in res_none["applied_rule"]


def test_build_sku_upsell_offer_next_tier_and_cart_integration():
    product = {
        "sku": "KN-YDP70",
        "name": "KhaNest - Yến chưng đường phèn 70ml",
        "retail_price": 41000,
    }
    promotions = {
        "sku_promos": [
            {
                "enabled": True,
                "skus": ["KN-YDP70"],
                "buy_qty": 7,
                "free_qty": 1,
                "gift_type": "same_sku",
            }
        ]
    }

    # Exact multiples return no upsell offer.
    assert build_sku_upsell_offer(product, 7, promotions) is None
    assert build_sku_upsell_offer(product, 14, promotions) is None

    # Below first tier (5/7 -> hot upsell, need 2).
    first_tier = build_sku_upsell_offer(product, 5, promotions)
    assert first_tier is not None
    assert first_tier["is_next_tier"] is False
    assert first_tier["is_hot"] is True
    assert first_tier["need"] == 2
    assert first_tier["target_qty"] == 7
    assert first_tier["target_earned_gifts"] == 1
    assert first_tier["total_received"] == 8

    # Next tier (10 on buy-7-get-1 -> need 4 to reach 14, total_received=16).
    next_tier = build_sku_upsell_offer(product, 10, promotions)
    assert next_tier is not None
    assert next_tier["is_next_tier"] is True
    assert next_tier["need"] == 4
    assert next_tier["target_qty"] == 14
    assert next_tier["extra_cost"] == 4 * 41000
    assert next_tier["target_subtotal"] == 14 * 41000
    assert next_tier["target_earned_gifts"] == 2
    assert next_tier["total_received"] == 16
    assert next_tier["effective_unit_price"] == round((14 * 41000) / 16)

    # Cart calculation at qty=10 awards 1 free gift AND emits next-tier upsell hint.
    cart = calculate_cart([{"product": product, "qty": 10}], promotions=promotions)
    assert cart["subtotal"] == 410000
    assert len(cart["promo_gifts"]) == 1
    assert "tặng 1 hũ cùng loại" in cart["promo_gifts"][0]
    assert len(cart["promo_hints"]) == 1
    assert "lấy thêm 4 hũ" in cart["promo_hints"][0]


# =========================================================================
# 3. Zalo Bot Error & Secret Redaction + Multipart Upload
# =========================================================================
_ORIG_ASYNC_CLIENT = httpx.AsyncClient


def _patch_zalo_transport(monkeypatch, handler):
    transport = httpx.MockTransport(handler)

    def _client_factory(*args, **kwargs):
        kwargs["transport"] = transport
        return _ORIG_ASYNC_CLIENT(*args, **kwargs)

    monkeypatch.setattr(zalo_bot.httpx, "AsyncClient", _client_factory)


def test_zalo_call_api_errors_never_leak_bot_token(monkeypatch):
    secret = "SUPER_SECRET_ZALO_TOKEN_999"
    monkeypatch.setattr(cfg.settings, "zalo_bot_token", secret)

    # Case A: Network exception containing secret URL.
    def _raise_connect(req: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError(f"failed connecting to {req.url}", request=req)

    _patch_zalo_transport(monkeypatch, _raise_connect)
    with pytest.raises(zalo_bot.ZaloBotError) as exc_net:
        asyncio.run(zalo_bot.call_api("getMe"))
    assert secret not in str(exc_net.value)

    # Case B: HTTP 500 JSON error.
    _patch_zalo_transport(
        monkeypatch,
        lambda req: httpx.Response(500, json={"ok": False, "error_code": 500, "description": "Server boom"}),
    )
    with pytest.raises(zalo_bot.ZaloBotError) as exc_500:
        asyncio.run(zalo_bot.call_api("getMe"))
    assert "500" in str(exc_500.value)
    assert secret not in str(exc_500.value)

    # Case C: HTTP 200 with ok=False.
    _patch_zalo_transport(
        monkeypatch,
        lambda req: httpx.Response(200, json={"ok": False, "error_code": 401, "description": "Unauthorized"}),
    )
    with pytest.raises(zalo_bot.ZaloBotError) as exc_ok_false:
        asyncio.run(zalo_bot.call_api("getMe"))
    assert "401" in str(exc_ok_false.value)
    assert secret not in str(exc_ok_false.value)

    # Case D: Non-JSON response.
    _patch_zalo_transport(
        monkeypatch,
        lambda req: httpx.Response(502, content=b"<html>Bad Gateway</html>"),
    )
    with pytest.raises(zalo_bot.ZaloBotError) as exc_html:
        asyncio.run(zalo_bot.call_api("getMe"))
    assert "HTTP 502" in str(exc_html.value)
    assert secret not in str(exc_html.value)

    # Case E: Valid JSON but not a dict.
    _patch_zalo_transport(monkeypatch, lambda req: httpx.Response(200, json=["unexpected"]))
    with pytest.raises(zalo_bot.ZaloBotError):
        asyncio.run(zalo_bot.call_api("getMe"))


def test_zalo_send_photo_file_missing_caption_truncation_webp_and_redaction(tmp_path, monkeypatch):
    secret = "ZALO_PHOTO_SECRET_777"
    monkeypatch.setattr(cfg.settings, "zalo_bot_token", secret)

    # Missing file -> clear error without network.
    with pytest.raises(zalo_bot.ZaloBotError, match="Không tìm thấy tệp ảnh"):
        asyncio.run(zalo_bot.send_photo_file("chat_1", tmp_path / "does_not_exist.webp"))

    webp_path = tmp_path / "SAMPLE.WEBP"
    webp_path.write_bytes(b"RIFF\x10\x00\x00\x00WEBPVP8 " + b"\x00" * 16)

    captured: dict[str, Any] = {}

    def _capture_upload(req: httpx.Request) -> httpx.Response:
        captured["url"] = str(req.url)
        captured["body"] = req.read()
        return httpx.Response(200, json={"ok": True, "result": {"message_id": "m1"}})

    _patch_zalo_transport(monkeypatch, _capture_upload)
    long_caption = "A" * 2500
    res = asyncio.run(zalo_bot.send_photo_file("chat_99", webp_path, caption=long_caption))
    assert res["ok"] is True
    assert captured["url"].endswith("/sendPhoto")
    body_text = captured["body"].decode("latin-1")
    assert "Content-Type: image/webp" in body_text
    assert ("A" * zalo_bot.MAX_TEXT_LEN) in body_text
    assert ("A" * (zalo_bot.MAX_TEXT_LEN + 1)) not in body_text

    # Unknown extension safely falls back to image/jpeg.
    bin_path = tmp_path / "photo.bin"
    bin_path.write_bytes(b"\xff\xd8\xff\xe0" + b"\x00" * 16)
    res_bin = asyncio.run(zalo_bot.send_photo_file("chat_99", bin_path, caption="fallback"))
    assert res_bin["ok"] is True
    assert "Content-Type: image/jpeg" in captured["body"].decode("latin-1")

    # HTTP 500 JSON error on multipart upload raises sanitized error without secret.
    _patch_zalo_transport(
        monkeypatch,
        lambda req: httpx.Response(500, json={"ok": False, "error_code": 500, "description": "Upload boom"}),
    )
    with pytest.raises(zalo_bot.ZaloBotError) as exc_500:
        asyncio.run(zalo_bot.send_photo_file("chat_99", webp_path, caption="test"))
    assert "500" in str(exc_500.value)
    assert secret not in str(exc_500.value)

    # Network error during multipart upload redacts secret.
    def _fail_upload(req: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError(f"upload fail {req.url}", request=req)

    _patch_zalo_transport(monkeypatch, _fail_upload)
    with pytest.raises(zalo_bot.ZaloBotError) as exc_up:
        asyncio.run(zalo_bot.send_photo_file("chat_99", webp_path, caption="test"))
    assert secret not in str(exc_up.value)


# =========================================================================
# 4. Google Sheets Sync: Rollback, Existing-Row Update, Retry Exhaustion
# =========================================================================
class _FakeWorksheet:
    def __init__(self, col1: list[str] | None = None, fail_append_rows: Exception | None = None):
        self._col1 = list(col1 or [])
        self._fail_append_rows = fail_append_rows
        self.updated_calls: list[dict[str, Any]] = []
        self.appended_rows: list[list[Any]] = []

    def col_values(self, col_idx: int) -> list[str]:
        assert col_idx == 1
        return list(self._col1)

    def update(self, **kwargs):
        self.updated_calls.append(kwargs)

    def append_row(self, row: list[Any], **kwargs):
        self.appended_rows.append(row)

    def append_rows(self, rows: list[list[Any]], **kwargs):
        if self._fail_append_rows is not None:
            raise self._fail_append_rows
        self.appended_rows.extend(rows)


def test_sheets_sync_batch_failure_keeps_sqlite_unsynced_and_records_error(tmp_path, monkeypatch):
    iso_db = Database(tmp_path / "sheets_rollback.db")
    creds_file = tmp_path / "creds.json"
    creds_file.write_text('{"client_email": "bot@test.iam.gserviceaccount.com"}', encoding="utf-8")

    o1 = iso_db.create_order(
        {
            "user_id": "u1",
            "customer_name": "Khách 1",
            "phone": "0901111111",
            "address": "HCM",
            "product_sku": "KN-YDP70",
            "product_name": "Yến 1",
            "quantity": 1,
            "unit_price": 41000,
            "total_price": 41000,
        }
    )
    o2 = iso_db.create_order(
        {
            "user_id": "u2",
            "customer_name": "Khách 2",
            "phone": "0902222222",
            "address": "HN",
            "product_sku": "KN-YDP70",
            "product_name": "Yến 2",
            "quantity": 2,
            "unit_price": 41000,
            "total_price": 82000,
        }
    )
    assert len(iso_db.list_unsynced_orders()) == 2

    monkeypatch.setattr(main_mod, "db", iso_db)
    monkeypatch.setattr(cfg.settings, "admin_password", "")
    monkeypatch.setattr(cfg.settings, "gsheet_id", "sheet_id_test")
    monkeypatch.setattr(cfg.settings, "gsheet_creds_path", creds_file)
    monkeypatch.setattr(sheets_sync.time, "sleep", lambda _sec: None)

    failing_ws = _FakeWorksheet(
        col1=["Mã đơn"],
        fail_append_rows=RuntimeError("503 Service Unavailable"),
    )
    monkeypatch.setattr(sheets_sync, "_get_worksheet", lambda tab, headers: (failing_ws, True))

    client = TestClient(main_mod.app)
    resp = client.post("/api/orders/sync-sheets", params={"scope": "orders"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["ok"] is False
    assert body["synced_orders"] == 0
    assert body["failed"] == 2
    assert "503" in sheets_sync.get_last_sheet_sync_error()

    # Both orders MUST remain sheet_synced=0 in SQLite.
    remaining_ids = {row["id"] for row in iso_db.list_unsynced_orders()}
    assert remaining_ids == {o1["id"], o2["id"]}

    # Support ticket batch rollback also keeps sheet_synced=0 on failure.
    t1 = iso_db.create_support_ticket(
        {
            "user_id": "u_sup",
            "reason": "Hỏi giá sỉ",
            "original_message": "cho anh giá sỉ",
            "phone": "0903333333",
        }
    )
    resp_sup = client.post("/api/orders/sync-sheets", params={"scope": "support"})
    assert resp_sup.status_code == 200
    assert resp_sup.json()["ok"] is False
    assert resp_sup.json()["synced_tickets"] == 0
    assert resp_sup.json()["failed"] == 1
    assert {row["id"] for row in iso_db.list_unsynced_tickets()} == {t1["id"]}


def test_sync_support_to_sheet_updates_existing_row_raw(tmp_path, monkeypatch):
    creds_file = tmp_path / "creds.json"
    creds_file.write_text('{"client_email": "bot@test.iam.gserviceaccount.com"}', encoding="utf-8")
    monkeypatch.setattr(cfg.settings, "gsheet_id", "sheet_id_test")
    monkeypatch.setattr(cfg.settings, "gsheet_creds_path", creds_file)

    ws = _FakeWorksheet(col1=["Mã hỗ trợ", "#7", "#8"])
    monkeypatch.setattr(sheets_sync, "_get_worksheet", lambda tab, headers: (ws, True))

    ticket = {
        "id": 7,
        "created_at": "2026-12-27 08:00:00",
        "user_id": "fb_77",
        "reason": "Hỏi giá sỉ",
        "original_message": "xin giá sỉ 20 lốc",
        "phone": "0909888777",
        "status": "Chờ xử lý",
    }
    res = sheets_sync.sync_support_to_sheet(ticket)
    assert res["synced"] is True
    assert len(ws.appended_rows) == 0
    assert len(ws.updated_calls) == 1
    call = ws.updated_calls[0]
    assert call["range_name"] == "A2"
    assert call["value_input_option"] == "RAW"
    assert "0909888777" in call["values"][0]


def test_sheets_run_with_retry_exhausts_transient_and_fails_fast_permanent(monkeypatch):
    sleeps: list[float] = []
    monkeypatch.setattr(sheets_sync.time, "sleep", lambda s: sleeps.append(s))

    attempts_transient = 0

    def _always_timeout():
        nonlocal attempts_transient
        attempts_transient += 1
        raise TimeoutError("timed out")

    with pytest.raises(TimeoutError):
        sheets_sync._run_with_retry(_always_timeout, retries=2, backoff=(0.5, 1.5))
    assert attempts_transient == 3
    assert sleeps == [0.5, 1.5]

    sleeps.clear()
    attempts_perm = 0

    def _perm_denied():
        nonlocal attempts_perm
        attempts_perm += 1
        raise PermissionError("403 permission denied")

    with pytest.raises(PermissionError):
        sheets_sync._run_with_retry(_perm_denied, retries=2, backoff=(0.5, 1.5))
    assert attempts_perm == 1
    assert sleeps == []


# =========================================================================
# 5. SQLite Legacy Migration, Multi-Thread WAL, Debouncer, Image Boundaries
# =========================================================================
def test_sqlite_legacy_schema_migrates_products_and_chat_messages(tmp_path):
    legacy_db = tmp_path / "legacy_v1.db"
    conn = sqlite3.connect(str(legacy_db))
    try:
        conn.executescript(
            """
            CREATE TABLE products (
                sku TEXT PRIMARY KEY,
                stt INTEGER,
                barcode TEXT,
                name TEXT NOT NULL,
                brand TEXT,
                category TEXT,
                pack_spec TEXT,
                retail_price INTEGER NOT NULL,
                retail_price_no_vat INTEGER DEFAULT 0,
                case_price INTEGER DEFAULT 0,
                target_users_json TEXT DEFAULT '[]',
                synonyms_json TEXT DEFAULT '[]',
                buy_url TEXT,
                notes TEXT
            );
            INSERT INTO products (
                sku, stt, barcode, name, brand, category, pack_spec,
                retail_price, retail_price_no_vat, case_price, notes
            ) VALUES (
                'LEG-01', 1, '', 'Yến Legacy 70ml', 'DTNest', 'Yến', '24 hũ/thùng',
                50000, 45000, 1200000, 'Hàng cũ'
            );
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
            );
            INSERT INTO chat_messages (created_at, user_id, channel, role, message)
            VALUES ('2026-12-26 10:00:00', 'legacy_u1', 'web', 'user', 'Xin chào');
            """
        )
        conn.commit()
    finally:
        conn.close()

    migrated = Database(legacy_db)
    with migrated._connect() as c:
        prod_cols = {r["name"] for r in c.execute("PRAGMA table_info(products)").fetchall()}
        msg_cols = {r["name"] for r in c.execute("PRAGMA table_info(chat_messages)").fetchall()}

    assert "pack_spec" not in prod_cols
    assert "case_price" not in prod_cols
    assert "sales_channel" in prod_cols
    assert "trace_json" in msg_cols
    assert "cards_json" in msg_cols

    prod = migrated.get_product_by_sku("LEG-01")
    assert prod is not None
    assert prod["name"] == "Yến Legacy 70ml"
    assert prod["sales_channel"] == "online"

    msgs = migrated.get_conversation_messages("legacy_u1", limit=10)
    assert len(msgs) == 1
    assert msgs[0]["message"] == "Xin chào"
    assert msgs[0]["trace"] == {}


def test_sqlite_wal_concurrent_multithread_writes(tmp_path):
    wal_db = Database(tmp_path / "wal_mt.db")
    with wal_db._connect() as conn:
        mode = str(conn.execute("PRAGMA journal_mode").fetchone()[0]).lower()
    assert mode == "wal"

    def _write_worker(idx: int) -> None:
        uid = f"mt_user_{idx % 4}"
        wal_db.append_chat_message(uid, "web", "user", f"msg #{idx}")
        if idx % 2 == 0:
            wal_db.create_order(
                {
                    "user_id": uid,
                    "customer_name": f"Khách {idx}",
                    "phone": "0901234567",
                    "address": "HCM",
                    "product_sku": "KN-YDP70",
                    "product_name": "Yến",
                    "quantity": 1,
                    "unit_price": 41000,
                    "total_price": 41000,
                }
            )

    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = [pool.submit(_write_worker, i) for i in range(32)]
        for fut in futures:
            fut.result()

    assert wal_db.count_orders() == 16
    total_msgs = sum(len(wal_db.get_conversation_messages(f"mt_user_{i}", limit=50)) for i in range(4))
    assert total_msgs == 32


def test_message_debouncer_isolates_callback_errors_dedups_images_and_coalesces_sticker():
    async def _scenario():
        deb = MessageDebouncer(idle_sec=0.05, max_wait_sec=0.25)
        good_results: list[tuple[str, list[str], bool]] = []
        recovered_results: list[str] = []
        good_done = asyncio.Event()
        bad_done = asyncio.Event()

        async def _boom_cb(text: str, images: list[str], is_sticker: bool) -> None:
            bad_done.set()
            raise RuntimeError("simulated callback crash")

        async def _good_cb(text: str, images: list[str], is_sticker: bool) -> None:
            good_results.append((text, images, is_sticker))
            good_done.set()

        async def _recover_cb(text: str, images: list[str], is_sticker: bool) -> None:
            recovered_results.append(text)

        assert await deb.enqueue("bad_u", "crash me", callback=_boom_cb) is True
        assert (
            await deb.enqueue(
                "good_u",
                "chào em",
                images=["https://img/1.jpg", "https://img/2.jpg"],
                is_sticker=True,
                callback=_good_cb,
            )
            is True
        )
        assert (
            await deb.enqueue(
                "good_u",
                "cho anh xem yến",
                images=["https://img/1.jpg", "https://img/3.jpg"],
                is_sticker=False,
                callback=_good_cb,
            )
            is False
        )

        # Verify automatic debounce timer fires BEFORE calling flush_all().
        await asyncio.wait_for(asyncio.gather(good_done.wait(), bad_done.wait()), timeout=1.5)
        assert len(good_results) == 1
        merged_text, merged_imgs, merged_sticker = good_results[0]
        assert merged_text == "chào em\ncho anh xem yến"
        assert merged_imgs == ["https://img/1.jpg", "https://img/2.jpg", "https://img/3.jpg"]
        assert merged_sticker is True

        # Wait briefly for bad_u task finally/lock release, then verify key lock was not wedged.
        await deb.flush_all()
        await deb.enqueue("bad_u", "recovered msg", callback=_recover_cb)
        await deb.flush_all()
        assert recovered_results == ["recovered msg"]

    asyncio.run(_scenario())


def test_product_image_upload_boundaries_400_413_415_and_valid_png(tmp_path, monkeypatch):
    iso_db = Database(tmp_path / "img_bounds.db")
    iso_db.upsert_product(
        {
            "sku": "TEST-IMG1",
            "stt": 1,
            "name": "Test Yến Image",
            "brand": "DTNest",
            "retail_price": 50000,
        }
    )
    prod_dir = tmp_path / "prod_images"
    custom_dir = prod_dir / "custom"
    prod_dir.mkdir(parents=True, exist_ok=True)

    monkeypatch.setattr(main_mod, "db", iso_db)
    monkeypatch.setattr(cfg.settings, "admin_password", "")
    monkeypatch.setattr(product_images, "PRODUCT_IMAGES_DIR", prod_dir)
    monkeypatch.setattr(product_images, "CUSTOM_PRODUCT_IMAGES_DIR", custom_dir)

    client = TestClient(main_mod.app)

    # 404: Unknown SKU.
    r_404 = client.post(
        "/api/products/NON-EXISTENT/image",
        files={"image": ("ok.png", b"\x89PNG\r\n\x1a\n" + b"\x00" * 16, "image/png")},
    )
    assert r_404.status_code == 404

    # 400: Empty upload.
    r_empty = client.post(
        "/api/products/TEST-IMG1/image",
        files={"image": ("empty.png", b"", "image/png")},
    )
    assert r_empty.status_code == 400

    # 413: Exceeds 4 MB cap.
    oversized = b"\xff\xd8\xff\xe0" + (b"\x00" * main_mod.MAX_IMAGE_BYTES)
    r_big = client.post(
        "/api/products/TEST-IMG1/image",
        files={"image": ("big.jpg", oversized, "image/jpeg")},
    )
    assert r_big.status_code == 413

    # 415: Invalid magic bytes.
    r_bad_magic = client.post(
        "/api/products/TEST-IMG1/image",
        files={"image": ("fake.png", b"not-a-real-image", "image/png")},
    )
    assert r_bad_magic.status_code == 415

    # 415: Real PNG bytes declared as JPEG (MIME mismatch).
    png_bytes = b"\x89PNG\r\n\x1a\n" + b"\x00" * 32
    r_mismatch = client.post(
        "/api/products/TEST-IMG1/image",
        files={"image": ("mismatch.jpg", png_bytes, "image/jpeg")},
    )
    assert r_mismatch.status_code == 415

    # 200: Valid PNG saves into isolated custom_dir only.
    r_ok = client.post(
        "/api/products/TEST-IMG1/image",
        files={"image": ("ok.png", png_bytes, "image/png")},
    )
    assert r_ok.status_code == 200
    assert r_ok.json()["has_custom_image"] is True
    assert (custom_dir / "TEST-IMG1.png").is_file()
