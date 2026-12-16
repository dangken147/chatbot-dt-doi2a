"""Hồi quy cho luồng đồng bộ Google Sheets: chuẩn hóa ID, chẩn đoán, backfill và UI trung thực."""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import app.config as cfg
import app.engine as engine_mod
import app.main as main_mod
from app.database import Database
from app.engine import ChatEngine
from app.sheets_sync import test_gsheet_connection as run_gsheet_connection


def _write_creds(path: Path, data: object) -> None:
    path.write_text(json.dumps(data), encoding="utf-8")


def test_normalize_gsheet_id_extracts_from_full_url_and_preserves_bare_id(tmp_path, monkeypatch):
    assert (
        cfg.normalize_gsheet_id("https://docs.google.com/spreadsheets/d/1AbC_dE-2F/edit?gid=123")
        == "1AbC_dE-2F"
    )
    assert cfg.normalize_gsheet_id("  https://docs.google.com/spreadsheets/d/XYZ_123/edit#gid=0  ") == "XYZ_123"
    assert cfg.normalize_gsheet_id("  BareID_123  ") == "BareID_123"

    env_file = tmp_path / ".env"
    env_file.write_text(
        "GSHEET_ID=https://docs.google.com/spreadsheets/d/FromEnvID_99/edit?gid=5\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(cfg, "ENV_PATH", env_file)
    cfg.settings.reload()
    assert cfg.settings.gsheet_id == "FromEnvID_99"

    orig_gsheet_id = cfg.settings.gsheet_id
    monkeypatch.setenv("GSHEET_ID", orig_gsheet_id)
    try:
        cfg.save_env_settings(
            {"GSHEET_ID": "https://docs.google.com/spreadsheets/d/FromSaveID_77/edit?gid=9"}
        )
        assert cfg.settings.gsheet_id == "FromSaveID_77"
        assert "GSHEET_ID=FromSaveID_77" in env_file.read_text(encoding="utf-8")
    finally:
        monkeypatch.delenv("GSHEET_ID", raising=False)
        cfg.settings.gsheet_id = orig_gsheet_id


def test_public_settings_exposes_creds_status_and_email_never_private_key(tmp_path, monkeypatch):
    creds = tmp_path / "credentials.json"
    _write_creds(
        creds,
        {
            "type": "service_account",
            "client_email": "bot@proj.iam.gserviceaccount.com",
            "private_key": "-----BEGIN PRIVATE KEY-----\nUNIQUE_PRIVATE_MATERIAL_XYZ\n-----END PRIVATE KEY-----\n",
        },
    )
    monkeypatch.setattr(cfg.settings, "gsheet_creds_path", creds)
    pub = cfg.settings.to_public_dict()
    assert pub["GSHEET_CREDS_EXISTS"] is True
    assert pub["GSHEET_SERVICE_EMAIL"] == "bot@proj.iam.gserviceaccount.com"
    assert "PRIVATE KEY" not in json.dumps(pub, ensure_ascii=False)
    assert "UNIQUE_PRIVATE_MATERIAL_XYZ" not in json.dumps(pub, ensure_ascii=False)
    assert "PRIVATE KEY" not in str(pub)

    creds.write_text("{malformed json", encoding="utf-8")
    pub_bad = cfg.settings.to_public_dict()
    assert pub_bad["GSHEET_CREDS_EXISTS"] is True
    assert pub_bad["GSHEET_SERVICE_EMAIL"] == ""

    missing = tmp_path / "nope.json"
    monkeypatch.setattr(cfg.settings, "gsheet_creds_path", missing)
    pub_missing = cfg.settings.to_public_dict()
    assert pub_missing["GSHEET_CREDS_EXISTS"] is False
    assert pub_missing["GSHEET_SERVICE_EMAIL"] == ""


def test_gsheet_connection_reports_missing_id_missing_creds_permission_error_and_success(
    tmp_path, monkeypatch
):
    creds = tmp_path / "credentials.json"
    monkeypatch.setattr(cfg.settings, "admin_password", "")
    client = TestClient(main_mod.app)
    try:
        # 1. Thiếu GSHEET_ID
        monkeypatch.setattr(cfg.settings, "gsheet_id", "")
        monkeypatch.setattr(cfg.settings, "gsheet_creds_path", creds)
        res_missing_id = run_gsheet_connection()
        assert res_missing_id["ok"] is False
        assert "GSHEET_ID" in res_missing_id["message"]
        api_missing_id = client.post("/api/settings/test-gsheet")
        assert api_missing_id.status_code == 200
        assert api_missing_id.json()["ok"] is False

        # 2. Thiếu credentials.json
        monkeypatch.setattr(cfg.settings, "gsheet_id", "SheetID_123")
        monkeypatch.setattr(cfg.settings, "gsheet_creds_path", tmp_path / "missing_creds.json")
        res_missing_creds = run_gsheet_connection()
        assert res_missing_creds["ok"] is False
        assert "missing_creds.json" in res_missing_creds["message"]

        # 3. credentials.json hỏng / thiếu client_email
        monkeypatch.setattr(cfg.settings, "gsheet_creds_path", creds)
        creds.write_text("{broken", encoding="utf-8")
        res_bad_json = run_gsheet_connection()
        assert res_bad_json["ok"] is False
        assert res_bad_json["service_email"] == ""
        assert "client_email" in res_bad_json["message"]

        # 4. Thiếu quyền 403 / chưa share Sheet cho Service Account
        _write_creds(creds, {"client_email": "bot@proj.iam.gserviceaccount.com"})
        monkeypatch.setattr(cfg.settings, "gsheet_creds_path", creds)

        import gspread
        from google.oauth2.service_account import Credentials

        monkeypatch.setattr(
            Credentials,
            "from_service_account_file",
            classmethod(lambda cls, *a, **k: object()),
        )

        class ForbiddenClient:
            def open_by_key(self, key):
                raise PermissionError("403 Permission denied")

        monkeypatch.setattr(gspread, "authorize", lambda c: ForbiddenClient())
        res_403 = run_gsheet_connection()
        assert res_403["ok"] is False
        assert res_403["service_email"] == "bot@proj.iam.gserviceaccount.com"
        assert "bot@proj.iam.gserviceaccount.com" in res_403["message"]
        assert "Editor" in res_403["message"]
        api_403 = client.post("/api/settings/test-gsheet")
        assert api_403.status_code == 200
        assert api_403.json()["ok"] is False
        assert "bot@proj.iam.gserviceaccount.com" in api_403.json()["message"]

        # 5. Thành công
        class FakeWorksheet:
            def __init__(self, title):
                self.title = title

        class FakeSpreadsheet:
            title = "Bảng đơn DT Food"

            def worksheets(self):
                return [FakeWorksheet("DonHang"), FakeWorksheet("CanHoTro")]

        class OkClient:
            def open_by_key(self, key):
                return FakeSpreadsheet()

        monkeypatch.setattr(gspread, "authorize", lambda c: OkClient())
        res_ok = run_gsheet_connection()
        assert res_ok["ok"] is True
        assert res_ok["title"] == "Bảng đơn DT Food"
        assert res_ok["tabs"] == ["DonHang", "CanHoTro"]
        assert res_ok["service_email"] == "bot@proj.iam.gserviceaccount.com"
        assert "Bảng đơn DT Food" in res_ok["message"]
        api_ok = client.post("/api/settings/test-gsheet")
        assert api_ok.status_code == 200
        assert api_ok.json()["ok"] is True
    finally:
        client.close()


def test_sync_sheets_endpoint_backfills_chronologically_and_handles_partial_failure(
    tmp_path, monkeypatch
):
    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(cfg, "DATA_DIR", data_dir)
    db = Database(db_path=tmp_path / "sheets_sync.db")
    monkeypatch.setattr(main_mod, "db", db)
    monkeypatch.setattr(cfg.settings, "admin_password", "")

    order1 = db.create_order(
        {
            "customer_name": "Khách 1",
            "phone": "0911111111",
            "address": "Địa chỉ 1",
            "product_sku": "SP01",
            "product_name": "Sản phẩm 1",
            "quantity": 1,
            "unit_price": 100000,
            "total_price": 100000,
        }
    )
    order2 = db.create_order(
        {
            "customer_name": "Khách 2",
            "phone": "0922222222",
            "address": "Địa chỉ 2",
            "product_sku": "SP02",
            "product_name": "Sản phẩm 2",
            "quantity": 1,
            "unit_price": 120000,
            "total_price": 120000,
        }
    )
    ticket1 = db.create_support_ticket(
        {
            "user_id": "u_ticket_1",
            "reason": "Cần nhân viên",
            "original_message": "Tôi cần hỗ trợ",
            "phone": "0933333333",
        }
    )

    client = TestClient(main_mod.app)
    try:
        # Chưa cấu hình Google Sheets
        monkeypatch.setattr(cfg.settings, "gsheet_id", "")
        monkeypatch.setattr(cfg.settings, "gsheet_creds_path", tmp_path / "missing.json")
        res_unconf = client.post("/api/orders/sync-sheets")
        assert res_unconf.status_code == 200
        body_unconf = res_unconf.json()
        assert body_unconf["ok"] is False
        assert body_unconf["synced_orders"] == 0
        assert body_unconf["synced_tickets"] == 0
        assert "GSHEET_ID" in body_unconf["message"]

        # Bật cấu hình (đủ ID + tệp khóa tồn tại)
        creds = tmp_path / "credentials.json"
        creds.write_text("{}", encoding="utf-8")
        monkeypatch.setattr(cfg.settings, "gsheet_id", "SheetID_ABC")
        monkeypatch.setattr(cfg.settings, "gsheet_creds_path", creds)

        call_order: list[str] = []

        def fake_sync_order(order_dict: dict):
            call_order.append(f"order:{order_dict['id']}")
            if order_dict["id"] == order1["id"]:
                return {"synced": True, "detail": "ok"}
            return {"synced": False, "detail": "Lỗi mạng giả lập"}

        def fake_sync_ticket(ticket_dict: dict):
            call_order.append(f"ticket:{ticket_dict['id']}")
            return {"synced": True, "detail": "ok"}

        monkeypatch.setattr(main_mod, "sync_order_to_sheet", fake_sync_order)
        monkeypatch.setattr(main_mod, "sync_support_to_sheet", fake_sync_ticket)

        res = client.post("/api/orders/sync-sheets?scope=all")
        assert res.status_code == 200
        data = res.json()
        assert call_order == [
            f"order:{order1['id']}",
            f"order:{order2['id']}",
            f"ticket:{ticket1['id']}",
        ]
        assert data["ok"] is False
        assert data["synced_orders"] == 1
        assert data["synced_tickets"] == 1
        assert data["failed"] == 1
        assert data["errors"]
        assert data["errors"][0].startswith(f"Đơn #{order2['id']}:")
        assert data["message"].startswith("Đã đồng bộ 1 đơn, 1 hỗ trợ; lỗi 1 mục:")

        orders_by_id = {o["id"]: o for o in db.list_orders()}
        assert orders_by_id[order1["id"]]["sheet_synced"] == 1
        assert orders_by_id[order2["id"]]["sheet_synced"] == 0
        tickets_by_id = {t["id"]: t for t in db.list_support_tickets()}
        assert tickets_by_id[ticket1["id"]]["sheet_synced"] == 1
        # Lần gọi lại chỉ còn đơn #2 chưa đồng bộ
        assert [o["id"] for o in db.list_unsynced_orders()] == [order2["id"]]
        assert db.list_unsynced_tickets() == []
    finally:
        client.close()


def test_engine_logs_warning_when_order_sheet_sync_fails(
    tmp_path, monkeypatch, caplog
):
    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    (data_dir / "bot_identity.json").write_text(
        json.dumps({"brand_name": "", "hotline": "", "greeting_text": ""}, ensure_ascii=False),
        encoding="utf-8",
    )
    (data_dir / "company_profile.json").write_text("{}", encoding="utf-8")
    (data_dir / "promotions.json").write_text(
        json.dumps(cfg.normalize_promotions_payload({}), ensure_ascii=False),
        encoding="utf-8",
    )
    monkeypatch.setattr(cfg, "DATA_DIR", data_dir)

    db = Database(db_path=tmp_path / "engine_sheets.db")
    monkeypatch.setattr(main_mod, "db", db)
    monkeypatch.setattr(main_mod, "engine", ChatEngine(db))
    monkeypatch.setattr(cfg.settings, "admin_password", "")
    monkeypatch.setattr(cfg.settings, "meta_app_secret", "")

    async def fake_llm(user_text: str, *args, **kwargs):
        return "[LLM_FALLBACK]", "live_llm_fallback"

    monkeypatch.setattr(engine_mod, "generate_llm_reply", fake_llm)
    monkeypatch.setattr(
        engine_mod,
        "sync_order_to_sheet",
        lambda order_dict: {"synced": False, "mode": "local_fallback", "detail": "Giả lập lỗi sheet"},
    )

    creds = tmp_path / "credentials.json"
    creds.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(cfg.settings, "gsheet_id", "SheetID_ENGINE")
    monkeypatch.setattr(cfg.settings, "gsheet_creds_path", creds)

    db.upsert_product(
        {
            "sku": "SP02",
            "name": "Sản phẩm thử nghiệm SP02",
            "category": "Thử nghiệm",
            "brand": "ShopA",
            "retail_price": 150000,
            "retail_price_no_vat": 136364,
            "unit": "hộp",
            "active": 1,
        }
    )
    db.save_session(
        "u_sheet_fail_log",
        [],
        order_state={
            "active": True,
            "step": "confirm",
            "product_sku": "SP02",
            "product_name": "Sản phẩm thử nghiệm SP02",
            "unit_price": 150000,
            "quantity": 1,
            "customer_name": "Nguyễn Văn C",
            "phone": "0912345678",
            "address": "123 Lê Lợi, Q1, TP.HCM",
        },
        last_products=["SP02"],
    )

    client = TestClient(main_mod.app)
    try:
        with caplog.at_level(logging.WARNING):
            res = client.post(
                "/api/chat",
                json={"user_id": "u_sheet_fail_log", "message": "Xác nhận", "dry_run": False},
            )
        assert res.status_code == 200
        assert any(
            "Google Sheet sync failed" in rec.getMessage()
            and rec.levelno >= logging.WARNING
            for rec in caplog.records
        ), f"Không thấy warning log: {[r.getMessage() for r in caplog.records]}"
        # Đơn vẫn lưu local và chưa đánh dấu đã đồng bộ
        orders = db.list_orders()
        assert len(orders) == 1
        assert orders[0]["sheet_synced"] == 0
    finally:
        client.close()


def test_index_html_sheets_ui_truthful_status_and_controls():
    html = (Path(__file__).resolve().parent.parent / "static" / "index.html").read_text(
        encoding="utf-8"
    )
    assert "s.GSHEET_CONFIGURED || s.GSHEET_ID" not in html
    for marker in (
        "testGsheetConn",
        "btnSyncSheets",
        "syncPendingSheets(this)",
        "/api/settings/test-gsheet",
        "/api/orders/sync-sheets",
        "Thiếu credentials.json",
        "Đã lên Sheet",
        "Chưa lên Sheet",
    ):
        assert marker in html, f"Thiếu marker UI: {marker}"
    dangerous = re.findall(
        r"""(?:onclick|onchange|oninput|ontoggle)="[^"]*\$\{esc\(""", html
    )
    assert dangerous == [], f"Phát hiện inline JS handler chứa esc(): {dangerous}"
