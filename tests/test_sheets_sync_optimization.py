"""Hồi quy tối ưu Google Sheets: cache client, retry, RAW batch, legacy tab, status sync và UI."""

from __future__ import annotations

import os
import re
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import app.config as cfg
import app.main as main_mod
import app.sheets_sync as sheets_sync
from app.database import Database
from app.sheets_sync import ORDER_HEADERS, SUPPORT_HEADERS

REPO_ROOT = Path(__file__).resolve().parents[1]


class _FakeWorksheetNotFound(Exception):
    pass


class FakeWorksheet:
    def __init__(self, title: str = "", header: list[str] | None = None):
        self.title = title
        self._rows: list[list[object]] = [list(header)] if header else []
        self.appended: list[tuple[list[object], str | None]] = []
        self.appended_batches: list[tuple[list[list[object]], str | None]] = []
        self.cell_updates: list[tuple[int, int, str]] = []
        self.range_updates: list[tuple[str, list[list[object]], str | None]] = []
        self.batch_updates: list[tuple[list[dict[str, object]], str | None]] = []

    def row_values(self, idx: int) -> list[object]:
        return list(self._rows[0]) if self._rows else []

    def col_values(self, idx: int) -> list[str]:
        return [str(r[0]) if r else "" for r in self._rows]

    def append_row(self, row, value_input_option=None):
        self.appended.append((list(row), value_input_option))
        self._rows.append(list(row))

    def append_rows(self, rows, value_input_option=None):
        self.appended_batches.append(([list(r) for r in rows], value_input_option))
        self._rows.extend([list(r) for r in rows])

    def update(self, *args, values=None, range_name=None, value_input_option=None):
        if values is None and range_name is None and len(args) >= 2:
            if isinstance(args[0], str):
                range_name, values = args[0], args[1]
            else:
                values, range_name = args[0], args[1]
        self.range_updates.append((range_name, [list(r) for r in (values or [])], value_input_option))
        m = re.fullmatch(r"([A-Z]+)(\d+)", str(range_name or ""))
        if m and values and values[0]:
            col = 0
            for ch in m.group(1):
                col = col * 26 + (ord(ch) - 64)
            self.cell_updates.append((int(m.group(2)), col, str(values[0][0])))

    def batch_update(self, data, value_input_option=None):
        self.batch_updates.append((list(data), value_input_option))

    def update_cell(self, row: int, col: int, value: str):
        self.cell_updates.append((row, col, value))


class FakeSpreadsheet:
    def __init__(self, sheets: dict[str, FakeWorksheet] | None = None):
        self.sheets = dict(sheets or {})

    def worksheet(self, title: str) -> FakeWorksheet:
        if title not in self.sheets:
            raise _FakeWorksheetNotFound(title)
        return self.sheets[title]

    def add_worksheet(self, title: str, rows: int = 1000, cols: int = 10):
        ws = FakeWorksheet(title)
        self.sheets[title] = ws
        return ws


class _FakeClient:
    def __init__(self, spreadsheet: FakeSpreadsheet):
        self._spreadsheet = spreadsheet

    def open_by_key(self, key: str) -> FakeSpreadsheet:
        return self._spreadsheet


@pytest.fixture
def api_env(tmp_path, monkeypatch):
    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(cfg, "DATA_DIR", data_dir)
    db = Database(db_path=tmp_path / "sheets_opt.db")
    monkeypatch.setattr(main_mod, "db", db)
    monkeypatch.setattr(cfg.settings, "admin_password", "")
    monkeypatch.setattr(cfg.settings, "meta_app_secret", "")
    sheets_sync.clear_gsheet_cache()
    sheets_sync._clear_sync_error()
    client = TestClient(main_mod.app)
    try:
        yield client, db
    finally:
        client.close()
        sheets_sync.clear_gsheet_cache()
        sheets_sync._clear_sync_error()


def _enable_gsheet(tmp_path: Path, monkeypatch, sheet_id: str = "SHEET_TEST") -> Path:
    creds = tmp_path / "credentials.json"
    creds.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(cfg.settings, "gsheet_id", sheet_id)
    monkeypatch.setattr(cfg.settings, "gsheet_creds_path", creds)
    sheets_sync.clear_gsheet_cache()
    return creds


def _order(**overrides):
    base = {
        "id": 1,
        "created_at": "2026-12-16 10:00:00",
        "customer_name": "Nguyễn Văn A",
        "phone": "0123456789",
        "address": "12 Lê Lợi, Nha Trang",
        "product_sku": "SP01",
        "product_name": "Yến chưng tươi",
        "quantity": 2,
        "total_price": 200000,
        "status": "Mới",
    }
    base.update(overrides)
    return base


def test_client_cache_reuses_client_and_invalidates_on_config_or_mtime_change(
    tmp_path, monkeypatch
):
    import gspread
    from google.oauth2.service_account import Credentials

    creds = _enable_gsheet(tmp_path, monkeypatch)
    fake_ws = FakeWorksheet("DonHang", ORDER_HEADERS)
    fake_ss = FakeSpreadsheet({"DonHang": fake_ws})
    counts = {"authorize": 0}

    def fake_authorize(_creds):
        counts["authorize"] += 1
        return _FakeClient(fake_ss)

    monkeypatch.setattr(gspread, "authorize", fake_authorize)
    monkeypatch.setattr(gspread, "WorksheetNotFound", _FakeWorksheetNotFound)
    monkeypatch.setattr(
        Credentials,
        "from_service_account_file",
        classmethod(lambda cls, *a, **k: object()),
    )

    # conftest chặn Google Sheets thật bằng cách thay _get_worksheet; ở đây ta chỉ
    # cần kiểm tra cache của _get_spreadsheet nên dùng lại logic mở tab tối giản.
    def passthrough_worksheet(tab_name, headers):
        ws = sheets_sync._get_spreadsheet().worksheet(tab_name)
        if not ws.row_values(1):
            ws.append_row(headers, value_input_option="RAW")
        return ws, True

    monkeypatch.setattr(sheets_sync, "_get_worksheet", passthrough_worksheet)

    assert sheets_sync.sync_order_to_sheet(_order())["synced"] is True
    assert sheets_sync.sync_order_to_sheet(_order())["synced"] is True
    assert counts["authorize"] == 1

    monkeypatch.setattr(cfg.settings, "gsheet_id", "SHEET_OTHER")
    assert sheets_sync.sync_order_to_sheet(_order())["synced"] is True
    assert counts["authorize"] == 2

    st = creds.stat()
    forced_ns = st.st_mtime_ns + 1_000_000_000
    os.utime(creds, ns=(forced_ns, forced_ns))
    assert sheets_sync.sync_order_to_sheet(_order())["synced"] is True
    assert counts["authorize"] == 3


def test_retry_backoff_retries_transient_429_and_fails_fast_on_403(monkeypatch):
    sleeps: list[float] = []
    monkeypatch.setattr(sheets_sync.time, "sleep", lambda s: sleeps.append(s))

    calls = {"n": 0}

    def flaky():
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("429 Quota exceeded")
        return "ok"

    assert sheets_sync._run_with_retry(flaky) == "ok"
    assert calls["n"] == 2
    assert sleeps == [1.0]

    sleeps.clear()
    denied = {"n": 0}

    def permanent():
        denied["n"] += 1
        raise PermissionError("403 Permission denied")

    with pytest.raises(PermissionError):
        sheets_sync._run_with_retry(permanent)
    assert denied["n"] == 1
    assert sleeps == []


def test_batch_sync_uses_raw_preserves_leading_zero_and_deduplicates_by_id(
    api_env, tmp_path, monkeypatch
):
    client, db = api_env
    _enable_gsheet(tmp_path, monkeypatch)

    o1 = db.create_order(
        {
            "customer_name": "Khách Một",
            "phone": "0123456789",
            "address": "Địa chỉ 1",
            "product_sku": "SP01",
            "product_name": "Sản phẩm 1",
            "quantity": 1,
            "unit_price": 100000,
            "total_price": 100000,
        }
    )
    o2 = db.create_order(
        {
            "customer_name": "Khách Hai",
            "phone": "0987654321",
            "address": "Địa chỉ 2",
            "product_sku": "SP02",
            "product_name": "Sản phẩm 2",
            "quantity": 1,
            "unit_price": 123000,
            "total_price": 123000,
        }
    )

    fake_ws = FakeWorksheet("DonHang", ORDER_HEADERS)
    fake_ws._rows.append([f"#{o1['id']}"] + [""] * (len(ORDER_HEADERS) - 1))
    monkeypatch.setattr(
        sheets_sync, "_get_worksheet", lambda tab, headers: (fake_ws, True)
    )

    res = client.post("/api/orders/sync-sheets?scope=orders")
    assert res.status_code == 200, res.text
    data = res.json()
    assert data["ok"] is True
    assert data["synced_orders"] == 2

    assert len(fake_ws.appended_batches) == 1
    rows, value_input_option = fake_ws.appended_batches[0]
    assert value_input_option == "RAW"
    assert len(rows) == 1
    row = rows[0]
    assert row[0] == f"#{o2['id']}"
    assert row[2] == "Khách Hai"
    assert isinstance(row[3], str) and row[3] == "0987654321"
    assert isinstance(row[7], int) and row[7] == 1
    assert isinstance(row[8], int) and row[8] == 123000

    orders = {o["id"]: o for o in db.list_orders()}
    assert orders[o1["id"]]["sheet_synced"] == 1
    assert orders[o2["id"]]["sheet_synced"] == 1


def test_legacy_9col_sheet_compatibility_without_id_column(tmp_path, monkeypatch):
    _enable_gsheet(tmp_path, monkeypatch)
    legacy_header = [
        "Thời gian",
        "Tên khách",
        "SĐT",
        "Địa chỉ",
        "Mã SKU",
        "Sản phẩm",
        "Số lượng",
        "Tổng tiền",
        "Trạng thái",
    ]
    fake_ws = FakeWorksheet("DonHang", legacy_header)
    monkeypatch.setattr(
        sheets_sync, "_get_worksheet", lambda tab, headers: (fake_ws, False)
    )

    result = sheets_sync.sync_order_to_sheet(_order(id=5))
    assert result["synced"] is True
    assert len(fake_ws.appended) == 1
    row, value_input_option = fake_ws.appended[0]
    assert value_input_option == "RAW"
    assert len(row) == 9
    assert row[0] == "2026-12-16 10:00:00"
    assert "#5" not in row


def test_admin_status_patch_updates_sheet_row_by_order_id(
    api_env, tmp_path, monkeypatch
):
    client, db = api_env
    _enable_gsheet(tmp_path, monkeypatch)

    order = db.create_order(
        {
            "customer_name": "Khách Trạng Thái",
            "phone": "0901111222",
            "address": "Địa chỉ 3",
            "product_sku": "SP03",
            "product_name": "Sản phẩm 3",
            "quantity": 1,
            "unit_price": 100000,
            "total_price": 100000,
        }
    )
    ticket = db.create_support_ticket(
        {
            "user_id": "u_ticket_status",
            "reason": "Cần nhân viên",
            "original_message": "Tôi cần hỗ trợ",
            "phone": "0933333333",
        }
    )

    fake_ws = FakeWorksheet("DonHang", ORDER_HEADERS)
    fake_ws._rows.append([f"#{order['id']}"] + [""] * (len(ORDER_HEADERS) - 1))
    if ticket["id"] != order["id"]:
        fake_ws._rows.append([f"#{ticket['id']}"] + [""] * (len(ORDER_HEADERS) - 1))
    monkeypatch.setattr(
        sheets_sync, "_get_worksheet", lambda tab, headers: (fake_ws, True)
    )

    res_order = client.patch(
        f"/api/orders/{order['id']}", json={"status": "Đã xác nhận"}
    )
    assert res_order.status_code == 200, res_order.text
    order_row = [r[0] for r in fake_ws._rows].index(f"#{order['id']}") + 1
    assert (order_row, len(ORDER_HEADERS), "Đã xác nhận") in fake_ws.cell_updates

    res_ticket = client.patch(
        f"/api/support/{ticket['id']}", json={"status": "Đã xong"}
    )
    assert res_ticket.status_code == 200, res_ticket.text
    ticket_row = [r[0] for r in fake_ws._rows].index(f"#{ticket['id']}") + 1
    assert (ticket_row, len(SUPPORT_HEADERS), "Đã xong") in fake_ws.cell_updates


def test_api_orders_and_ui_expose_unsynced_count_and_last_error(api_env):
    client, db = api_env
    db.create_order(
        {
            "customer_name": "Khách Đếm",
            "phone": "0900000000",
            "address": "Địa chỉ 4",
            "product_sku": "SP04",
            "product_name": "Sản phẩm 4",
            "quantity": 1,
            "unit_price": 100000,
            "total_price": 100000,
        }
    )

    data = client.get("/api/orders").json()
    assert data["unsynced_count"] == 1
    assert "last_sheet_error" in data and isinstance(data["last_sheet_error"], str)

    html = (REPO_ROOT / "static" / "index.html").read_text(encoding="utf-8")
    for marker in (
        "sheetsLastErr",
        "unsynced_count",
        "last_sheet_error",
        "loadOrdersAndSupport()",
    ):
        assert marker in html, f"Thiếu marker UI: {marker}"
    dangerous = re.findall(
        r"""(?:onclick|onchange|oninput|ontoggle)="[^"]*\$\{esc\(""", html
    )
    assert dangerous == [], f"Phát hiện inline JS handler chứa esc(): {dangerous}"
