"""Cách ly tuyệt đối Google Sheets thật trong mọi bài chạy pytest."""

from __future__ import annotations

import pytest

import app.config as cfg
import app.sheets_sync as sheets_sync


def _block_live_gsheet(*args, **kwargs):
    raise RuntimeError(
        "Chặn gọi Google Sheets API thật trong pytest; hãy mock sync_order_to_sheet / sync_support_to_sheet."
    )


@pytest.fixture(autouse=True)
def _isolate_google_sheets_in_tests(monkeypatch: pytest.MonkeyPatch, tmp_path):
    """Tắt cấu hình Google Sheets thật và chặn ghi mạng thật khi chạy pytest."""
    monkeypatch.setattr(cfg.settings, "gsheet_id", "")
    monkeypatch.setattr(cfg.settings, "gsheet_creds_path", tmp_path / "_no_live_credentials.json")
    monkeypatch.setattr(sheets_sync, "_get_worksheet", _block_live_gsheet)
