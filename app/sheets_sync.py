"""Đồng bộ song song Đơn hàng và Cần hỗ trợ ra Google Sheets (nếu đã cấu hình)."""

from __future__ import annotations

from typing import Any

from app.config import settings


def _get_worksheet(tab_name: str, headers: list[str]):
    """Mở tab trên Google Sheet; tự tạo tab kèm tiêu đề nếu chưa có."""
    import gspread
    from google.oauth2.service_account import Credentials

    scopes = [
        "https://www.googleapis.com/auth/spreadsheets",
        "https://www.googleapis.com/auth/drive",
    ]
    creds = Credentials.from_service_account_file(
        str(settings.gsheet_creds_path), scopes=scopes
    )
    client = gspread.authorize(creds)
    spreadsheet = client.open_by_key(settings.gsheet_id)
    try:
        ws = spreadsheet.worksheet(tab_name)
    except gspread.WorksheetNotFound:
        ws = spreadsheet.add_worksheet(title=tab_name, rows=1000, cols=len(headers))
        ws.append_row(headers)
    return ws


def sync_order_to_sheet(order: dict[str, Any]) -> dict[str, Any]:
    """Ghi 1 dòng đơn hàng mới vào tab DonHang."""
    if not settings.has_gsheet_config:
        return {"synced": False, "mode": "local_only", "detail": "Chưa cấu hình GSHEET_ID/credentials.json"}
    try:
        headers = [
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
        ws = _get_worksheet("DonHang", headers)
        ws.append_row(
            [
                order.get("created_at", ""),
                order["customer_name"],
                order["phone"],
                order["address"],
                order["product_sku"],
                order["product_name"],
                int(order["quantity"]),
                int(order["total_price"]),
                order.get("status", "Mới"),
            ]
        )
        return {"synced": True, "mode": "google_sheets", "detail": "Đã ghi tab DonHang"}
    except Exception as exc:
        return {"synced": False, "mode": "local_fallback", "detail": f"Lỗi Google Sheet: {exc}"}


def sync_support_to_sheet(ticket: dict[str, Any]) -> dict[str, Any]:
    """Ghi 1 dòng yêu cầu hỗ trợ vào tab CanHoTro."""
    if not settings.has_gsheet_config:
        return {"synced": False, "mode": "local_only", "detail": "Chưa cấu hình GSHEET_ID/credentials.json"}
    try:
        headers = ["Thời gian", "User ID", "Lý do", "Tin nhắn gốc", "SĐT", "Trạng thái"]
        ws = _get_worksheet("CanHoTro", headers)
        ws.append_row(
            [
                ticket.get("created_at", ""),
                ticket.get("user_id", ""),
                ticket["reason"],
                ticket["original_message"],
                ticket.get("phone", ""),
                ticket.get("status", "Chờ xử lý"),
            ]
        )
        return {"synced": True, "mode": "google_sheets", "detail": "Đã ghi tab CanHoTro"}
    except Exception as exc:
        return {"synced": False, "mode": "local_fallback", "detail": f"Lỗi Google Sheet: {exc}"}
