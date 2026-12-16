"""Đồng bộ song song Đơn hàng và Cần hỗ trợ ra Google Sheets (nếu đã cấu hình)."""

from __future__ import annotations

import json
import logging
from typing import Any

from app.config import settings

logger = logging.getLogger(__name__)


def get_service_account_email() -> str:
    """Đọc client_email từ credentials.json một cách an toàn (trả rỗng nếu thiếu/hỏng)."""
    path = settings.gsheet_creds_path
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return ""
    if not isinstance(data, dict):
        return ""
    return str(data.get("client_email") or "").strip()


def test_gsheet_connection() -> dict[str, Any]:
    """Kiểm tra kết nối thật tới Google Sheet và trả thông điệp chẩn đoán rõ ràng."""
    if not settings.gsheet_id:
        return {
            "ok": False,
            "service_email": get_service_account_email(),
            "message": "Chưa điền GSHEET_ID (ID giữa /d/ và /edit trong link Google Sheet).",
        }
    if not settings.gsheet_creds_path.exists():
        return {
            "ok": False,
            "service_email": "",
            "message": (
                f"Chưa tìm thấy tệp khóa {settings.gsheet_creds_path.name} trong thư mục dự án. "
                "Hãy tải JSON Service Account từ Google Cloud và đặt đúng tên tệp."
            ),
        }
    service_email = get_service_account_email()
    if not service_email:
        return {
            "ok": False,
            "service_email": "",
            "message": f"Tệp {settings.gsheet_creds_path.name} không hợp lệ hoặc thiếu trường client_email.",
        }
    try:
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
        tabs = [w.title for w in spreadsheet.worksheets()]
        return {
            "ok": True,
            "title": spreadsheet.title,
            "tabs": tabs,
            "service_email": service_email,
            "message": (
                f"Kết nối Google Sheets thành công: {spreadsheet.title} "
                f"(tab hiện có: {', '.join(tabs) or 'trống'}; ghi tự động vào DonHang / CanHoTro)."
            ),
        }
    except Exception as exc:
        logger.warning("Google Sheets connection test failed: %s", exc)
        hay = f"{type(exc).__name__} {exc}".lower()
        if (
            isinstance(exc, PermissionError)
            or "403" in hay
            or "permission" in hay
            or "not found" in hay
            or "spreadsheetnotfound" in hay
        ):
            return {
                "ok": False,
                "service_email": service_email,
                "message": (
                    f"Google Sheet chưa được chia sẻ quyền cho {service_email}. "
                    "Hãy mở Google Sheet -> Chia sẻ (Share) -> thêm email này với quyền "
                    "Editor (Người chỉnh sửa), và kiểm tra lại GSHEET_ID."
                ),
            }
        return {
            "ok": False,
            "service_email": service_email,
            "message": f"Lỗi kết nối Google Sheets: {exc}",
        }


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
        logger.warning("Google Sheets sync failed (%s): %s", "DonHang", exc)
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
        logger.warning("Google Sheets sync failed (%s): %s", "CanHoTro", exc)
        return {"synced": False, "mode": "local_fallback", "detail": f"Lỗi Google Sheet: {exc}"}
