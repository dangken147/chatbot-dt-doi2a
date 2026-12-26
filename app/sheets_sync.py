"""Đồng bộ song song Đơn hàng và Cần hỗ trợ ra Google Sheets (nếu đã cấu hình)."""

from __future__ import annotations

import json
import logging
import threading
import time
from typing import Any

from app.config import settings

logger = logging.getLogger(__name__)

ORDER_HEADERS = [
    "Mã đơn",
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
SUPPORT_HEADERS = [
    "Mã hỗ trợ",
    "Thời gian",
    "User ID",
    "Lý do",
    "Tin nhắn gốc",
    "SĐT",
    "Trạng thái",
]

_CACHE_LOCK = threading.Lock()
_CACHE_TTL_SEC = 300.0
_client_cache: dict[str, Any] = {}
_last_sync_error: str = ""

_SCOPES = [
    "https://www.googleapis.com/auth/spreadsheets",
    "https://www.googleapis.com/auth/drive",
]


def clear_gsheet_cache() -> None:
    """Xóa cache client/spreadsheet để lần gọi sau xác thực lại từ đầu."""
    with _CACHE_LOCK:
        _client_cache.clear()


def get_last_sheet_sync_error() -> str:
    """Trả thông điệp lỗi đồng bộ Google Sheets gần nhất (rỗng nếu chưa có lỗi)."""
    return _last_sync_error


def _record_sync_error(detail: str) -> None:
    global _last_sync_error
    _last_sync_error = str(detail or "")


def _clear_sync_error() -> None:
    global _last_sync_error
    _last_sync_error = ""


def _is_transient_error(exc: Exception) -> bool:
    """Chỉ lỗi tạm thời (quota/5xx/timeout/mạng) mới đáng thử lại."""
    hay = f"{type(exc).__name__} {exc}".lower()
    if isinstance(exc, PermissionError):
        return False
    if any(
        tok in hay
        for tok in ("403", "404", "permission", "spreadsheetnotfound", "invalid_grant")
    ):
        return False
    if isinstance(exc, (TimeoutError, ConnectionError)):
        return True
    return any(
        tok in hay
        for tok in (
            "429",
            "500",
            "502",
            "503",
            "504",
            "quota",
            "rate limit",
            "timeout",
            "timed out",
            "connection",
            "temporarily",
            "unavailable",
        )
    )


def _run_with_retry(
    fn,
    *,
    retries: int = 2,
    backoff: tuple[float, ...] = (1.0, 2.0),
):
    """Chạy fn; lỗi tạm thời thì xóa cache + backoff rồi thử lại, lỗi vĩnh viễn raise ngay."""
    attempt = 0
    while True:
        try:
            return fn()
        except Exception as exc:
            clear_gsheet_cache()
            if attempt < retries and _is_transient_error(exc):
                time.sleep(backoff[min(attempt, len(backoff) - 1)])
                attempt += 1
                continue
            raise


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
    """Kiểm tra kết nối thật tới Google Sheet và trả thông điệp chẩn đoán rõ ràng.

    Luôn xác thực mới (không đọc `_client_cache`) để phản ánh đúng tệp khóa/quyền hiện tại.
    """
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

        creds = Credentials.from_service_account_file(
            str(settings.gsheet_creds_path), scopes=_SCOPES
        )
        client = gspread.authorize(creds)
        spreadsheet = client.open_by_key(settings.gsheet_id)
        tabs = [w.title for w in spreadsheet.worksheets()]
        _clear_sync_error()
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


def _get_spreadsheet():
    """Trả spreadsheet đã mở, cache theo (gsheet_id, creds path, mtime) + TTL 300s."""
    import gspread
    from google.oauth2.service_account import Credentials

    path = settings.gsheet_creds_path
    try:
        creds_mtime_ns = path.stat().st_mtime_ns
    except OSError:
        creds_mtime_ns = 0
    key = (settings.gsheet_id, str(path), creds_mtime_ns)

    now = time.monotonic()
    with _CACHE_LOCK:
        cached = _client_cache.get("spreadsheet")
        if (
            cached
            and cached.get("key") == key
            and now - float(cached.get("ts") or 0.0) < _CACHE_TTL_SEC
        ):
            return cached["value"]

    creds = Credentials.from_service_account_file(str(path), scopes=_SCOPES)
    client = gspread.authorize(creds)
    spreadsheet = client.open_by_key(settings.gsheet_id)
    with _CACHE_LOCK:
        _client_cache["spreadsheet"] = {
            "key": key,
            "ts": time.monotonic(),
            "value": spreadsheet,
        }
    return spreadsheet


def _get_worksheet(tab_name: str, headers: list[str]) -> tuple[Any, bool]:
    """Mở tab; trả (worksheet, has_id_col).

    Tab mới/rỗng được ghi header mới (có cột Mã định danh). Tab cũ bắt đầu bằng
    "Thời gian" được giữ nguyên 9/6 cột để không lệch dữ liệu.
    """
    import gspread

    spreadsheet = _get_spreadsheet()
    try:
        ws = spreadsheet.worksheet(tab_name)
    except gspread.WorksheetNotFound:
        ws = spreadsheet.add_worksheet(title=tab_name, rows=1000, cols=len(headers))
        ws.append_row(headers, value_input_option="RAW")
        return ws, True

    first_row = ws.row_values(1)
    if not first_row:
        ws.append_row(headers, value_input_option="RAW")
        return ws, True
    if str(first_row[0]).strip().lower() == str(headers[0]).strip().lower():
        return ws, True
    return ws, False


def _format_order_row(order: dict[str, Any], include_id: bool) -> list[Any]:
    row: list[Any] = []
    if include_id:
        row.append(f"#{order.get('id', '')}")
    row.extend(
        [
            str(order.get("created_at") or ""),
            str(order["customer_name"]),
            str(order["phone"]),
            str(order["address"]),
            str(order["product_sku"]),
            str(order["product_name"]),
            int(order["quantity"]),
            int(order["total_price"]),
            str(order.get("status") or "Mới"),
        ]
    )
    return row


def _format_support_row(ticket: dict[str, Any], include_id: bool) -> list[Any]:
    row: list[Any] = []
    if include_id:
        row.append(f"#{ticket.get('id', '')}")
    row.extend(
        [
            str(ticket.get("created_at") or ""),
            str(ticket.get("user_id") or ""),
            str(ticket["reason"]),
            str(ticket["original_message"]),
            str(ticket.get("phone") or ""),
            str(ticket.get("status") or "Chờ xử lý"),
        ]
    )
    return row


def sync_order_to_sheet(order: dict[str, Any]) -> dict[str, Any]:
    """Ghi 1 dòng đơn hàng mới vào tab DonHang (RAW, chống trùng theo Mã đơn)."""
    if not settings.has_gsheet_config:
        return {"synced": False, "mode": "local_only", "detail": "Chưa cấu hình GSHEET_ID/credentials.json"}
    try:
        def _do() -> dict[str, Any]:
            ws, has_id_col = _get_worksheet("DonHang", ORDER_HEADERS)
            row_id = f"#{order.get('id', '')}"
            if has_id_col and row_id in ws.col_values(1):
                return {
                    "synced": True,
                    "mode": "google_sheets",
                    "detail": f"Đã tồn tại trên tab DonHang ({row_id})",
                }
            ws.append_row(_format_order_row(order, has_id_col), value_input_option="RAW")
            return {"synced": True, "mode": "google_sheets", "detail": "Đã ghi tab DonHang"}

        result = _run_with_retry(_do)
        _clear_sync_error()
        return result
    except Exception as exc:
        _record_sync_error(str(exc))
        logger.warning("Google Sheets sync failed (%s): %s", "DonHang", exc)
        return {"synced": False, "mode": "local_fallback", "detail": f"Lỗi Google Sheet: {exc}"}


def sync_support_to_sheet(ticket: dict[str, Any]) -> dict[str, Any]:
    """Ghi 1 dòng yêu cầu hỗ trợ vào tab CanHoTro (RAW, chống trùng theo Mã hỗ trợ)."""
    if not settings.has_gsheet_config:
        return {"synced": False, "mode": "local_only", "detail": "Chưa cấu hình GSHEET_ID/credentials.json"}
    try:
        def _do() -> dict[str, Any]:
            ws, has_id_col = _get_worksheet("CanHoTro", SUPPORT_HEADERS)
            row_id = f"#{ticket.get('id', '')}"
            if has_id_col:
                existing_ids = ws.col_values(1)
                if row_id in existing_ids:
                    row_num = existing_ids.index(row_id) + 1
                    values = _format_support_row(ticket, has_id_col)
                    ws.update(values=[values], range_name=f"A{row_num}", value_input_option="RAW")
                    return {
                        "synced": True,
                        "mode": "google_sheets",
                        "detail": f"Đã cập nhật tab CanHoTro ({row_id})",
                    }
            ws.append_row(_format_support_row(ticket, has_id_col), value_input_option="RAW")
            return {"synced": True, "mode": "google_sheets", "detail": "Đã ghi tab CanHoTro"}

        result = _run_with_retry(_do)
        _clear_sync_error()
        return result
    except Exception as exc:
        _record_sync_error(str(exc))
        logger.warning("Google Sheets sync failed (%s): %s", "CanHoTro", exc)
        return {"synced": False, "mode": "local_fallback", "detail": f"Lỗi Google Sheet: {exc}"}


def _col_index_to_a1(col_idx: int) -> str:
    """Chuyển chỉ số cột 1-based sang ký hiệu cột A1 (1->A, 27->AA)."""
    n = int(col_idx)
    out = ""
    while n > 0:
        n, rem = divmod(n - 1, 26)
        out = chr(65 + rem) + out
    return out or "A"


def _batch_sync(
    rows: list[dict[str, Any]],
    tab_name: str,
    headers: list[str],
    formatter,
    label: str,
    *,
    update_existing: bool = False,
) -> dict[str, Any]:
    if not settings.has_gsheet_config:
        return {
            "ok": False,
            "synced_ids": [],
            "skipped_ids": [],
            "detail": "Chưa cấu hình GSHEET_ID/credentials.json",
        }
    if not rows:
        return {
            "ok": True,
            "synced_ids": [],
            "skipped_ids": [],
            "detail": "Không có dữ liệu cần đồng bộ",
        }
    try:
        def _do() -> dict[str, Any]:
            ws, has_id_col = _get_worksheet(tab_name, headers)
            col1 = ws.col_values(1) if has_id_col else []
            existing_pos: dict[str, int] = {}
            for idx, val in enumerate(col1[1:], start=2):
                if val:
                    existing_pos.setdefault(val, idx)
            # Khử trùng trong cùng batch (giữ bản ghi mới nhất cho mỗi Mã #id)
            deduped_rows: list[dict[str, Any]] = []
            seen_batch_pos: dict[str, int] = {}
            for row in rows:
                row_id = f"#{row.get('id', '')}"
                if has_id_col and row_id in seen_batch_pos:
                    deduped_rows[seen_batch_pos[row_id]] = row
                else:
                    if has_id_col:
                        seen_batch_pos[row_id] = len(deduped_rows)
                    deduped_rows.append(row)
            synced_ids: list[int] = []
            skipped_ids: list[int] = []
            updated_count = 0
            new_rows: list[list[Any]] = []
            updates_payload: list[dict[str, Any]] = []
            for row in deduped_rows:
                row_id = f"#{row.get('id', '')}"
                if has_id_col and row_id in existing_pos:
                    if update_existing:
                        updates_payload.append(
                            {
                                "range": f"A{existing_pos[row_id]}",
                                "values": [formatter(row, has_id_col)],
                            }
                        )
                        synced_ids.append(row.get("id"))
                        updated_count += 1
                    else:
                        skipped_ids.append(row.get("id"))
                    continue
                synced_ids.append(row.get("id"))
                new_rows.append(formatter(row, has_id_col))
            if updates_payload:
                if hasattr(ws, "batch_update"):
                    ws.batch_update(updates_payload, value_input_option="RAW")
                else:
                    for item in updates_payload:
                        ws.update(values=item["values"], range_name=item["range"], value_input_option="RAW")
            if new_rows:
                ws.append_rows(new_rows, value_input_option="RAW")
            added_count = len(new_rows)
            detail = (
                f"Đã ghi {added_count} dòng mới, cập nhật {updated_count} dòng trên tab {tab_name}; "
                f"bỏ qua {len(skipped_ids)} dòng đã có"
            )
            return {
                "ok": True,
                "synced_ids": synced_ids,
                "skipped_ids": skipped_ids,
                "detail": detail,
            }

        result = _run_with_retry(_do)
        _clear_sync_error()
        return result
    except Exception as exc:
        _record_sync_error(str(exc))
        logger.warning("Google Sheets batch sync failed (%s): %s", label, exc)
        return {
            "ok": False,
            "synced_ids": [],
            "skipped_ids": [],
            "detail": f"Lỗi Google Sheet: {exc}",
        }


def sync_orders_batch(orders: list[dict[str, Any]]) -> dict[str, Any]:
    """Ghi nhiều đơn hàng trong 1 lần append_rows (RAW), bỏ qua Mã đơn đã có."""
    return _batch_sync(orders, "DonHang", ORDER_HEADERS, _format_order_row, "DonHang")


def sync_tickets_batch(tickets: list[dict[str, Any]]) -> dict[str, Any]:
    """Ghi mới hoặc cập nhật dòng Mã hỗ trợ đã có (RAW) để không mất SĐT khách bổ sung."""
    return _batch_sync(
        tickets,
        "CanHoTro",
        SUPPORT_HEADERS,
        _format_support_row,
        "CanHoTro",
        update_existing=True,
    )


def _update_status(
    row_id_value: Any,
    status: str,
    tab_name: str,
    headers: list[str],
    label: str,
) -> dict[str, Any]:
    if not settings.has_gsheet_config:
        return {"updated": False, "detail": "Chưa cấu hình Google Sheets"}
    try:
        def _do() -> dict[str, Any]:
            ws, has_id_col = _get_worksheet(tab_name, headers)
            if not has_id_col:
                return {"updated": False, "detail": "Tab cũ chưa có cột Mã định danh"}
            target = f"#{row_id_value}"
            col1 = ws.col_values(1)
            if target in col1:
                idx = col1.index(target) + 1
                cell_a1 = f"{_col_index_to_a1(len(headers))}{idx}"
                ws.update(values=[[status]], range_name=cell_a1, value_input_option="RAW")
                return {
                    "updated": True,
                    "row": idx,
                    "detail": "Đã cập nhật trạng thái trên Google Sheet",
                }
            return {
                "updated": False,
                "detail": f"Không tìm thấy {target} trên tab {tab_name}",
            }

        res = _run_with_retry(_do)
        _clear_sync_error()
        return res
    except Exception as exc:
        _record_sync_error(str(exc))
        logger.warning("Google Sheets status update failed (%s): %s", label, exc)
        return {"updated": False, "detail": f"Lỗi Google Sheet: {exc}"}


def update_order_status_in_sheet(order_id: int, status: str) -> dict[str, Any]:
    """Cập nhật 1 chiều cột Trạng thái của đơn trên tab DonHang."""
    return _update_status(order_id, status, "DonHang", ORDER_HEADERS, "DonHang")


def update_ticket_status_in_sheet(ticket_id: int, status: str) -> dict[str, Any]:
    """Cập nhật 1 chiều cột Trạng thái của ticket trên tab CanHoTro."""
    return _update_status(ticket_id, status, "CanHoTro", SUPPORT_HEADERS, "CanHoTro")
