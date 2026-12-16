# Google Sheets Sync Optimization Implementation Plan

> **For agentic workers:** Execute Phase 1 then Phase 2 strictly in order. Run each phase's verification command before advancing. Keep diffs minimal and localized to `app/sheets_sync.py`, `app/engine.py`, `app/main.py`, `static/index.html`, and `tests/test_sheets_sync_optimization.py`.

**Goal:** Eliminate customer reply latency on Google Sheets writes via FastAPI `BackgroundTasks`, cut API quota usage via cached `gspread` client + single-call batch `append_rows` + transient backoff retry, add backward-compatible `Mã đơn`/`Mã hỗ trợ` deduplication and 1-way Admin status sync, preserve phone leading `"0"` with `value_input_option="RAW"`, and show live pending sync count + last sync error in Admin UI.

**Architecture:** `app/sheets_sync.py` owns client caching, transient retry, `RAW` formatting, legacy vs ID-column detection, batch append, and status cell updates. `app/engine.py` schedules order/ticket sync through `BackgroundTasks` when provided (falling back to `asyncio.to_thread` when invoked directly without HTTP). `app/main.py` passes `BackgroundTasks`, serializes `POST /api/orders/sync-sheets` with `asyncio.Lock`, hooks status updates on `PATCH`, and exposes `unsynced_count` + `last_sheet_error`.

**Tech Stack:** Python 3.10+, FastAPI (`BackgroundTasks`), SQLite, `gspread` + `google-auth`, vanilla HTML/JS (`static/index.html`), `pytest`.

## Global Constraints
- Run tests via `python -m pytest` (bare `pytest` fails with `ModuleNotFoundError: No module named 'app'`).
- Exclude pre-existing live-workspace test with `-k "not test_00_real_workspace_stays_empty_shell"`.
- Keep `test_gsheet_connection()` in `app/sheets_sync.py` bypassing `_client_cache` (must always test fresh credentials & permissions; preserves `tests/test_sheets_sync.py:124-169`).
- In `app/engine.py`, background runners MUST invoke module-level `sync_order_to_sheet` and `sync_support_to_sheet` directly so `monkeypatch.setattr(engine_mod, "sync_order_to_sheet", ...)` in `tests/test_audit_cleanup_regressions.py:227` and `tests/test_sheets_sync.py:305` keeps working unchanged.
- In `app/main.py`, keep `_ORIG_SYNC_ORDER = sync_order_to_sheet` and `_ORIG_SYNC_SUPPORT = sync_support_to_sheet`; use `sync_orders_batch` / `sync_tickets_batch` when un-monkeypatched, and fall back to per-row `sync_order_to_sheet` / `sync_support_to_sheet` when monkeypatched (preserves `tests/test_sheets_sync.py:248-249`).
- Do NOT touch `app/order_flow.py`, `app/matcher.py`, `app/pronoun.py`, `app/database.py`, `static/graph.html`, `static/ai_map.html`, or `data/`.
- In `static/index.html`: never put `${esc(` inside `onclick|onchange|oninput|ontoggle`; keep `npx.cmd -y modern-web-guidance@latest legacy-scan static --json` at `0 findings`.

## Review Focus
1. **Cache invalidation on config/file change:** Changing `settings.gsheet_id`, modifying `credentials.json` (`mtime_ns`), TTL expiry (`300s`), or transport/auth error must invalidate `_client_cache` and re-authorize cleanly.
2. **Retry only transient errors:** Retry `429` / `500` / `502` / `503` / `504` / timeout / connection errors up to `2` times (`backoff=(1.0, 2.0)`). Fail fast on permanent errors (`403`, `404`, `PermissionError`, `SpreadsheetNotFound`) in `1` attempt with zero sleep.
3. **`RAW` input preserves phone leading `"0"` & blocks formula injection while keeping numeric totals:** Always pass `value_input_option="RAW"`; keep `phone`/`customer_name`/`address` as `str` and `quantity`/`total_price` as `int`.
4. **Legacy 9-col / 6-col sheet compatibility vs new ID-column tabs:** Inspect Row 1 (`ws.row_values(1)`): empty/new tab writes `ORDER_HEADERS` (10 cols with `"Mã đơn"`) / `SUPPORT_HEADERS` (7 cols with `"Mã hỗ trợ"`); existing tab starting with `"Thời gian"` keeps 9-col / 6-col row shape without shifting columns.
5. **`withButtonBusy` text-restore race on `#btnSyncSheets`:** In `static/index.html`, run `loadOrdersAndSupport()` AFTER `withButtonBusy(btn, ...)` resolves so `withButtonBusy`'s `finally` block never overwrites the freshly updated pending count label on `#btnSyncSheets`.

---

## Phase 1: Core Sheets Engine, Background Scheduling & FastAPI Endpoints

### Task 1: Add Cache, Retry, `RAW` Batch Sync, Deduplication & Status Update in `app/sheets_sync.py`

**Files:**
- Modify: `app/sheets_sync.py:1-178`

**Interfaces:**
- Produces in `app/sheets_sync.py`:
  - `ORDER_HEADERS: list[str]` (10 cols starting with `"Mã đơn"`)
  - `SUPPORT_HEADERS: list[str]` (7 cols starting with `"Mã hỗ trợ"`)
  - `clear_gsheet_cache() -> None`
  - `get_last_sheet_sync_error() -> str`
  - `sync_order_to_sheet(order: dict[str, Any]) -> dict[str, Any]` (unchanged signature/return shape)
  - `sync_support_to_sheet(ticket: dict[str, Any]) -> dict[str, Any]` (unchanged signature/return shape)
  - `sync_orders_batch(orders: list[dict[str, Any]]) -> dict[str, Any]` (`{"ok": bool, "synced_ids": list[int], "skipped_ids": list[int], "detail": str}`)
  - `sync_tickets_batch(tickets: list[dict[str, Any]]) -> dict[str, Any]` (`{"ok": bool, "synced_ids": list[int], "skipped_ids": list[int], "detail": str}`)
  - `update_order_status_in_sheet(order_id: int, status: str) -> dict[str, Any]`
  - `update_ticket_status_in_sheet(ticket_id: int, status: str) -> dict[str, Any]`

- [ ] **Step 1: Add cache, telemetry, and transient retry helpers**
  - Add `threading`, `time` imports, `_CACHE_LOCK = threading.Lock()`, `_CACHE_TTL_SEC = 300.0`, `_client_cache: dict[str, Any] = {}`, `_last_sync_error: str = ""`.
  - Implement `clear_gsheet_cache()`, `get_last_sheet_sync_error()`, `_record_sync_error(detail: str)`, `_clear_sync_error()`.
  - Implement `_is_transient_error(exc: Exception) -> bool`:
    - Return `False` immediately for `PermissionError` or `"403"`, `"404"`, `"permission"`, `"spreadsheetnotfound"`, `"invalid_grant"` in `f"{type(exc).__name__} {exc}".lower()`.
    - Return `True` if any of `"429"`, `"500"`, `"502"`, `"503"`, `"504"`, `"quota"`, `"rate limit"`, `"timeout"`, `"timed out"`, `"connection"`, `"temporarily"`, `"unavailable"` appears (or `isinstance(exc, (TimeoutError, ConnectionError))`).
  - Implement `_run_with_retry(fn, *, retries: int = 2, backoff: tuple[float, ...] = (1.0, 2.0))`:
    - Calls `fn()`; on exception, always `clear_gsheet_cache()`; if `attempt < retries` and `_is_transient_error(exc)`, sleeps `backoff[min(attempt, len(backoff) - 1)]` (use `time.sleep`) and retries; otherwise re-raises.
  - Implement `_get_spreadsheet()`:
    - Computes key `(settings.gsheet_id, str(settings.gsheet_creds_path), creds_mtime_ns)` under `_CACHE_LOCK`.
    - Returns cached `spreadsheet` if key matches and `time.monotonic() - ts < _CACHE_TTL_SEC`; otherwise loads `Credentials.from_service_account_file`, authorizes `gspread`, calls `open_by_key(settings.gsheet_id)`, caches, and returns it.
  - Keep `test_gsheet_connection()` authorizing fresh (not reading `_client_cache`); on success clear `_last_sync_error`.

- [ ] **Step 2: Schema-aware `_get_worksheet()`, `RAW` single-row & batch sync, and 1-way status updates**
  - Define `ORDER_HEADERS` (10 cols: `["Mã đơn", "Thời gian", "Tên khách", "SĐT", "Địa chỉ", "Mã SKU", "Sản phẩm", "Số lượng", "Tổng tiền", "Trạng thái"]`) and `SUPPORT_HEADERS` (7 cols: `["Mã hỗ trợ", "Thời gian", "User ID", "Lý do", "Tin nhắn gốc", "SĐT", "Trạng thái"]`).
  - Update `_get_worksheet(tab_name: str, headers: list[str]) -> tuple[Any, bool]`:
    - Opens or creates worksheet via `_get_spreadsheet()`.
    - If newly created: `ws.append_row(headers, value_input_option="RAW")`, return `(ws, True)`.
    - Else inspect `first_row = ws.row_values(1)`:
      - If empty: `ws.append_row(headers, value_input_option="RAW")`, return `(ws, True)`.
      - If `first_row[0].strip().lower() == headers[0].strip().lower()`: return `(ws, True)`.
      - Else: return `(ws, False)` (legacy tab without ID col).
  - Add `_format_order_row(order, include_id: bool)` and `_format_support_row(ticket, include_id: bool)`:
    - Prepend `f"#{order.get('id', '')}"` / `f"#{ticket.get('id', '')}"` when `include_id=True`; keep `quantity` and `total_price` as `int` and all text/phone fields as `str`.
  - Update `sync_order_to_sheet(order)` and `sync_support_to_sheet(ticket)`:
    - Wrap in `_run_with_retry`. If `has_id_col` and `row_id` (`f"#{id}"`) already exists in `ws.col_values(1)`, skip duplicate append and return `{"synced": True, "mode": "google_sheets", "detail": "Đã tồn tại trên tab ..."}`.
    - Otherwise call `ws.append_row(row, value_input_option="RAW")`, clear `_last_sync_error`, and return `{"synced": True, ...}`.
    - On exception: `_record_sync_error(...)`, log warning, return `{"synced": False, "mode": "local_fallback", "detail": f"Lỗi Google Sheet: {exc}"}`.
  - Implement `sync_orders_batch(orders)` and `sync_tickets_batch(tickets)`:
    - If `not settings.has_gsheet_config`: return `{"ok": False, "synced_ids": [], "skipped_ids": [], "detail": "Chưa cấu hình GSHEET_ID/credentials.json"}`.
    - If input list is empty: return `{"ok": True, "synced_ids": [], "skipped_ids": [], "detail": "Không có dữ liệu cần đồng bộ"}`.
    - Inside `_run_with_retry`: open `(ws, has_id_col)`; if `has_id_col`, fetch `existing = set(ws.col_values(1))` once, split into `skipped_ids` (already in `existing`) and `to_append` (`new_ids`, `new_rows`); if `new_rows`, call `ws.append_rows(new_rows, value_input_option="RAW")` once; clear `_last_sync_error`; return `{"ok": True, "synced_ids": new_ids, "skipped_ids": skipped_ids, "detail": ...}`.
    - On exception: `_record_sync_error(...)`, log warning, return `{"ok": False, "synced_ids": [], "skipped_ids": [], "detail": f"Lỗi Google Sheet: {exc}"}`.
  - Implement `update_order_status_in_sheet(order_id: int, status: str)` and `update_ticket_status_in_sheet(ticket_id: int, status: str)`:
    - If `not settings.has_gsheet_config`: return `{"updated": False, "detail": "Chưa cấu hình Google Sheets"}`.
    - Open `(ws, has_id_col)` via `_run_with_retry`; if `not has_id_col`: return `{"updated": False, "detail": "Tab cũ chưa có cột Mã định danh"}`.
    - Search `col1 = ws.col_values(1)` for `f"#{order_id}"` / `f"#{ticket_id}"`; if found at 1-based index `idx`, call `ws.update_cell(idx, len(headers), status)` and return `{"updated": True, "row": idx, "detail": "Đã cập nhật trạng thái trên Google Sheet"}`.
    - If not found or exception: log warning (never raise), return `{"updated": False, "detail": ...}`.

---

### Task 2: Wire Background Sync in `app/engine.py` & Batch/Lock/Status Sync in `app/main.py`

**Files:**
- Modify: `app/engine.py:720-736`, `app/engine.py:800-820`, `app/engine.py:868-885`, `app/engine.py:1180-1200`, `app/engine.py:1540-1565` (verify exact line numbers before editing since recent commits shifted lines)
- Modify: `app/main.py:45-60`, `app/main.py:678-741`, `app/main.py:1439-1533`

**Interfaces:**
- Consumes: `sync_orders_batch`, `sync_tickets_batch`, `update_order_status_in_sheet`, `update_ticket_status_in_sheet`, `get_last_sheet_sync_error` from `app/sheets_sync.py`.
- Produces:
  - `ChatEngine.chat(..., background_tasks: Any = None)`
  - `GET /api/orders` adds `"unsynced_count": int` and `"last_sheet_error": str`
  - `GET /api/support` adds `"unsynced_count": int`
  - `PATCH /api/orders/{order_id}` and `PATCH /api/support/{ticket_id}` trigger background status sync to Sheets
  - `POST /api/orders/sync-sheets` serialized with `_sync_sheets_lock` and using batch append in production

- [ ] **Step 1: Add background sync helpers to `ChatEngine` in `app/engine.py`**
  - Add optional `background_tasks: Any = None` to `ChatEngine.chat(...)`.
  - Add `_run_order_sheet_sync(self, order_saved: dict[str, Any]) -> None`: calls module-level `sync_order_to_sheet(order_saved)`, calls `self.db.mark_order_synced(order_saved["id"])` on `synced=True`, else logs `logger.warning("Order #%s Google Sheet sync failed: %s", ...)`.
  - Add `_run_support_sheet_sync(self, ticket: dict[str, Any]) -> None`: calls module-level `sync_support_to_sheet(ticket)`, calls `self.db.mark_ticket_synced(ticket["id"])` on `synced=True`, else if `settings.has_gsheet_config` logs `logger.warning("Support ticket #%s Google Sheet sync failed: %s", ...)`.
  - Add `async def _schedule_sheet_sync(self, background_tasks: Any, fn, payload: dict[str, Any]) -> None`: if `background_tasks is not None`, `background_tasks.add_task(fn, payload)`; else `await asyncio.to_thread(fn, payload)`.
  - Replace all 4 inline `await asyncio.to_thread(sync_*_to_sheet, ...)` blocks in `app/engine.py` with `await self._schedule_sheet_sync(background_tasks, self._run_*_sheet_sync, ...)`.

- [ ] **Step 2: Wire `BackgroundTasks`, `_sync_sheets_lock`, batch backfill, status PATCH sync, and telemetry in `app/main.py`**
  - Import the new functions from `app.sheets_sync`; save `_ORIG_SYNC_ORDER = sync_order_to_sheet`, `_ORIG_SYNC_SUPPORT = sync_support_to_sheet`; define `_sync_sheets_lock = asyncio.Lock()`.
  - Add `background_tasks: BackgroundTasks` to `api_chat` and `api_chat_image`, passing `background_tasks=background_tasks` to `engine.chat(...)`.
  - In `api_orders`: return `{"total": len(items), "items": items, "unsynced_count": len(db.list_unsynced_orders()), "last_sheet_error": get_last_sheet_sync_error()}`.
  - In `api_support`: return `{"total": len(items), "items": items, "unsynced_count": len(db.list_unsynced_tickets())}`.
  - In `api_update_order` and `api_update_support`: add `background_tasks: BackgroundTasks`; when `ok` and `settings.has_gsheet_config`, call `background_tasks.add_task(update_order_status_in_sheet, order_id, body.status)` / `update_ticket_status_in_sheet(ticket_id, body.status)`.
  - In `api_sync_sheets`:
    - Wrap body inside `async with _sync_sheets_lock:`.
    - For `orders` (when `scope in {"all", "orders"}`):
      - `pending_orders = db.list_unsynced_orders()`
      - If `pending_orders` and `sync_order_to_sheet is _ORIG_SYNC_ORDER`: call `batch_res = await asyncio.to_thread(sync_orders_batch, pending_orders)`; if `batch_res.get("ok")`: mark each `oid` in `batch_res["synced_ids"] + batch_res["skipped_ids"]` via `db.mark_order_synced(oid)` and increment `synced_orders += len(batch_res["synced_ids"]) + len(batch_res["skipped_ids"])`; else `failed += len(pending_orders)` and append `batch_res.get("detail")` to `errors`.
      - Else: keep existing per-row loop calling `sync_order_to_sheet` (for monkeypatched unit tests).
    - Same pattern for `support` (`sync_support_to_sheet is _ORIG_SYNC_SUPPORT` -> `sync_tickets_batch`).

- [ ] **Step 3: Phase 1 Verification**
  Run:
  ```powershell
  python -m pytest tests/test_sheets_sync.py tests/test_audit_cleanup_regressions.py tests/test_security_hardening.py -v
  ```
  Expected: All PASS.

---

## Phase 2: Admin UI Pending Counter & Comprehensive Regression Tests

### Task 3: Add Pending Counter & Last Error Hint to `#sub-history-orders` in `static/index.html`

**Files:**
- Modify: `static/index.html:2374-2382`, `static/index.html:5380-5450` (verify exact line numbers before editing)

- [ ] **Step 1: Add `#sheetsLastErr` hint element & update `loadOrdersAndSupport()` + `syncPendingSheets()`**
  - Right below `<div class="card-head">...</div>` inside the Orders card (`L2376`), add `<div id="sheetsLastErr" class="hint" style="margin:-4px 0 10px; color:var(--danger);" hidden></div>`.
  - In `loadOrdersAndSupport()`:
    - Compute `pendingCount = Number(ord.unsynced_count ?? (ord.items || []).filter(o => !o.sheet_synced).length) + Number(sup.unsynced_count ?? (sup.items || []).filter(t => !t.sheet_synced).length)`.
    - Set `#btnSyncSheets` text: `pendingCount > 0 ? \`Đồng bộ Google Sheets (\${pendingCount})\` : "Đồng bộ Google Sheets"`.
    - Set `#sheetsLastErr`: if `ord.last_sheet_error`, set `el.textContent = "Lỗi đồng bộ gần nhất: " + ord.last_sheet_error; el.hidden = false;`; else `el.textContent = ""; el.hidden = true;`.
  - In `syncPendingSheets(btn = null)`:
    - Run ONLY the `POST /api/orders/sync-sheets` request inside `withButtonBusy(btn, ...)`, then AFTER `withButtonBusy` finishes, call `await loadOrdersAndSupport()` and `toast(res.message, res.ok ? "ok" : "warn")` so `withButtonBusy` never restores the stale pending count text!

---

### Task 4: Add `tests/test_sheets_sync_optimization.py`

**Files:**
- Create: `tests/test_sheets_sync_optimization.py`

- [ ] **Step 1: Write 6 focused regression tests covering all Review Focus items**
  1. `test_client_cache_reuses_client_and_invalidates_on_config_or_mtime_change`: call `sync_order_to_sheet` twice with same config -> `gspread.authorize` called once; change `gsheet_id` -> called twice; rewrite `credentials.json` (new mtime) -> called 3 times.
  2. `test_retry_backoff_retries_transient_429_and_fails_fast_on_403`: mock `time.sleep` (no real waiting); transient `RuntimeError("429 Quota exceeded")` once then OK -> succeeds in 2 attempts with 1 sleep; `PermissionError("403")` -> fails in 1 attempt with 0 sleeps.
  3. `test_batch_sync_uses_raw_preserves_leading_zero_and_deduplicates_by_id`: seed 2 unsynced orders (`#1` phone `"0123456789"`, `#2` phone `"0987654321"`), fake worksheet with `col_values(1) == ["Mã đơn", "#1"]`; verify `POST /api/orders/sync-sheets` calls `append_rows` once with `value_input_option="RAW"`, appends ONLY `#2` (with phone `"0987654321"` as `str`, `quantity`/`total_price` as `int`), and marks BOTH `#1` and `#2` as `sheet_synced == 1`.
  4. `test_legacy_9col_sheet_compatibility_without_id_column`: fake worksheet with `row_values(1) == ["Thời gian", "Tên khách", ...]`; verify `sync_order_to_sheet` appends a 9-element row starting with `created_at` (no `"#id"` shift).
  5. `test_admin_status_patch_updates_sheet_row_by_order_id`: seed order `#1` & ticket `#1`; mock worksheet `col_values(1)` containing `"#1"` at row 2; `PATCH /api/orders/1` with `{"status": "Đã xác nhận"}` and `PATCH /api/support/1` with `{"status": "Đã xong"}` call `update_cell(2, 10, "Đã xác nhận")` and `update_cell(2, 7, "Đã xong")`.
  6. `test_api_orders_and_ui_expose_unsynced_count_and_last_error`: verify `GET /api/orders` returns `unsynced_count` and `last_sheet_error`; verify `static/index.html` contains `sheetsLastErr`, `unsynced_count`, `last_sheet_error`, and zero inline `${esc(` XSS patterns.

- [ ] **Step 2: Phase 2 & Final Verification**
  Run:
  ```powershell
  python -m pytest tests/test_sheets_sync.py tests/test_sheets_sync_optimization.py tests/test_audit_cleanup_regressions.py -v
  npx.cmd -y modern-web-guidance@latest legacy-scan static --json
  python -m pytest -q -k "not test_00_real_workspace_stays_empty_shell"
  ```
  Also run `node --check` on the inline `<script>` extracted from `static/index.html`.
  Expected: All targeted & full tests PASS (`0 findings` on `legacy-scan`, `node --check` exit `0`). Report `git diff --stat` and test output.
