# Google Sheets Sync Flow Hardening & Diagnostics Implementation Plan

> **For agentic workers:** Execute Phase 1 then Phase 2 strictly in order. Run each phase's verification command before advancing.

**Goal:** Fix the false-green Google Sheets status in Admin UI, add truthful `credentials.json` diagnostics and live connection testing, log silent sync failures, and provide chronological one-click backfill syncing for unsynced orders and support tickets.

**Architecture:** Keep `app/sheets_sync.py` as the single Google Sheets integration boundary (`gspread` + Service Account JSON), expose safe non-secret credential metadata (`GSHEET_CREDS_EXISTS`, `GSHEET_SERVICE_EMAIL`) from `app/config.py`, add two admin endpoints in `app/main.py` (`POST /api/settings/test-gsheet` and `POST /api/orders/sync-sheets`), and wire truthful status badges, test button, and backfill controls into `static/index.html`.

**Tech Stack:** Python 3.10+, FastAPI, SQLite (`app/database.py`), `gspread` + `google-auth`, vanilla HTML/CSS/JS (`static/index.html`), `pytest`.

## Global Constraints
- Run tests with `python -m pytest` (bare `pytest` fails with `ModuleNotFoundError: No module named 'app'`).
- Baseline: `python -m pytest -q -k "not test_00_real_workspace_stays_empty_shell"` passes `124` tests (`test_00_real_workspace_stays_empty_shell` is a pre-existing failure due to live `data/bot_identity.json`).
- Keep `Settings.has_gsheet_config` as a `@property` on `Settings` and keep `sync_order_to_sheet` imported in `app/engine.py` (monkeypatched by `tests/test_audit_cleanup_regressions.py:226-227`).
- Keep `GSHEET_CREDS_PATH` relative-path & workspace-boundary validation intact in `app/config.py:379-386`.
- Never return `private_key` or raw `credentials.json` contents in any API response or log; only expose `client_email` (string).
- In `static/index.html`: never put `${esc(` inside inline `onclick|onchange|oninput|ontoggle` attributes; keep `npx.cmd -y modern-web-guidance@latest legacy-scan static --json` at `0 findings`; preserve all existing DOM IDs (`setGsheetId`, `ordersTbody`, `supportTbody`, `apiDrawerTestBtn`, `apiConfigDrawer`, `connTestResult`).
- Do NOT modify `app/matcher.py`, `app/order_flow.py`, `static/graph.html`, `static/ai_map.html`, or other plans in `docs/superpowers/plans/`.
- Keep all user-facing UI/API Vietnamese copy verbatim as specified.

## Review Focus
1. **Pasted full Sheet URL in `GSHEET_ID`:** Pasting `https://docs.google.com/spreadsheets/d/<ID>/edit?gid=123` must normalize to bare `<ID>` in both `save_env_settings()` and `Settings.reload()`, while bare `<ID>` stays unchanged.
2. **Corrupt or unreadable `credentials.json`:** `get_service_account_email()` and `Settings.to_public_dict()` must never crash on malformed JSON or missing `client_email` (return `""`), and `test_gsheet_connection()` must return `{ok: False, message: ...}` cleanly.
3. **Sheet not shared with Service Account (`403` / `PermissionError` / `SpreadsheetNotFound`):** `test_gsheet_connection()` must surface an actionable Vietnamese message naming `service_email` and instructing to share the Sheet with **Editor** permission.
4. **Partial backfill failure:** If syncing order `#1` succeeds and order `#2` fails, `POST /api/orders/sync-sheets` must mark `#1` as `sheet_synced = 1`, leave `#2` as `sheet_synced = 0`, and report accurate `synced_orders`, `failed`, and error `detail` without aborting the response with HTTP 500.
5. **False-green Admin Hub card:** When `GSHEET_ID` is set but `credentials.json` is missing (`GSHEET_CONFIGURED === false`), `static/index.html` must render warning tone (`warn`, `"Thiếu credentials.json"`), NEVER green `"Sheets đã nối"`.

---

## Phase 1: Backend Diagnostics, Logging & Backfill Sync API

### Task 1: Config normalization, Sheet connection test, and chronological unsynced queries

**Files:**
- Modify: `app/config.py:180-184`, `app/config.py:309-314`, `app/config.py:374-390`
- Modify: `app/sheets_sync.py:1-86`
- Modify: `app/database.py:815-862`

**Interfaces:**
- Produces in `app/config.py`:
  - `normalize_gsheet_id(raw: str) -> str`: extracts `<ID>` from `/spreadsheets/d/<ID>` URLs or returns trimmed input.
  - `Settings.to_public_dict()` adds `"GSHEET_CREDS_EXISTS": bool` and `"GSHEET_SERVICE_EMAIL": str`.
- Produces in `app/sheets_sync.py`:
  - `get_service_account_email() -> str`
  - `test_gsheet_connection() -> dict[str, Any]` returning `{"ok": bool, "message": str, ...}` (when `ok=True`, includes `title`, `tabs`, `service_email`; when `ok=False`, includes `service_email` if available).
- Produces in `app/database.py`:
  - `Database.list_unsynced_orders(self, limit: int = 200) -> list[dict[str, Any]]` (`WHERE sheet_synced = 0 ORDER BY id ASC LIMIT ?`)
  - `Database.list_unsynced_tickets(self, limit: int = 200) -> list[dict[str, Any]]` (`WHERE sheet_synced = 0 ORDER BY id ASC LIMIT ?`)

- [ ] **Step 1: Add `normalize_gsheet_id()` and safe credential metadata in `app/config.py`**
  - Define `normalize_gsheet_id(raw: str) -> str`: strip whitespace; if `re.search(r"/spreadsheets/d/([A-Za-z0-9_-]+)", s)` matches, return group(1); otherwise return `s`.
  - Apply `normalize_gsheet_id` in `Settings.reload()` for `self.gsheet_id` and in `save_env_settings()` when `k == "GSHEET_ID"`.
  - Add helper `_read_gsheet_service_email(path: Path) -> str` (reads JSON with `encoding="utf-8"`, returns `str(data.get("client_email") or "").strip()` only if dict, catches `(OSError, ValueError, TypeError)` and returns `""`).
  - In `Settings.to_public_dict()` (`L309-313`), add:
    - `"GSHEET_CREDS_EXISTS": self.gsheet_creds_path.exists()`
    - `"GSHEET_SERVICE_EMAIL": _read_gsheet_service_email(self.gsheet_creds_path)`

- [ ] **Step 2: Add logging, `get_service_account_email()`, and `test_gsheet_connection()` in `app/sheets_sync.py`**
  - Add `logger = logging.getLogger(__name__)`.
  - Add `get_service_account_email() -> str` reading `client_email` safely from `settings.gsheet_creds_path` (returns `""` if missing or invalid JSON).
  - Keep `_get_worksheet()`, `sync_order_to_sheet()`, and `sync_support_to_sheet()` signatures and return shapes unchanged; add `logger.warning("Google Sheets sync failed (%s): %s", tab, exc)` inside both `except Exception as exc:` blocks.
  - Add `test_gsheet_connection() -> dict[str, Any]`:
    1. If `not settings.gsheet_id`: return `{"ok": False, "service_email": get_service_account_email(), "message": "Chưa điền GSHEET_ID (ID giữa /d/ và /edit trong link Google Sheet)."}`.
    2. If `not settings.gsheet_creds_path.exists()`: return `{"ok": False, "service_email": "", "message": f"Chưa tìm thấy tệp khóa {settings.gsheet_creds_path.name} trong thư mục dự án. Hãy tải JSON Service Account từ Google Cloud và đặt đúng tên tệp."}`.
    3. Read `service_email = get_service_account_email()`. If `not service_email`: return `{"ok": False, "service_email": "", "message": f"Tệp {settings.gsheet_creds_path.name} không hợp lệ hoặc thiếu trường client_email."}`.
    4. Authorize via `gspread` + `Credentials.from_service_account_file` and call `spreadsheet = client.open_by_key(settings.gsheet_id)`, `tabs = [w.title for w in spreadsheet.worksheets()]`.
    5. Return `{"ok": True, "title": spreadsheet.title, "tabs": tabs, "service_email": service_email, "message": f"Kết nối Google Sheets thành công: {spreadsheet.title} (tab hiện có: {', '.join(tabs) or 'trống'}; ghi tự động vào DonHang / CanHoTro)."}`.
    6. On exception `exc`: log warning; if `"403"` / `"permission"` / `"not found"` / `PermissionError` / `SpreadsheetNotFound` appears in `type(exc).__name__` or `str(exc).lower()`, return actionable message telling user to Share the Sheet with `service_email` as **Editor** (Người chỉnh sửa) and verify `GSHEET_ID`; otherwise return `{"ok": False, "service_email": service_email, "message": f"Lỗi kết nối Google Sheets: {exc}"}`.

- [ ] **Step 3: Add `list_unsynced_orders()` and `list_unsynced_tickets()` in `app/database.py`**
  - Place right beside `mark_order_synced()` (`L818`) and `mark_ticket_synced()` (`L858`).
  - Query `SELECT * FROM orders WHERE sheet_synced = 0 ORDER BY id ASC LIMIT ?` and `SELECT * FROM support_tickets WHERE sheet_synced = 0 ORDER BY id ASC LIMIT ?`, returning `[dict(r) for r in rows]`.

---

### Task 2: Engine failure logging & FastAPI endpoints for Test + Backfill Sync

**Files:**
- Modify: `app/engine.py:1-25`, `app/engine.py:800-807`, `app/engine.py:868-873`, `app/engine.py:1170-1174`, `app/engine.py:1527-1531`
- Modify: `app/main.py:25-40`, `app/main.py:1290-1318`, `app/main.py:1450-1472`

**Interfaces:**
- Consumes: `test_gsheet_connection`, `sync_order_to_sheet`, `sync_support_to_sheet` from `app/sheets_sync.py`; `list_unsynced_orders`, `list_unsynced_tickets`, `mark_order_synced`, `mark_ticket_synced` from `app/database.py`.
- Produces in `app/main.py`:
  - `POST /api/settings/test-gsheet` -> `dict[str, Any]` (`{"ok": bool, "message": str, ...}`)
  - `POST /api/orders/sync-sheets?scope=all|orders|support` -> `dict[str, Any]` (`{"ok": bool, "synced_orders": int, "synced_tickets": int, "failed": int, "errors": list[str], "message": str}`)

- [ ] **Step 1: Add warning logs on sync failure in `app/engine.py`**
  - Import `logging` and define `logger = logging.getLogger(__name__)`.
  - After `sheet_res = await asyncio.to_thread(sync_order_to_sheet, order_saved)` (`L869`): if `sheet_res.get("synced")` mark synced as today; `else: logger.warning("Order #%s Google Sheet sync failed: %s", order_saved.get("id"), sheet_res.get("detail"))`.
  - At the 3 `sync_support_to_sheet` call sites (`L802`, `L1170`, `L1527`): only warn when `not sheet_res.get("synced") and settings.has_gsheet_config` so unconfigured local runs stay quiet.

- [ ] **Step 2: Add `POST /api/settings/test-gsheet` in `app/main.py`**
  - Import `sync_order_to_sheet`, `sync_support_to_sheet`, `test_gsheet_connection` from `app.sheets_sync`.
  - Add `@app.post("/api/settings/test-gsheet")` right after `api_test_zalo`: `return await asyncio.to_thread(test_gsheet_connection)`.

- [ ] **Step 3: Add `POST /api/orders/sync-sheets` in `app/main.py`**
  - Add `@app.post("/api/orders/sync-sheets")` right after `api_update_support` (`L1466`), accepting `scope: str = "all"`.
  - Validate `scope in {"all", "orders", "support"}` (raise `HTTPException(400, ...)` otherwise).
  - If `not settings.has_gsheet_config`:
    - Return `{"ok": False, "synced_orders": 0, "synced_tickets": 0, "failed": 0, "errors": [], "message": "Chưa đủ cấu hình Google Sheets (cần GSHEET_ID và tệp credentials.json)."}`.
  - Otherwise iterate `db.list_unsynced_orders()` (when `scope in {"all", "orders"}`) and `db.list_unsynced_tickets()` (when `scope in {"all", "support"}`):
    - Call `await asyncio.to_thread(sync_order_to_sheet, row)` / `sync_support_to_sheet`.
    - On `res.get("synced")`: call `db.mark_order_synced(row["id"])` / `db.mark_ticket_synced(row["id"])`, increment counter.
    - Else: increment `failed`, append `f"Đơn #{row['id']}: {res.get('detail', 'Lỗi')}"` (or `Hỗ trợ #{row['id']}: ...`) to `errors` (cap at 5).
  - Build clear Vietnamese summary `message`:
    - If `synced_orders == 0 and synced_tickets == 0 and failed == 0`: `"Tất cả đơn hàng và yêu cầu hỗ trợ đã đồng bộ Google Sheets."` (`ok: True`).
    - If `failed == 0`: `f"Đã đồng bộ {synced_orders} đơn hàng và {synced_tickets} yêu cầu hỗ trợ lên Google Sheets."` (`ok: True`).
    - If `failed > 0`: `f"Đã đồng bộ {synced_orders} đơn, {synced_tickets} hỗ trợ; lỗi {failed} mục: {errors[0]}"` (`ok: False`).

- [ ] **Step 4: Phase 1 Verification**
  - Run: `python -m pytest tests/test_audit_cleanup_regressions.py tests/test_security_hardening.py -v`
  - Expected: All PASS.

---

## Phase 2: Admin UI Fixes & Automated Regression Tests

### Task 3: Fix false-green Sheets status, wire Test & Backfill controls in `static/index.html`

**Files:**
- Modify: `static/index.html:2374-2413`
- Modify: `static/index.html:4515-4562`
- Modify: `static/index.html:4662-4676`
- Modify: `static/index.html:4715-4723`
- Modify: `static/index.html:4868-4895`
- Modify: `static/index.html:5359-5425`

**Interfaces:**
- Consumes: `GSHEET_CONFIGURED`, `GSHEET_CREDS_EXISTS`, `GSHEET_CREDS_PATH`, `GSHEET_SERVICE_EMAIL` from `GET /api/settings`; `POST /api/settings/test-gsheet`; `POST /api/orders/sync-sheets`.
- Produces in `static/index.html`:
  - `testGsheetConn()` wired to Hub card `storage`, `testFromApiDrawer()`, and `testAllConns()`.
  - `syncPendingSheets(btn)` wired to `#btnSyncSheets` button in `#sub-history-orders`.

- [ ] **Step 1: Fix Hub card `storage` truthful status & enable Quick Test (`L4517`, `L4555-4561`)**
  - Replace `const sheetOk = Boolean(s.GSHEET_CONFIGURED || s.GSHEET_ID);` with:
    - `const sheetReady = Boolean(s.GSHEET_CONFIGURED);`
    - `const sheetPartial = Boolean(s.GSHEET_ID && !sheetReady);`
  - Update the `storage` card in `renderApiHub()`:
    - `tone: sheetReady ? "ok" : (sheetPartial ? "warn" : "muted")`
    - `badge: sheetReady ? "Sheets sẵn sàng" : (sheetPartial ? "Thiếu credentials.json" : "Chưa nối Sheets")`
    - `lines`:
      1. `Auto-Compact: sau ${s.COMPACT_AFTER_MESSAGES ?? 6} tin (giữ ${s.COMPACT_KEEP_RECENT ?? 4})`
      2. `Sheet ID: ${s.GSHEET_ID ? s.GSHEET_ID : "Chưa đặt"}`
      3. `Khóa JSON: ${s.GSHEET_CREDS_EXISTS ? (s.GSHEET_SERVICE_EMAIL || s.GSHEET_CREDS_PATH || "credentials.json") : "Thiếu " + (s.GSHEET_CREDS_PATH || "credentials.json")}`
    - `testFn: "testGsheetConn()"`

- [ ] **Step 2: Update `storage` Drawer & `testGsheetConn()` (`L4662-4674`, `L4715-4722`, `L4869-4890`)**
  - In `openApiDrawer("storage")`:
    - Set `testKey = "storage"` (so `#apiDrawerTestBtn` is visible).
    - Below `_textInputHtml("GSHEET_ID", "setGsheetId", "Spreadsheet ID", "ID giữa /d/ và /edit (có thể dán nguyên link)")`, render a read-only `.hint` status block showing:
      - Whether `s.GSHEET_CREDS_PATH || "credentials.json"` exists (`s.GSHEET_CREDS_EXISTS`).
      - If present with `s.GSHEET_SERVICE_EMAIL`: show email (`esc(s.GSHEET_SERVICE_EMAIL)`) and remind to Share Sheet with Editor permission; note auto-created tabs `DonHang` and `CanHoTro`.
      - If missing: tell user to place Google Cloud Service Account JSON at `esc(s.GSHEET_CREDS_PATH || "credentials.json")` in the project root, then Share the Sheet with its `client_email` (Editor).
  - In `testFromApiDrawer()`: add `else if (key === "storage") await testGsheetConn();`.
  - Add `async function testGsheetConn()` matching `testZaloConn()` pattern, posting to `/api/settings/test-gsheet` and calling `_setConnTestResult("storage", res)`.
  - Include `testGsheetConn()` inside `testAllConns()`.

- [ ] **Step 3: Add Sheet sync badges & backfill button in `#sub-history-orders` (`L2374-2413`, `L5359-5425`)**
  - Wrap `<h2>Đơn hàng</h2>` (`L2376`) in `<div class="card-head"><div><h2>Đơn hàng</h2><div class="hint" style="margin:2px 0 0;">Đơn mới tự đẩy lên tab DonHang nếu Google Sheets đã sẵn sàng.</div></div><button type="button" class="btn btn-sm" id="btnSyncSheets" onclick="syncPendingSheets(this)">Đồng bộ Google Sheets</button></div>`.
  - In `loadOrdersAndSupport()`:
    - In `#ordersTbody` status `<td>`, append `<div style="margin-top:4px;"><span class="badge ${o.sheet_synced ? "badge-ok" : "badge-muted"}">${o.sheet_synced ? "Đã lên Sheet" : "Chưa lên Sheet"}</span></div>` (keeps 7 columns & `colspan="7"` unchanged).
    - In `#supportTbody` status `<td>`, append `<div style="margin-top:4px;"><span class="badge ${t.sheet_synced ? "badge-ok" : "badge-muted"}">${t.sheet_synced ? "Đã lên Sheet" : "Chưa lên Sheet"}</span></div>` (keeps 6 columns & `colspan="6"` unchanged).
  - Add `async function syncPendingSheets(btn = null)` using `withButtonBusy(btn, async () => { ... })`:
    - Calls `POST /api/orders/sync-sheets`, reloads `loadOrdersAndSupport()`, and displays `res.message` via `toast(...)`.

---

### Task 4: Automated regression test suite (`tests/test_sheets_sync.py`)

**Files:**
- Create: `tests/test_sheets_sync.py`

- [ ] **Step 1: Write unit, API, engine, and UI regression tests in `tests/test_sheets_sync.py`**
  Cover every Review Focus item with `monkeypatch` + `tmp_path` + `TestClient(main_mod.app)` (no live network calls):
  1. `test_normalize_gsheet_id_extracts_from_full_url_and_preserves_bare_id`
  2. `test_public_settings_exposes_creds_status_and_email_never_private_key` (verify valid JSON -> `GSHEET_CREDS_EXISTS=True`, `GSHEET_SERVICE_EMAIL="bot@proj.iam.gserviceaccount.com"`, `"PRIVATE KEY"` not in serialized dict; malformed JSON -> `GSHEET_SERVICE_EMAIL=""` without raising).
  3. `test_gsheet_connection_reports_missing_id_missing_creds_permission_error_and_success` (verify `test_gsheet_connection()` and `POST /api/settings/test-gsheet` for all 4 branches, including 403 error mentioning `service_email`).
  4. `test_sync_sheets_endpoint_backfills_chronologically_and_handles_partial_failure` (seed 2 unsynced orders + 1 unsynced ticket in temp DB; verify unconfigured returns `ok=False`; then enable config and mock order `#1` + ticket `#1` succeeding while order `#2` fails -> assert chronological call order, `#1` marked `sheet_synced=1`, `#2` stays `sheet_synced=0`, response `ok=False`, `synced_orders=1`, `synced_tickets=1`, `failed=1`, and `errors` non-empty).
  5. `test_engine_logs_warning_when_order_sheet_sync_fails` (using `caplog` at `WARNING` level, confirm failed `sync_order_to_sheet` emits a warning log instead of failing silently).
  6. `test_index_html_sheets_ui_truthful_status_and_controls`:
     - Assert `"s.GSHEET_CONFIGURED || s.GSHEET_ID"` is NOT in `static/index.html`.
     - Assert `"testGsheetConn"`, `"btnSyncSheets"`, `"syncPendingSheets(this)"`, `"/api/settings/test-gsheet"`, `"/api/orders/sync-sheets"`, `"Thiếu credentials.json"`, `"Đã lên Sheet"`, `"Chưa lên Sheet"` ARE in `static/index.html`.
     - Assert zero inline `${esc(` inside `onclick|onchange|oninput|ontoggle`.

- [ ] **Step 2: Phase 2 & Final Verification**
  - Run:
    1. `python -m pytest tests/test_sheets_sync.py -v` -> expect all `6 passed`.
    2. `npx.cmd -y modern-web-guidance@latest legacy-scan static --json` -> expect `0 findings`.
    3. `python -m pytest -q -k "not test_00_real_workspace_stays_empty_shell"` -> expect `130 passed` (`124` baseline + `6` new).
  - Run `node --check` on the inline `<script>` extracted from `static/index.html` -> expect exit code `0`.
  - Report `git diff --stat` and test output.
