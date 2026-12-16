# Built-in Chat Bug Case Tracker Implementation Plan

> **For agentic workers:** Execute Phase 1 -> Phase 2 in exact order. Steps use checkbox (`- [ ]`) syntax for tracking. Run each Phase's verification command before advancing.

**Goal:** Add a lightweight, 1-click chat bug reporting & triage workflow inside `#tab-history` (`Hội thoại` -> `Case lỗi`) that automatically freezes the last 6 conversation turns and session state into SQLite, supports 1-click AI-ready Markdown copy and safe `.md`/`.csv` export, and eliminates manual Word + screenshot bug reports.

**Architecture:** Add one self-contained SQLite table `chat_bug_reports` in `app/database.py` (strictly independent from `delete_conversation`), expose REST CRUD + safe Markdown/CSV export endpoints under `/api/bug-cases` in `app/main.py` (protected by existing `admin_basic_auth`), and wire a 3-second native `<dialog closedby="any">` capture modal + delegated `#sub-history-bugs` subpanel in `static/index.html`.

**Tech Stack:** Python 3.12, FastAPI, SQLite3 (WAL), Pydantic, vanilla HTML/CSS/JS (native `<dialog>`, Async Clipboard API with `legacyCopy` fallback, event delegation).

---

## Global Constraints

- **Allowed modified/created files ONLY:**
  - `app/database.py`
  - `app/main.py`
  - `static/index.html`
  - `tests/test_bug_cases.py` (new)
- **Do NOT touch:** `app/engine.py`, `app/matcher.py`, `app/order_flow.py`, `app/pronoun.py`, `app/pricing.py`, `app/sheets_sync.py`, `app/llm_client.py`, `static/graph.html`, `static/ai_map.html`, `data/`.
- **Empty-Shell-First:** `chat_bug_reports` MUST start with `0` rows; never auto-seed sample bug cases.
- **Auth boundary:** All `/api/bug-cases*` endpoints MUST remain behind `admin_basic_auth` (return `401` for anonymous requests and `X-Chat-Api-Key` when `ADMIN_PASSWORD` is configured). Do NOT add them to `PUBLIC_PATHS` or `CHAT_API_PATHS`.
- **XSS & static checks:** Zero inline event handlers containing `${esc(` (enforced by `tests/test_security_hardening.py::test_09_frontend_has_no_inline_esc_xss_event_handlers`). Use delegated listeners on `#chatLog` and `#bugCasesList` with `data-*` attributes.
- **CSV security:** Reuse `_csv_safe_cell()` from `app/database.py` on every cell in CSV export to neutralize spreadsheet formula injection (`=`, `+`, `-`, `@`).
- **Modern Web Guidance compliance:** Native `<dialog id="bugReportModal" class="modal" closedby="any" aria-labelledby="bugReportModalTitle">` (no `role="dialog"` / `aria-modal`, `autofocus` on primary control); clipboard copy via `navigator.clipboard.writeText` with synchronous `legacyCopy` fallback for non-HTTPS LAN access; `.msg-bug-btn` stays visible and keyboard/touch accessible in `.msg-meta` (never hover-only hidden with `display:none`/`visibility:hidden`).
- **Test runner & baseline:** Always run `python -m pytest` (never bare `pytest`). Current filtered baseline is `174 passed, 1 deselected` (`-k "not test_00_real_workspace_stays_empty_shell"` due to live `data/bot_identity.json`).

## Review Focus

1. **Frozen snapshot survives conversation reset/deletion:** Deleting a conversation (`DELETE /api/conversations/{user_id}`) deletes `chat_messages` and `sessions` only; previously saved `chat_bug_reports` retain their complete `transcript` and `session_snapshot`.
2. **Duplicate flag prevention:** Reporting the same `message_id` twice returns `409 Conflict` citing the existing `Case #<id>`, and `GET /api/conversations/{user_id}` includes `reported_messages` so the bubble renders `Đã ghi #<id>` instead of `Báo lỗi`.
3. **Manual case entry & empty-note 3-second capture:** Conversation reports succeed with an empty `expected_reply` (zero typing required); manual reports (`source="manual"`) succeed with pasted chat text and reject completely empty payloads with `400`.
4. **CSV formula injection & auth isolation:** Exporting CSV neutralizes `=CMD|...` / `+1+1` via `_csv_safe_cell()` and includes UTF-8 BOM; `/api/bug-cases*` returns `401` under `ADMIN_PASSWORD` even with a valid `X-Chat-Api-Key`.
5. **Frontend XSS, keyboard, and syntax integrity:** `static/index.html` passes `test_09_frontend_has_no_inline_esc_xss_event_handlers`, inline `<script>` passes `node --check`, and `#sub-history-bugs` integrates cleanly with `switchSubtab('history', 'bugs', btn)` and `#tab=history:bugs` URL hash.

---

### Phase 1 — SQLite Schema, Storage Methods & FastAPI Endpoints

#### Task 1: SQLite `chat_bug_reports` table & CRUD/export methods

**Files:**
- Modify: `app/database.py` (`init_schema` around `L180-L200`, append bug-report section at end of `Database` class after `L890`)

**Interfaces:**
- Produces module constants in `app/database.py`:
  - `BUG_CATEGORIES: dict[str, str] = {"pronoun": "Sai xưng hô", "product_price": "Sai SP / Giá", "order_flow": "Lỗi đặt đơn", "misunderstood": "Chưa hiểu ý / Fallback", "upsell_promo": "Ưu đãi / Upsell", "other": "Khác"}`
  - `BUG_STATUSES: dict[str, str] = {"open": "Mới", "in_progress": "Đang sửa", "resolved": "Đã sửa", "dismissed": "Bỏ qua"}`
- Produces `Database` methods:
  - `get_message_context(self, message_id: int, context_limit: int = 6) -> dict[str, Any] | None`
  - `find_bug_report_by_message_id(self, message_id: int) -> dict[str, Any] | None`
  - `get_reported_message_map(self, user_id: str) -> dict[int, int]`
  - `create_bug_report(self, data: dict[str, Any]) -> dict[str, Any]`
  - `get_bug_report(self, bug_id: int) -> dict[str, Any] | None`
  - `list_bug_reports(self, *, status: str = "all", category: str = "all", query: str = "", ids: list[int] | None = None, limit: int = 200) -> list[dict[str, Any]]`
  - `count_open_bug_reports(self) -> int`
  - `update_bug_report(self, bug_id: int, *, status: str | None = None, category: str | None = None, expected_reply: str | None = None, resolution_note: str | None = None) -> dict[str, Any] | None`
  - `delete_bug_report(self, bug_id: int) -> bool`
  - `export_bug_reports_csv(self, items: list[dict[str, Any]]) -> str`
  - `format_bug_reports_markdown(self, items: list[dict[str, Any]]) -> str`

- [ ] **Step 1: Add `chat_bug_reports` table and indexes in `Database.init_schema()`**
  - Columns: `id INTEGER PRIMARY KEY AUTOINCREMENT`, `created_at TEXT NOT NULL`, `updated_at TEXT NOT NULL`, `source TEXT NOT NULL DEFAULT 'conversation'`, `user_id TEXT NOT NULL DEFAULT ''`, `channel TEXT NOT NULL DEFAULT 'web'`, `message_id INTEGER`, `category TEXT NOT NULL DEFAULT 'other'`, `status TEXT NOT NULL DEFAULT 'open'`, `reporter TEXT NOT NULL DEFAULT ''`, `user_message TEXT NOT NULL DEFAULT ''`, `bot_reply TEXT NOT NULL DEFAULT ''`, `expected_reply TEXT NOT NULL DEFAULT ''`, `resolution_note TEXT NOT NULL DEFAULT ''`, `transcript_json TEXT NOT NULL DEFAULT '[]'`, `session_snapshot_json TEXT NOT NULL DEFAULT '{}'`.
  - Indexes: `idx_chat_bug_reports_status_id (status, id DESC)` and `idx_chat_bug_reports_msg_id (message_id)`.
  - Keep `delete_conversation()` untouched so `chat_bug_reports` is never deleted when a thread is deleted.

- [ ] **Step 2: Implement snapshot & CRUD helpers in `Database`**
  - `_hydrate_bug_row(row)` parses `transcript_json` -> `transcript` (list) and `session_snapshot_json` -> `session_snapshot` (dict) safely with fallback `[]`/`{}`.
  - `get_message_context(message_id, context_limit=6)`:
    - Select target row `WHERE id = ?`. Return `None` if absent.
    - Select up to `context_limit` rows `WHERE user_id = ? AND id <= ? ORDER BY id DESC LIMIT ?`, reverse to ascending chronological order.
    - Extract nearest preceding `role == "user"` text as `user_message` (else `""`).
    - Snapshot `get_session(user_id)` into `session_snapshot`: `captured_at`, `customer_pronoun` (default `"anh/chị"`), `customer_region` (default `"neutral"`), `order_state`, `last_products`, and `target_meta` (`intent`, `matched_level`, `mode_used`, `latency_ms`, `created_at`).
  - `count_open_bug_reports()` counts rows where `status IN ('open', 'in_progress')`.
  - `list_bug_reports()` supports `status` filter (or `"all"`), `category` filter (or `"all"`), case-insensitive substring `query` matching `user_id`, `user_message`, `bot_reply`, `expected_reply`, `resolution_note`, `reporter`, or `#id`, and optional explicit `ids` list.
  - `export_bug_reports_csv(items)` emits UTF-8 BOM (`\ufeff`) + header `ID,Thời gian,Trạng thái,Loại lỗi,Nguồn,Kênh,User ID,Người ghi,Câu khách,Bot trả lời,Mong muốn,Ghi chú xử lý`, applying `_csv_safe_cell()` to every cell.
  - `format_bug_reports_markdown(items)` renders each case with heading `## Case #<id> [<Category Label>] (<Status Label>)`, metadata line (`channel`, `user_id`, `created_at`, `reporter`, `intent`, `mode_used`, `pronoun`, `region`, `order_step`), chronological transcript block (`Khách:` / `Bot:`), `Mong muốn`, and `Ghi chú xử lý` (when non-empty).

---

#### Task 2: FastAPI `/api/bug-cases` routes & `reported_messages` map

**Files:**
- Modify: `app/main.py` (imports around `L40-L60`, Pydantic models around `L345-L360`, `api_conversation_detail` at `L1350-L1384`, new bug-case endpoints after `L1595`)

**Interfaces:**
- Consumes: `BUG_CATEGORIES`, `BUG_STATUSES`, and new `Database` methods from Task 1.
- Produces REST endpoints (all under `admin_basic_auth`):
  - `GET /api/conversations/{user_id}` -> adds `"reported_messages": {str(msg_id): bug_id}`
  - `GET /api/bug-cases` -> `{"total": int, "open_count": int, "items": list[dict]}`
  - `POST /api/bug-cases` -> `{"item": dict, "open_count": int}` (`409` on duplicate `message_id`, `404` on unknown `message_id`, `400` on invalid category or empty manual case)
  - `PATCH /api/bug-cases/{bug_id}` -> `{"item": dict, "open_count": int}` (`400` invalid enum, `404` missing id)
  - `DELETE /api/bug-cases/{bug_id}` -> `{"status": "deleted", "id": int, "open_count": int}` (`404` missing id)
  - `GET /api/bug-cases/export?format=md|csv&status=all&category=all&q=&ids=` -> `PlainTextResponse` with UTF-8 media type and `Content-Disposition: attachment`

- [ ] **Step 1: Add `BugReportCreate` and `BugReportUpdate` Pydantic models in `app/main.py`**
  - `BugReportCreate`: `source: str = "conversation"`, `message_id: int | None = None`, `user_id: str = ""`, `channel: str = "web"`, `category: str = "misunderstood"`, `reporter: str = ""`, `user_message: str = ""`, `bot_reply: str = ""`, `expected_reply: str = ""`, `manual_transcript: str = ""`.
  - `BugReportUpdate`: `status: str | None = None`, `category: str | None = None`, `expected_reply: str | None = None`, `resolution_note: str | None = None`.

- [ ] **Step 2: Wire endpoints and route ordering in `app/main.py`**
  - Register `GET /api/bug-cases/export` **before** any parameterized `/api/bug-cases/{bug_id}` route so FastAPI never tries to parse `"export"` as `int`.
  - In `api_conversation_detail`: include `"reported_messages": {str(k): v for k, v in db.get_reported_message_map(user_id).items()}`.
  - In `POST /api/bug-cases`:
    - Validate `category in BUG_CATEGORIES` -> `400`.
    - When `body.message_id is not None`:
      - Check `db.find_bug_report_by_message_id(body.message_id)` -> if found, raise `HTTPException(409, f"Tin nhắn này đã được ghi nhận tại Case #{existing['id']}.")`.
      - Call `ctx = db.get_message_context(body.message_id, context_limit=6)` -> if `None`, raise `HTTPException(404, "Không tìm thấy tin nhắn gốc.")`.
      - Create frozen report with `source="conversation"` and fields from `ctx`.
    - Otherwise (`source="manual"`):
      - Require non-empty `manual_transcript.strip()` or `user_message.strip()` or `bot_reply.strip()` -> else `400`.
      - Build `transcript` list from `manual_transcript` (if provided) or `[user_message, bot_reply]`.
  - In `GET /api/bug-cases/export`: parse optional `ids` query string (`"1,2,3"` -> `[1, 2, 3]`, raising `400` if non-numeric); return `text/markdown; charset=utf-8` (`chat-bug-cases.md`) or `text/csv; charset=utf-8` (`chat-bug-cases.csv`).

- [ ] **Step 3: Phase 1 Verification**
  - Run: `python -m pytest tests/test_security_hardening.py tests/test_audit_cleanup_regressions.py -v`
  - Expected: `15 passed`.

---

### Phase 2 — Frontend UI (`Hội thoại` 1-click Flag + `Case lỗi` Subtab) & Regression Suite

#### Task 3: UI styling, `bugReportModal`, bubble flag button, and `#sub-history-bugs` subpanel

**Files:**
- Modify: `static/index.html`:
  - CSS additions after `.msg-meta` (`~L930`) for `.msg-bug-btn`, `.bug-chip-group`, `.bug-chip`, `.bug-card`, `.bug-toolbar`, `.bug-transcript-box`, `.bug-meta-strip`.
  - Subtab button in `#tab-history` (`~L2282`): add `Case lỗi` subtab (`data-sub="bugs"`, `#subtabHistoryBugs`, `#bugOpenCountBadge`).
  - Subpanel `#sub-history-bugs` after `#sub-history-eval` (`~L2444`).
  - Modal `<dialog class="modal" id="bugReportModal" closedby="any" aria-labelledby="bugReportModalTitle">` right before `#confirmModal` (`~L2808`).
  - JS state fields (`bugCases`, `bugOpenCount`, `selectedBugIds`, `activeReportedMessages`, `activeMessages`, `bugReportContext`) in `state` (`~L2845`).
  - JS helpers & delegated event listeners near `loadHistoryBundle` / `loadConversationDetail` (`~L4936-L5145`).

**Interfaces:**
- Consumes: All endpoints from Task 2 (`GET/POST/PATCH/DELETE /api/bug-cases`, `GET /api/bug-cases/export`, `reported_messages` on `GET /api/conversations/{user_id}`).
- Preserves: Existing `switchSubtab('history', 'bugs', btn)`, `#tab=history:bugs` URL hash, `confirmDialog(...)`, `withButtonBusy(...)`, `toast(...)`, `esc(...)`.

- [ ] **Step 1: Add CSS & HTML markup in `static/index.html`**
  - `.msg-meta`: flex wrap row with gap so `.msg-bug-btn` sits neatly inline beside timestamp/latency; visible on all devices (never hover-only hidden); `.msg-bug-btn.is-reported` styled in subtle amber/danger pill (`Đã ghi #ID`).
  - Subtab button:
    ```html
    <button type="button" role="tab" aria-selected="false" tabindex="-1" class="subtab-btn" data-sub="bugs" id="subtabHistoryBugs" onclick="switchSubtab('history', 'bugs', this)">Case lỗi <span class="badge badge-danger" id="bugOpenCountBadge" hidden>0</span></button>
    ```
  - `#sub-history-bugs` card layout:
    - Top bar with `+ Ghi case thủ công`, `Copy chọn cho AI` (`#btnCopySelectedBugs`), `Xuất .md` (`#btnExportBugsMd`), `Xuất .csv` (`#btnExportBugsCsv`).
    - Filter bar: `#bugFilterStatus` (`Tất cả`, `Mới`, `Đang sửa`, `Đã sửa`, `Bỏ qua`), `#bugFilterCategory`, `#bugSearchInput`, `#bugSelectAll` checkbox + selection counter `#bugSelectedLabel`.
    - Container `#bugCasesList` (empty state text when `0` cases).
  - `#bugReportModal`:
    - Native `<dialog class="modal" id="bugReportModal" closedby="any" aria-labelledby="bugReportModalTitle">` (no `role="dialog"` / `aria-modal`).
    - Preview box `#bugModalPreview` (shown in conversation mode, hidden in manual mode) + hint `"Tự động chụp 6 tin gần nhất tới tin này và trạng thái phiên hiện tại."`.
    - Manual fields wrapper `#bugModalManualFields` (hidden in conversation mode): `#bugManualChannel`, `#bugManualUserId`, `#bugManualTranscript` (`<textarea>`).
    - Category chip group `#bugCategoryChips` (6 `<button type="button" class="bug-chip" data-bug-cat="...">` buttons with `aria-pressed`, default `misunderstood`).
    - Optional `<textarea id="bugExpectedReply" placeholder="Bot đáng ra nên trả lời thế nào? (để trống vẫn lưu được, Ctrl+Enter để lưu nhanh)">` (with `autofocus`).
    - Optional `<input id="bugReporter" placeholder="Tên người ghi (VD: Ken)">` synced with `localStorage` key `dt_bug_reporter`.
    - Footer buttons: `Lưu case` (`#btnSaveBugReport`, `withButtonBusy`) and `Hủy` (`closeModal('bugReportModal')`).

- [ ] **Step 2: Wire JS logic with strict event delegation (zero inline `esc()` handlers)**
  - Add reusable `copyTextToClipboard(text)` using `navigator.clipboard.writeText(text)` with `legacyCopy(text)` fallback.
  - Add `formatBugCaseForAI(item)` mirroring server Markdown format for instant 0-latency single or multi-case clipboard copy.
  - Update `loadHistoryBundle()` to include `loadBugCases()` in `Promise.all(...)`.
  - Update `loadConversationDetail(userId)` to:
    - Save `state.activeMessages = res.messages || []` and `state.activeReportedMessages = res.reported_messages || {}`.
    - Render `.msg-bug-btn` inside `.msg-meta` of every `role === "assistant"` bubble (`data-report-msg="${m.id}"` or `data-jump-bug="${bugId}"` if already reported).
  - Delegated click listener on `#chatLog`:
    - `[data-report-msg]` -> opens `openBugReportModalFromMessage(Number(btn.dataset.reportMsg))`.
    - `[data-jump-bug]` -> switches to `sub-history-bugs` (`switchSubtab('history', 'bugs', document.getElementById('subtabHistoryBugs'))`) and scrolls/highlights `[data-bug-card-id="<id>"]`.
  - Delegated listeners on `#bugCasesList`:
    - `change` on `[data-select-bug]` -> updates `state.selectedBugIds` + `#btnCopySelectedBugs` label.
    - `change` on `[data-bug-status]` -> calls `PATCH /api/bug-cases/${id}` and updates open badge count.
    - `click` on `[data-copy-bug]` -> copies single Markdown block via `copyTextToClipboard` + `toast("Đã copy Case #" + id + " cho AI")`.
    - `click` on `[data-open-conv]` -> switches to `chats` subtab and calls `selectConversation(userId, channel)`.
    - `click` on `[data-save-note]` -> sends `PATCH /api/bug-cases/${id}` with `resolution_note` from the card's input.
    - `click` on `[data-delete-bug]` -> calls `confirmDialog(...)` then `DELETE /api/bug-cases/${id}`.
  - Keyboard shortcut inside `#bugReportModal`: `Ctrl+Enter` / `Cmd+Enter` triggers `saveBugReport()`.
  - Export buttons `#btnExportBugsMd` / `#btnExportBugsCsv`: build query string from current filters (or `ids=...` if checkboxes selected) and trigger download `/api/bug-cases/export?...`.

---

#### Task 4: Regression tests & full verification

**Files:**
- Create: `tests/test_bug_cases.py`

- [ ] **Step 1: Write 6 focused tests covering all 5 Review Focus items in `tests/test_bug_cases.py`**
  1. `test_01_empty_shell_and_flag_captures_6_turn_snapshot_and_survives_conv_delete`
  2. `test_02_duplicate_message_flag_returns_409`
  3. `test_03_manual_case_creation_and_empty_payload_rejected`
  4. `test_04_triage_status_filter_update_and_delete`
  5. `test_05_exports_markdown_and_formula_safe_csv_and_auth_isolation`
  6. `test_06_frontend_ui_markers_and_no_inline_esc_xss`

- [ ] **Step 2: Phase 2 Verification**
  - Run:
    ```powershell
    python -m pytest tests/test_bug_cases.py tests/test_security_hardening.py -v
    npx.cmd -y modern-web-guidance@latest legacy-scan static --json
    python -m pytest -q -k "not test_00_real_workspace_stays_empty_shell"
    ```
  - Also extract inline `<script>` from `static/index.html` and run `node --check` (exit code `0`).
  - Expected: `180 passed, 1 deselected` (`174` baseline + `6` new), `legacy-scan` `0` findings.
