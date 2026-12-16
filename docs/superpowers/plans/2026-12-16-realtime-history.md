# Near-Real-Time Chat History (Polling) Implementation Plan

> **For agentic workers:** Execute Phase 1 -> Phase 2 in exact order. Steps use checkbox (`- [ ]`) syntax. Run each Phase's verification command before advancing.

**Goal:** Make `#tab-history` update without manual reload by lightweight polling: new messages in the open thread (3 s), conversation list and Orders/Support (10 s).

**Architecture:** Add one incremental endpoint `GET /api/conversations/{user_id}/updates?after_id=N` (cursor = `chat_messages.id`). Frontend runs a single `setTimeout` loop (visible tab + `#tab-history` only), appends new bubbles without re-rendering, refreshes the conversation list through a *silent* path that never reselects the thread.

**Tech Stack:** Python 3.11, FastAPI, SQLite, vanilla JS in `static/index.html`, pytest.

**Spec:** `C:\Users\ADMIN\.gemini\antigravity\brain\bfc0ad8b-f0e2-449f-b2f1-2fd1e97046cb\realtime_history_polling_plan.md` (design + sequence diagram).

## Global Constraints

- Allowed files ONLY: `app/database.py`, `app/main.py`, `static/index.html`, `tests/test_realtime_history.py` (new).
- Do NOT touch: `app/engine.py`, `app/matcher.py`, `app/order_flow.py`, `app/pronoun.py`, `app/pricing.py`, `app/sheets_sync.py`, `app/llm_client.py`, `static/graph.html`, `static/ai_map.html`, `data/`.
- New endpoint MUST stay behind `admin_basic_auth` (not in `PUBLIC_PATHS` / `CHAT_API_PATHS`).
- Existing `GET /api/conversations/{user_id}`: only additive field `last_id`.
- No inline handlers containing `${esc(` (`tests/test_security_hardening.py::test_09_frontend_has_no_inline_esc_xss_event_handlers`). Use `addEventListener`.
- Use `setTimeout` loop, NOT `setInterval`. No SSE/WebSocket.
- Keep the two uncommitted UI tweaks already in `static/index.html` (hint div removed from "Case lỗi", button label `Copy`, no per-card `Copy AI`).
- Do NOT change `get_conversation_messages` (known >200-message quirk is out of scope).
- Test runner: `python -m pytest` (never bare `pytest`). Baseline: `python -m pytest -q -k "not test_00_real_workspace_stays_empty_shell"` -> `180 passed, 1 deselected`.
- UI copy stays Vietnamese.

## Review Focus

1. **No duplicates / no loss:** a message already rendered by `sendTestMessage` -> `loadHistoryBundle` is not rendered twice when the poller returns it; order stays by `id`.
2. **Thread deleted/reset elsewhere:** client `lastMsgId` > server `last_id` triggers one full `loadConversationDetail` reload instead of a frozen stale thread.
3. **User not disturbed:** polling never clears `#chatInput`, the pending image preview, scroll position when scrolled up, an open `#bugReportModal`, or an open/focused `<select>` in Orders.
4. **Silent list refresh:** does not call `selectConversation` nor reset `state.renderedUserId`; keeps active selection; a brand-new customer appears within ~10 s.
5. **Lifecycle:** stops when leaving the tab or hiding the page, no overlapping requests (in-flight guard), backoff 3->6->12->30 s on errors without toast spam, reset on success.
6. **Empty-thread edge:** first message into a thread showing `Luồng mới chưa có tin nhắn.` replaces that placeholder.

---

## Phase 1 — Backend: incremental updates endpoint

### Task 1: DB cursor helpers + `/updates` endpoint

**Files:**
- Modify: `app/database.py` (near `get_conversation_messages`, ~L723)
- Modify: `app/main.py` (`api_conversation_detail` ~L1350; add new route right after it)
- Create: `tests/test_realtime_history.py`

**Interfaces:**
- Produces `Database.get_conversation_messages_after(self, user_id: str, after_id: int, limit: int = 200) -> list[dict[str, Any]]` — `WHERE user_id=? AND id>? ORDER BY id ASC LIMIT ?`.
- Produces `Database.get_last_message_id(self, user_id: str) -> int` — `COALESCE(MAX(id), 0)` for that user.
- Produces `GET /api/conversations/{user_id}/updates?after_id=<int>` -> `{"user_id", "messages", "last_id", "total", "order_active", "customer_pronoun", "customer_region", "reported_messages": {str(msg_id): bug_id}}`. `after_id` omitted -> `0`; negative -> `400`. `total` = count of that user's messages. Pronoun/region/order_active derived exactly like the detail endpoint.
- Produces additive `"last_id"` in `GET /api/conversations/{user_id}`.

- [ ] **Step 1: Write failing tests** in `tests/test_realtime_history.py`. Reuse the fixture pattern of `bug_env` in `tests/test_bug_cases.py` (tmp `Database`, patched `main_mod.db`/`main_mod.engine`, `admin_password=""`, `_auth_fail_limiter._hits.clear()`) and a `_seed(db, user_id, n)` helper using `db.append_chat_message(...)`.
  - `test_01_updates_returns_only_newer_messages_in_order`: seed 6; `after_id=ids[2]` -> exactly `ids[3:]` ascending; `after_id=ids[-1]` -> `messages == []` and `last_id == ids[-1]`.
  - `test_02_updates_after_delete_reports_reset`: delete via `DELETE /api/conversations/{uid}`; `/updates?after_id=<old last>` -> `messages == []`, `last_id == 0`, `total == 0`.
  - `test_03_updates_isolated_per_user_and_requires_admin_auth`: other user's rows never returned; with `cfg.settings.admin_password="pw"` and `chat_api_key="k"`: anonymous and `X-Chat-Api-Key` -> `401`, Basic auth `("admin","pw")` -> `200`; `after_id=-1` -> `400`.
- [ ] **Step 2: Run** `python -m pytest tests/test_realtime_history.py -v` -> FAIL (endpoint missing).
- [ ] **Step 3: Implement** the two `Database` methods and the endpoint/field exactly per Interfaces.
- [ ] **Step 4: Phase 1 verification:** `python -m pytest tests/test_realtime_history.py tests/test_security_hardening.py tests/test_bug_cases.py -q` -> all pass.

---

## Phase 2 — Frontend poller

### Task 2: Poller, silent refresh, new-message button

**Files:**
- Modify: `static/index.html` (state ~L2845; `loadConversationDetail` ~L5260-5333; `renderConversationList` ~L5180; `switchTab`/`switchSubtab`/`syncHistoryViewportMode` ~L3250-3310; chat composer area; CSS near `.chat-log` ~L853)
- Modify: `tests/test_realtime_history.py`

**Interfaces (JS, produced here):**
- `renderChatMessageHtml(m)` — extracted verbatim from the `res.messages.map(...)` body in `loadConversationDetail` (still uses `state.activeReportedMessages`); behavior of full render unchanged.
- `buildConversationListHtml(items)` — extracted HTML-building part of `renderConversationList`.
- `pollActiveConversation()`, `refreshConversationListSilently()`, `refreshOrdersSilently()`, `startHistoryPolling()`, `stopHistoryPolling()`.
- State: `state.lastMsgId`, `state.chatPollTimer`, `state.chatPollInFlight`, `state.pollBackoffMs` (init `3000`), `state.pollFailures`, `state.newMsgPending`, `state.pollTick`.

- [ ] **Step 1: Write failing tests** (append to `tests/test_realtime_history.py`):
  - `test_04_frontend_has_poller_and_no_inline_esc_handlers`: `static/index.html` contains `pollActiveConversation`, `refreshConversationListSilently`, `visibilitychange`, `chatNewMsgBtn`, `/updates?after_id=`; does NOT contain `setInterval(`; regex finds no `onclick|onchange|oninput="[^"]*\$\{esc\(`.
  - `test_05_silent_list_refresh_does_not_reselect`: extract the body of `async function refreshConversationListSilently` and assert it contains neither `selectConversation(` nor `renderedUserId =`.
  - `test_06_inline_script_passes_node_check`: extract the last inline `<script>` (same approach as `test_06` in `tests/test_bug_cases.py`), run `node --check`; `pytest.skip` if `node` missing.
- [ ] **Step 2: Run** -> FAIL.
- [ ] **Step 3: Implement** per spec:
  1. Extract `renderChatMessageHtml` and `buildConversationListHtml`; set `state.lastMsgId = res.last_id` at the end of `loadConversationDetail` (also when thread is empty).
  2. `pollActiveConversation`: guard `chatPollInFlight` / no `activeUserId`; `api('/api/conversations/'+encodeURIComponent(uid)+'/updates?after_id='+state.lastMsgId)`; discard if `state.activeUserId !== uid` after await; if `res.last_id < state.lastMsgId` -> `await loadConversationDetail(uid)` and return; compute `wasNearBottom` (`scrollHeight - scrollTop - clientHeight < 80`) BEFORE appending; remove `.empty-cell` placeholder; append only messages with `id > state.lastMsgId`; if near bottom scroll down, else `state.newMsgPending += n` and show `#chatNewMsgBtn` (`Có tin mới ↓`, click scrolls to bottom, resets counter, hides itself; also hide when user scrolls to bottom); update `state.lastMsgId`, `#activeOrderBadge`, pronoun/region pill, and flip `.msg-bug-btn` for ids present in `res.reported_messages`; announce via `announceConv("Có N tin nhắn mới")`.
  3. `refreshConversationListSilently`: fetch `/api/conversations?channel=<channelFilter>`; set `state.conversations`; apply the same search filter as `renderConversationList`; write only `#convItems` and `#convCountLabel`, preserving the active highlight; never touch `renderedUserId` or call `selectConversation`.
  4. `refreshOrdersSilently`: only when `#sub-history-orders` is active and `document.querySelector('#sub-history-orders :focus')` is null -> `loadOrdersAndSupport()`.
  5. Scheduler: one `setTimeout` loop; each tick increments `state.pollTick`; chats subtab -> `pollActiveConversation()` every tick and `refreshConversationListSilently()` every 3rd tick; orders subtab -> `refreshOrdersSilently()` every 3rd tick. Success -> `pollBackoffMs = 3000`, `pollFailures = 0`; failure -> `pollBackoffMs = Math.min(pollBackoffMs * 2, 30000)`, `console.warn` only, one `toast` after 5 consecutive failures. Start/stop from `switchTab`, `switchSubtab`, `syncHistoryViewportMode`, and `document.addEventListener("visibilitychange", ...)` (hidden -> stop; visible and `#tab-history` active -> immediate tick then resume).
  6. Markup/CSS: `<button type="button" id="chatNewMsgBtn" class="btn btn-sm btn-primary chat-new-msg" hidden>Có tin mới ↓</button>` inside `.chat-pane` above the composer; `position:absolute`; `min-block-size:38px` under `@media (pointer: coarse)`.
  7. Keep `await loadHistoryBundle()` after a successful `sendTestMessage()`.
- [ ] **Step 4: Phase 2 verification:**
  ```powershell
  python -m pytest tests/test_realtime_history.py -v
  npx.cmd -y modern-web-guidance@latest legacy-scan static --json
  python -m pytest -q -k "not test_00_real_workspace_stays_empty_shell"
  ```
  Expected: `6 passed` in the new file, `totalFindings: 0`, full suite `186 passed, 1 deselected`.
