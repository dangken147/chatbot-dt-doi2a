# UI/UX Polish Implementation Plan (Antigravity → OpenCode)

> **For agentic workers:** Execute Phase by Phase (Phase 1 → verify → Phase 2 → verify → Phase 3 → verify). Steps use checkbox (`- [ ]`) syntax for tracking. Keep diffs surgical inside the 3 existing static HTML files.

**Goal:** Fix broken interactions, upgrade accessibility/feedback, and unify visual tokens & responsive behavior across `static/index.html`, `static/graph.html`, and `static/ai_map.html` without breaking any existing pytest UI/security assertions.

**Architecture:** Preserve the 3 self-contained vanilla HTML/CSS/JS files (`static/index.html`, `static/graph.html`, `static/ai_map.html`). Introduce minimal shared helpers inside `static/index.html` (`confirmDialog`, `withButtonBusy`, typed `toast`, 2-way URL hash sync, `subtabs` keyboard controller) and align CSS tokens/reduced-motion/responsive rules across all 3 files.

**Tech Stack:** Vanilla HTML5 (`<dialog>`, `closedby="any"`), CSS3 (`@container`, `@media (prefers-reduced-motion: reduce)`, `100dvh`), ES2023+ JS (`toReversed()`, `replaceChildren()`), FastAPI static serving, Pytest (`python -m pytest`).

**Spec:** `docs/superpowers/specs/2026-12-16-ui-ux-polish-design.md`

## Global Constraints

- **Preserve tested DOM IDs & markers verbatim:** `qaImportModal`, `qaImportMode`, `/api/qa/template-csv`, `setVisionModel`, `chatImageFile` (must NOT add `simImageUrl`), `skuChannelFilter`, `mSkuChannelOnline`, `mSkuChannelOffline`, `skuPromoList`, `btnAddSkuPromo`, `promoDirtyBadge`, `promoAdvancedDetails`, `promoSkuSearch`, `promoTestDirtyWarn`, `promo-acc-summary` in `static/index.html`; `vision_sku_match` in `static/graph.html`.
- **XSS rule (enforced by pytest):** Never introduce `onclick="...${esc(..."`, `onchange="...${esc(..."`, `oninput="...${esc(..."`, or `ontoggle="...${esc(..."`. Use `data-*` attributes + delegated listeners instead.
- **No external CDN / npm dependencies:** Keep 100% offline vanilla HTML/CSS/JS.
- **Keep `static/` free of prohibited demo files:** Do not create `shop_nhom1_demo.html` or `widget.js`.
- **Baseline pytest note:** Run `python -m pytest -q` (bare `pytest` fails `ModuleNotFoundError: No module named 'app'`). Current baseline has 122 passed and 1 pre-existing expected failure `test_00_real_workspace_stays_empty_shell` (because `data/bot_identity.json` has live brand data `'DT Food — DT Group'`). All 122 passing tests MUST remain green after every phase.

## Review Focus

1. **Destructive confirm dismissal via `Esc` or backdrop click:** Pressing `Esc` or clicking outside `#confirmModal` must resolve `confirmDialog(...)` to `false` and reset `dialog.returnValue = ""` so stale `"confirm"` values never leak into the next dialog open.
2. **Policy tab toggle/input inside `#policyGroupsHost`:** After fixing `#policyAccordion` → `#policyGroupsHost`, toggling a policy switch inside `<summary>` must NOT inadvertently collapse/expand `<details>` and must mark `state.policyDirty = true`.
3. **Dirty `beforeunload` vs programmatic saves/reloads:** Saving successfully must clear ONLY the corresponding dirty flag (`promoDirty`, `policyDirty`, `settingsDirty`, `identityDirty`, `companyDirty`, `promptDirty`, `regionDirty`) so saving Identity does not clear unsaved `companyJson`, and `beforeunload` never falsely prompts after a clean save.
4. **Mobile touch-target vs dense `#tab-api` buttons:** Removing `#tab-api .btn` `min-block-size: 38px` override must keep `44px` minimum block size on `pointer: coarse` without overflowing `.hub-card-foot` or drawer footer on 360px screens.
5. **Iframe resize & embedded `graph.html` / `ai_map.html`:** Adjusting `#graphFrame` / `#aiMapFrame` height inside `static/index.html` must keep both embedded views scrollable inside their own workspace without clipping the bottom inspector on 768px-tall viewports.

---

# PHASE 1 — Sửa lỗi tương tác & An toàn dữ liệu

### Task 1: Fix Tab Chính sách dead listeners (`#policyAccordion` → `#policyGroupsHost`)

**Files:**
- Modify: `static/index.html:5403-5418`
- Test: `tests/test_policies.py`, `tests/test_end_to_end.py`

**Interfaces:**
- Consumes: `<div id="policyGroupsHost">` (`static/index.html:2141`), `onPolicyAccToggle`, `togglePolicyItem`, `updatePolicyContent` (`static/index.html:4116-4145`).

- [ ] **Step 1: Inspect the mismatch**
  Verify `static/index.html:2141` uses `id="policyGroupsHost"` while `static/index.html:5403` queries `document.getElementById("policyAccordion")`.
- [ ] **Step 2: Fix listener target & verify `<summary>` switch stop-propagation**
  Update `static/index.html:5403` from `document.getElementById("policyAccordion")` to `document.getElementById("policyGroupsHost")`. Ensure clicking `.switch-wrap` inside `<summary>` does not toggle `<details>` open/closed unexpectedly (already has `onclick="event.stopPropagation()"` at `L4071`; also prevent `keydown` `Space`/`Enter` bubbling if triggered on `<input data-pol-toggle>`).
- [ ] **Step 3: Add regression assertion in `tests/test_policies.py`**
  Add a static HTML assertion verifying `policyGroupsHost` is wired to delegated listeners and `policyAccordion` orphan ID is absent from `static/index.html`.
- [ ] **Step 4: Run policy tests**
  Run: `python -m pytest tests/test_policies.py -v`
  Expected: PASS.

---

### Task 2: 2-Way URL Hash Sync (`switchTab`, `switchSubtab`, `switchGraphSubtab`)

**Files:**
- Modify: `static/index.html:2895-2949`, `static/index.html:5604-5608`

**Interfaces:**
- Consumes: `init()` hash parser `location.hash.match(/^#tab=([^:]+)(?::(.+))?$/)` (`static/index.html:5605`).
- Produces: `_updateTabHash(tab, subtab)` keeping `location.hash` in `#tab=<tab>` or `#tab=<tab>:<subtab>` format on every tab/subtab click, plus `hashchange` listener so browser Back/Forward works cleanly.

- [ ] **Step 1: Add `_updateTabHash(tab, subtab = "")` helper and invalid-tab guard**
  Place right above `switchTab` (`L2895`). Use `history.replaceState(null, "", nextHash)` whenever `location.hash !== nextHash` (keeps F5 reload on the current tab without cluttering Back history). In `switchTab(tab, subtab = "")`, validate `if (!document.getElementById(\`tab-${tab}\`)) tab = "context";` so malformed hashes (`#tab=invalid`) never produce a blank page.
- [ ] **Step 2: Wire `switchTab`, `switchSubtab`, `switchGraphSubtab` + manual `hashchange`**
  - In `switchTab(tab, subtab = "")`, resolve active subtab if `subtab` is empty (read `#tab-${tab} .subtab-btn.active`'s `dataset.sub`), then call `_updateTabHash(tab, resolvedSubtab)`.
  - In `switchSubtab(parent, name, btn)`, if `#tab-${parent}` is active, call `_updateTabHash(parent, name)`.
  - Add `window.addEventListener("hashchange", ...)` calling `switchTab(...)` only for externally edited / bookmarked hash changes (`replaceState` does not fire `hashchange`, so zero loop risk).
- [ ] **Step 3: Verify `subtab` selector in `switchTab` works for all subtabs**
  Check `static/index.html:1744-1746` (`context`), `2212-2214` (`history`), `2452-2455` (`region`), `2552-2553` (`graph`). Ensure every `.subtab-btn` has a consistent `data-sub="..."` attribute so `switchTab(tab, subtab)` always resolves `.subtab-btn[data-sub="${subtab}"]` without relying on fragile `onclick*="'${subtab}'"` matching.

---

### Task 3: Replace all 8 `confirm()` calls with unified `<dialog id="confirmModal">`

**Files:**
- Modify: `static/index.html:2739-2742` (HTML `<dialog>`), `static/index.html:2950-2954` (JS helper), `static/index.html:3054, 3275, 3495, 3931, 5088, 5148, 5288, 5518` (8 call sites)

**Interfaces:**
- Produces: `async function confirmDialog({ title, message, confirmText = "Xác nhận", cancelText = "Hủy", danger = false }) -> Promise<boolean>`.

- [ ] **Step 1: Add `<dialog class="modal confirm-modal" id="confirmModal" closedby="any" aria-labelledby="confirmModalTitle">` before `#toast` (`L2741`) + CSS `.confirm-modal`**
  Follow Modern Web Guidance (`dialog` guide):
  - Add CSS `dialog.confirm-modal { width: min(440px, calc(100vw - 32px)); }` right after `dialog.modal` (`L1150`).
  - No `role="dialog"` or `aria-modal` (native modal provides both).
  - Inside `<form method="dialog">`: heading `<h2 id="confirmModalTitle">`, body `<p id="confirmModalMsg">`, action row with `<button type="submit" value="cancel" class="btn" autofocus>` (safe default focus!) and `<button type="submit" value="confirm" id="confirmModalOkBtn" class="btn btn-primary">`.
- [ ] **Step 2: Implement `confirmDialog(opts)` with re-entrancy guard & clean `close` listener**
  - If `dlg.open` is already true, resolve immediately to `false` (prevents overlapping dialogs).
  - Populate title/message/button labels and toggle `.btn-danger` vs `.btn-primary` on `#confirmModalOkBtn` based on `danger`.
  - Placing `<dialog id="confirmModal" closedby="any">` in HTML before `<script>` ensures the existing Safari `closedby="any"` fallback loop (`L2789`) automatically binds it.
  - On `{ once: true }` `close` event: read `const accepted = dlg.returnValue === "confirm"; dlg.returnValue = ""; resolve(accepted);` so `Esc` / backdrop dismiss always resolves `false` and clears `returnValue`.
- [ ] **Step 3: Replace all 8 `confirm(...)` call sites**
  Convert:
  1. `L3054` (`saveIdentity`: empty fields warning, `danger: false`)
  2. `L3275` (`deleteQa`: `Xóa ${qid}?`, `danger: true`, `confirmText: "Xóa"`)
  3. `L3495` (`deleteSku`: `Xóa SKU ${sku}?`, `danger: true`, `confirmText: "Xóa"`)
  4. `L3931` (`savePromotions`: unknown SKUs warning, `danger: false`)
  5. `L5088` (`deleteActiveConversation`: `Xóa lịch sử của ${state.activeUserId}?`, `danger: true`, `confirmText: "Xóa"`)
  6. `L5148` (`deleteOrder`: `Xóa đơn #${id}?`, `danger: true`, `confirmText: "Xóa"`)
  7. `L5288` (`resetRegionRules`: reset 3 regions warning, `danger: true`, `confirmText: "Khôi phục"`)
  8. `L5518` (`_skuPromoHost` delete-group handler: make click handler `async` and `await confirmDialog(...)`, `danger: true`, `confirmText: "Xóa"`).
- [ ] **Step 4: Grep to verify zero `window.confirm` / `confirm(` remain in `static/`**
  Expected: 0 matches for `\bconfirm\(` in `static/index.html`.

---

### Task 4: Unsaved-Changes `beforeunload` Guard & Button Busy Protection

**Files:**
- Modify: `static/index.html:2744-2774` (`state`), `static/index.html:2888-2894`, `static/index.html:3045-3120`, `static/index.html:3247-3273`, `static/index.html:3464-3492`, `static/index.html:3905-4015`, `static/index.html:4159-4175`, `static/index.html:5261-5285`

**Interfaces:**
- Produces: `async function withButtonBusy(btnOrEl, fn, busyText = "Đang lưu...")` and `hasUnsavedChanges() -> boolean`.

- [ ] **Step 1: Track `identityDirty`, `companyDirty`, `promptDirty`, & `regionDirty` alongside `promoDirty`, `policyDirty`, `settingsDirty`**
  - Add `identityDirty: false`, `companyDirty: false`, `promptDirty: false`, `regionDirty: false` to `state` (3 separate flags in Tab Context so saving Identity never clears unsaved `companyJson` or `promptContent`).
  - Mark `identityDirty = true` on input in `idBrandName/idShortName/idHotline/idToneStyle/idPersonaRules/idGreeting` (clear in `saveIdentity()`, `loadContext()`).
  - Mark `companyDirty = true` on input in `companyJson` (clear in `saveCompany()`, `loadContext()`).
  - Mark `promptDirty = true` on input in `promptLabel/promptContent` (clear in `saveNewPrompt()`, `loadContext()`).
  - Mark `regionDirty = true` on change/input in `#tab-region` rule fields (`regEnabled`, `regNoise`, `reg*Kw/Loc/Elder/Peer`); clear on `saveRegionRules()`, `resetRegionRules()`, `loadRegionTab()`.
  - Register `window.addEventListener("beforeunload", ev => { if (hasUnsavedChanges()) { ev.preventDefault(); ev.returnValue = ""; } });`.
- [ ] **Step 2: Add `withButtonBusy(btn, asyncFn, busyLabel)` & pass `this` from all 9 save buttons**
  - Currently 8 of 9 save buttons (`L1755, 1791, 1858, 2131, 2155, 2394, 2626, 2736`) have no `id` and call `saveXxx()` with no args (`L1942` has `id="btnPromoSave"`). Update all 9 `onclick` calls to pass `this` (e.g. `onclick="saveIdentity(this)"`), and accept optional `btn = null` in each function (`saveApiDrawer()` at `L4453` passes `document.getElementById("apiDrawerSaveBtn")` to `saveSettings(btn)`).
  - Inside `withButtonBusy(btn, fn, busyLabel)`: if `btn` is already disabled return early; disable button and swap text while awaiting `fn()`, restoring `innerHTML` and `disabled = false` in `finally`. Place `await confirmDialog(...)` BEFORE `withButtonBusy` in `saveIdentity` / `savePromotions` so canceling a confirm never flashes busy state.
- [ ] **Step 3: Phase 1 Verification**
  Run: `python -m pytest tests/test_policies.py tests/test_promotions_api.py tests/test_sku_channel_and_promos.py tests/test_security_hardening.py -v`
  Expected: All pass. Also run `git diff --stat` to verify only expected files touched.

---

# PHASE 2 — Phản hồi Toast, A11y & Modern Web Guidance

### Task 5: Graded Toast Notification Stack (`info` / `ok` / `warn` / `err`)

**Files:**
- Modify: `static/index.html:1050-1067` (CSS), `static/index.html:2741` (HTML container), `static/index.html:2866-2874` (`toast()` JS)

**Interfaces:**
- Produces: `toast(msg, type = "auto" | "ok" | "err" | "warn" | "info")` (auto-detects `"Lỗi"`/`"Không "`/`"Chưa "`/`"Sai "` prefixes for backward-compatible callers while allowing explicit `type`).

- [ ] **Step 1: Replace `#toast` (`L2741`) with top-layer `#toastStack` (`popover="manual"`) + `#toastLive`**
  Follow Modern Web Guidance (`persistent-toast-notifications`):
  - Exact HTML replacing `L2741`:
    - `<div class="toast-stack" id="toastStack" popover="manual" role="region" aria-label="Thông báo hệ thống"></div>`
    - `<div class="sr-only" id="toastLive" aria-live="polite"></div>`
  - Why `popover="manual"`: `<dialog>.showModal()` renders in Top Layer above `z-index: 1000`, currently hiding modal validation toasts (`L3259`, `L3482`) behind the backdrop. In `toast()`, feature-detect `typeof stack.showPopover === "function"`: toggle `if (stack.matches(":popover-open")) stack.hidePopover(); stack.showPopover();` so the stack promotes above any open `<dialog>` (fallback: fixed `z-index: 1000` when `popover` is unsupported). Call `stack.hidePopover()` when the last toast is removed.
  - Cap visible stacked toasts at 4 (removing oldest). Update `#toastLive.textContent` (or `ariaNotify` when supported) for screen readers without stealing focus.
  - Add close button (`×`, `aria-label="Đóng thông báo"`) on each toast; pause auto-dismiss timer (`4000ms` for ok/info, `6500ms` for warn/err) on `mouseenter`/`focusin` and resume on `mouseleave`/`focusout`.
- [ ] **Step 2: Style variants (`--ok`, `--warn`, `--danger`, `--text`)**
  Maintain WCAG AA contrast and ensure 320px viewport reflow (`max-width: calc(100vw - 24px)`).

---

### Task 6: Accessibility (A11y) — Navigation, Subtabs Keyboard, & Interactive Summary Bar

**Files:**
- Modify: `static/index.html:1680-1713` (sidebar nav), `static/index.html:1743-1747, 2211-2215, 2451-2456, 2551-2554` (subtabs), `static/index.html:2178` (`apiConfigDrawer`), `static/index.html:2269, 5596-5601` (`#compactSummaryBar`), `static/index.html:2895-2949` (`switchTab` / `switchSubtab`)

- [ ] **Step 1: `aria-current="page"` on sidebar `.nav-btn`**
  In HTML set `aria-current="page"` on default active `data-tab="context"`. In `switchTab()`, toggle `b.setAttribute("aria-current", active ? "page" : "false")` (or remove attribute when inactive).
- [ ] **Step 2: Proper ARIA `tablist` / `tab` / `tabpanel` + Arrow-key navigation on `.subtabs`**
  Follow `tabs` pattern (progressive, no external polyfill):
  - Add `role="tablist"` on `.subtabs` in `context`, `history`, `region`, `graph`.
  - Add `type="button" role="tab" aria-selected="true|false"` and `data-sub="..."` on each `.subtab-btn`, and `tabindex="0"` / `-1` roving tabindex.
  - Add `role="tabpanel"` on `.subpanel`.
  - Update `switchSubtab()` to sync `aria-selected` and roving `tabindex`.
  - Add delegated `keydown` handler on `.subtabs[role="tablist"]` for `ArrowLeft`, `ArrowRight`, `Home`, `End` that moves focus to the target `.subtab-btn` and invokes `nextBtn.click()` (so both `switchSubtab` and `switchGraphSubtab` run cleanly without duplicating graph logic).
- [ ] **Step 3: Make `#compactSummaryBar` keyboard-accessible & screen-reader friendly**
  Add `role="button" tabindex="0" aria-expanded="false"` on `#compactSummaryBar` (`L2269`) and handle `Enter`/`Space` in addition to `click` (`L5596`), updating `aria-expanded` on toggle.
- [ ] **Step 4: Add `closedby="any"` to `#apiConfigDrawer` (`L2178`)**
  So clicking the backdrop dismisses the drawer consistently with the other `<dialog closedby="any">` modals (and gets picked up by the Safari fallback at `L2789`).

---

### Task 7: `prefers-reduced-motion` & Modern Web Guidance Compliance

**Files:**
- Modify: `static/index.html` (CSS `@media (prefers-reduced-motion: reduce)` + `L3370` `replaceChildren()`)
- Modify: `static/graph.html` (CSS `@media (prefers-reduced-motion: reduce)` + `L956-975` skip packet animation when reduced motion + `L1164` `toReversed()`)
- Modify: `static/ai_map.html` (CSS `@media (prefers-reduced-motion: reduce)`)

- [ ] **Step 1: Add `@media (prefers-reduced-motion: reduce)` in all 3 HTML files**
  Per Modern Web Guidance (`motion` guide — dampen/disable motion cleanly, do NOT use `0.01ms` hacks):
  - `static/index.html`: disable transform/width transitions on `.sidebar`, `.toast`, `.chat-spinner` animation (`animation: none` with static indicator or slow fade).
  - `static/graph.html`: stop `.pulse-dot` animation (`animation: none`), neutralize `.edge-path` / `.node` transitions, and in `animatePacketOnEdge()` (`L956`) return early if `window.matchMedia("(prefers-reduced-motion: reduce)").matches`.
  - `static/ai_map.html`: neutralize `.edge-path` and `.node-box` transitions under `prefers-reduced-motion: reduce`.
- [ ] **Step 2: Fix 2 `modern-web-guidance legacy-scan` findings**
  - `static/graph.html:1164`: change `state.turns.slice().reverse().map(` → `state.turns.toReversed().map(`.
  - `static/index.html:3370`: change `if (!total) { box.innerHTML = ""; return; }` → `if (!total) { box.replaceChildren(); return; }`.
- [ ] **Step 3: Phase 2 Verification**
  Run:
  1. `npx.cmd -y modern-web-guidance@latest legacy-scan static --json` → Expected: `"totalFindings": 0`.
  2. `python -m pytest -q -k "not test_00_real_workspace_stays_empty_shell"` → Expected: `122 passed`.

---

# PHASE 3 — Đồng bộ Visual Token & Responsive 3 trang

### Task 8: Unify Design Tokens & Typography Across `index.html`, `graph.html`, `ai_map.html`

**Files:**
- Modify: `static/graph.html:8-43`
- Modify: `static/ai_map.html:8-36`

- [ ] **Step 1: Align `:root` tokens & font stack in `static/ai_map.html` and `static/graph.html` with `static/index.html`**
  - Set `--text: #14181f; --muted: #5b6472; --accent: #0f766e; --accent-hover: #0d5f59; --accent-soft: #e6f4f1; --danger: #dc2626;` consistently across all 3 `:root` blocks.
  - Align `--font` in `static/ai_map.html:23` to `-apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Arial, sans-serif` (matching `index.html` and `graph.html` so no missing local `"Be Vietnam Pro"` font fallback mismatch occurs).
  - Align button heights (`height: 36px` / `34px` for `.btn-sm`/`.btn-icon`) and border radii (`--radius: 10px`) cleanly.

---

### Task 9: Fix Mobile Touch Targets, Iframe Double-Scroll, & Nav Scroll Affordance

**Files:**
- Modify: `static/index.html:1136`, `static/index.html:1604-1635`, `static/index.html:2558, 2564`

- [ ] **Step 1: Fix `#tab-api` coarse-pointer touch target override (`L1136`)**
  Update `@media (pointer: coarse)` rule at `L1136` from `38px` to `44px` (`min-block-size: 44px; min-inline-size: 44px;`) to satisfy WCAG / mobile hit-target consistency with `L1632`.
- [ ] **Step 2: Improve embedded iframe sizing in `#tab-graph` (`L2558`, `L2564`)**
  Replace inline fixed `style="width:100%; height:clamp(460px, calc(100dvh - 160px), 860px); ..."` with a shared CSS class `.embed-frame` (`width: 100%; border: 0; display: block; background: var(--surface); height: clamp(460px, calc(100dvh - 170px), 920px);`) on desktop and `height: clamp(460px, 75dvh, 760px);` on `<= 960px` (avoid `height: auto` on `<iframe>` since intrinsic iframe height is 150px).
- [ ] **Step 3: Add scrollability affordance to mobile `.nav` (`@media (max-width: 960px)`)**
  Add `scroll-padding-inline: 16px` on `.nav`, keep focus outlines unclipped (only apply scroll-driven edge fade inside `@supports (animation-timeline: scroll())` with `no-clip` mask per Modern Web Guidance `tabs`, or leave a subtle scroll-padding + native thin scrollbar fallback), and in `switchTab()` call `activeBtn.scrollIntoView({ block: "nearest", inline: "nearest" })` when `window.matchMedia("(max-width: 960px)").matches`.
- [ ] **Step 4: Final Phase 3 & Full Suite Verification**
  Run:
  1. `npx.cmd -y modern-web-guidance@latest legacy-scan static --json` → Expected: `0` findings.
  2. `python -m pytest -q` → Expected: `122 passed` (chỉ còn `test_00_real_workspace_stays_empty_shell` do dữ liệu `bot_identity.json` đang chứa tên thương hiệu thật, không có lỗi mới nào).
  3. Mở server (`Chay_Chatbot_Local.bat` hoặc `uvicorn app.main:app`) và kiểm tra trực tiếp 8 tab + `/graph` + `/ai-map` trên desktop & mobile viewport.
