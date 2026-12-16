# Fix Cart Confirmation, Last-Product Quantity Recall, and Direct Quantity Routing

> **For agentic workers:** Execute Phase by Phase (Phase 1 → verify → Phase 2 → verify). Steps use checkbox (`- [ ]`) syntax for tracking. Keep diffs minimal and localized to `app/matcher.py`, `app/order_flow.py`, `app/engine.py`, and `tests/test_accuracy_regressions.py`.

**Goal:** Fix four sequential conversation failures around cart quoting and quantity messages: (1) `"ok"` after `hard_pricing_cart` falls into `deterministic_fallback`, (2) `"tui mua 20 gói"` loses `last_products` context, (3) `"20 gói rong nho"` skips `hard_pricing_cart` because `has_calc_intent` requires an explicit verb, and (4) `"20 gói rong nho"` gets hijacked by `DT28` (`"rong nho còn gọi là gì"`) due to diacritic-stripped homonym `"gói"` ↔ `"gọi"`.

**Architecture:**
1. Strip digit-prefixed quantity+unit phrases (`\b\d{1,3}\s*(?:QTY_UNITS_PATTERN)\b`) before distinctive-token overlap in `app/matcher.py` so unit `"goi"` never matches verb `"goi"` (`"gọi"`), and recognize concise `<qty> <unit>` purchase cues in `has_product_buy_browse_intent()`.
2. Add `start_order_from_cart()` in `app/order_flow.py` reusing `_apply_cart_to_state()` so `hard_pricing_cart` can store `order_state["pending_cart"]` (keeping `active=False`) and promote it seamlessly on short confirmations (`"ok"`, `"chốt"`, `"đặt luôn"`) or immediate contact/address messages.
3. In `app/engine.py`, allow `last_products` unit-aware recall for quantity-only buy messages (`"tui mua 20 gói"`) and allow concise `<qty> <unit> <product>` messages (`"20 gói rong nho"`) into `has_calc_intent` while blocking medical/dosage questions.

**Tech Stack:** Python 3.11, FastAPI, SQLite, RapidFuzz, Pytest (`python -m pytest`).

## Global Constraints

- **Run tests via `python -m pytest`:** Bare `pytest` fails `ModuleNotFoundError: No module named 'app'`.
- **Baseline:** `124 passed` (`python -m pytest -q -k "not test_00_real_workspace_stays_empty_shell"`). All `124` existing tests + new regression tests MUST pass.
- **Keep `hard_pricing_cart` non-active by default:** `order_state["active"]` MUST remain `False` right after `hard_pricing_cart` (only store `pending_cart` inside `order_state`), so price-check queries never trap customers inside `order_flow` or break existing `order_active is False` assertions.
- **Do not touch `static/` or `data/`.**

## Review Focus

1. **Dosage/usage questions with quantities must NOT trigger `hard_pricing_cart`:** Messages like `"uống 2 hũ yến 1 ngày được không"` or `"uống nhiều hơn 1 hũ mỗi ngày được không"` (`tests/test_end_to_end.py:1697`) must still go to medical/guardrail/QA, never cart pricing.
2. **Stale `pending_cart` expiry:** If a customer gets a cart quote and later switches to `handoff`, `trap_*`, or cancels (`"hủy"`, `"thôi"`), clear `order_state.pop("pending_cart", None)` so a random `"ok"` later does not revive an old cart.
3. **Ambiguous `last_products` quantity recall:** When `last_products` has multiple SKUs with the SAME unit (e.g., 3 yến `hũ` SKUs) and the user says `"tui mua 5 hũ"`, do NOT silently pick the wrong SKU — prompt them to choose among the recalled SKUs. Only auto-calculate when `len(unit_matched) == 1` (or `len(recalled) == 1`).
4. **Preserve genuine `DT28` (`"gọi"`) QA matching:** Stripping `\b\d{1,3}\s*(?:QTY_UNITS_PATTERN)\b` removes `"20 goi"` from `"20 goi rong nho"` while leaving `"goi"` intact in `"rong nho còn gọi là gì"` and `"vì sao gọi là nho biển"`, so genuine `DT28` queries still hit `DT28`.
5. **Direct address/contact after `hard_pricing_cart`:** Because `hard_pricing_cart` says `"Anh/chị chốt đơn nhắn em địa chỉ nhận hàng nhé!"`, if the user immediately replies with contact/address (e.g., `"Nguyễn Văn A, 0912345678, 335 Ngô Đến, Nha Trang"`) while `pending_cart` is set, promote `pending_cart` and feed `text` into `handle_order_step(...)` instead of returning `is_stray_address`.

---

# PHASE 1 — Matcher Homonym Fix, Order Cart Promotion, & Engine Quantity Handling

### Task 1: Fix `"gói"` ↔ `"gọi"` Homonym & Quantity-Unit Intent in `app/matcher.py`

**Files:**
- Modify: `app/matcher.py:299-330` (`_has_meaningful_qa_overlap`, `has_product_buy_browse_intent`)

**Interfaces:**
- Consumes: `EXPLICIT_QTY_RE`, `QTY_UNITS_PATTERN` from `app/pricing.py` (import `EXPLICIT_QTY_RE` at `app/matcher.py:10`).

- [ ] **Step 1: Strip digit-prefixed quantity+unit phrases in `_has_meaningful_qa_overlap(norm, cand)` (`app/matcher.py:299-316`)**
  - Before splitting `norm` into `norm_tokens`, compute `norm_clean = EXPLICIT_QTY_RE.sub(" ", norm)` (so `"20 goi rong nho"` becomes `"rong nho"`, eliminating the `"gói"` ↔ `"gọi"` collision while leaving `"rong nho con goi la gi"` untouched).
  - Keep `cand_distinct` extraction unchanged.
- [ ] **Step 2: Recognize concise `<qty> <unit>` in `has_product_buy_browse_intent(norm)` (`app/matcher.py:319-327`)**
  - Add usage/dosage exclusions to `info_rx`: `uong|an|ngay|may tuoi|duoc khong|tot khong|la gi|la sao`.
  - Return True if `(re.search(buy_rx, norm) or bool(EXPLICIT_QTY_RE.search(norm))) and not re.search(info_rx, norm)`.

---

### Task 2: Add `start_order_from_cart()` & Pending-Cart Confirmation Constant in `app/order_flow.py`

**Files:**
- Modify: `app/order_flow.py:33-49`, `app/order_flow.py:360-365`

**Interfaces:**
- Produces: `PENDING_CART_CONFIRM_EXACT: set[str]` (union of `STRICT_CONFIRM_EXACT` + `{"oke", "okie", "ok nha", "ok em", "ok shop", "chot luon", "lay luon", "dat", "vang", "da"}`).
- Produces: `start_order_from_cart(cart_items: list[dict[str, Any]], show_sku: bool = False) -> tuple[dict[str, Any], str]`.

- [ ] **Step 1: Export `PENDING_CART_CONFIRM_EXACT` right below `STRICT_CONFIRM_EXACT` (`L48`)**
- [ ] **Step 2: Add `start_order_from_cart(cart_items, show_sku=False)` right after `start_order_flow()` (`L363`)**
  - Initialize `state = {"active": True, "step": "name"}`.
  - Call `_apply_cart_to_state(state, cart_items)`.
  - Reuse the exact single/multi-item `intro` formatting from `start_order_flow` (`L339-358`, extracting a small shared helper `_format_order_start_intro(state, show_sku)` to avoid duplication) and return `state, intro + "Anh/chị cho em xin họ tên người nhận nhé?"`.

---

### Task 3: Wire `pending_cart`, Quantity-Only `last_products` Recall, & Direct `<qty> <unit> <product>` in `app/engine.py`

**Files:**
- Modify: `app/engine.py:47-56` (imports), `app/engine.py:887-915` (`pending_cart` promotion), `app/engine.py:1238-1265` (`cart_items` recall & `has_calc_intent`), `app/engine.py:1461-1470` (save `pending_cart`)

**Interfaces:**
- Consumes: `PENDING_CART_CONFIRM_EXACT`, `start_order_from_cart`, `_extract_qty_from_text` (or public `extract_qty_from_text`) from `app/order_flow.py`; `infer_product_unit`, `EXPLICIT_QTY_RE`, `QTY_UNITS_PATTERN` from `app/pricing.py`.

- [ ] **Step 1: Save `pending_cart` inside `hard_pricing_cart` (`app/engine.py:1461-1470`)**
  - Keep `order_state` inactive (`active` stays `False`/absent), and set:
    `order_state = {"active": False, "pending_cart": [{"sku": c["product"]["sku"], "qty": int(c["qty"])} for c in cart_items]}`.
  - When entering `handoff`, `trap_*`, or explicit cancel (`norm in CANCEL_WORDS`), clear `order_state.pop("pending_cart", None)`.
- [ ] **Step 2: Promote `pending_cart` on short confirmation or immediate contact/address (`app/engine.py:887-901`)**
  - Structure `L887` (`else:` when `not order_state.get("active")`) cleanly as `if pending_handled: ... elif promo_hit: ... else: ...` (do NOT reference `_short_circuit` here since `_short_circuit` is scoped to the inner `else:` starting at `L901`). Compute `show_sku = customer_wants_sku(text, norm_pc, products)` locally when handling `pending_cart`.
  - Resolve `pending_raw = order_state.get("pending_cart") or []` into `pending_items = [{"product": by_sku[it["sku"]], "qty": int(it["qty"])} for it in pending_raw if it.get("sku") in by_sku]` (where `by_sku = {p["sku"]: p for p in products}`).
  - If `pending_items`:
    - Normalize `norm_pc = normalize_text(text)`.
    - Case A — short confirmation (`norm_pc in PENDING_CART_CONFIRM_EXACT`):
      Call `order_state, reply = start_order_from_cart(pending_items, show_sku=show_sku)`; set `intent = "order_flow"`, `matched_level = "exact"`, `mode_used = "deterministic_state_machine"`, `cards = self._build_product_cards([c["product"] for c in pending_items])`, `last_products = [c["product"]["sku"] for c in pending_items[:6]]`, `pending_handled = True`.
    - Case B — immediate contact/address payload (`has_contact_payload(text)` or stray-address pattern `re.search(r"\d", norm_pc) and re.search(r"\b(?:phuong|quan|huyen|tinh|thanh pho|duong|ngo|hem|thon|xa|ap|kcn|so nha)\b", norm_pc)`):
      Promote via `order_state, _ = start_order_from_cart(pending_items, show_sku=show_sku)`, then immediately run `order_state, reply, order_saved = handle_order_step(user_id, text, order_state, products, self.db, dry_run=dry_run, defer_sheet_sync=True, promotions=promotions)` (handling GSheet sync if `order_saved`), set `intent = "order_flow"`, `matched_level = "exact"`, `mode_used = "deterministic_state_machine"`, `last_products = [c["product"]["sku"] for c in pending_items[:6]]`, `pending_handled = True`.
    - Case C — explicit cancel (`norm_pc in {"huy", "huy don", "thoi", "khong dat nua", "khong mua nua"}`): clear `order_state.pop("pending_cart", None)`, reply politely (`"Dạ không sao ạ, khi nào cần đặt hàng anh/chị cứ nhắn em nhé!"`), set `intent = "order_flow"`, `mode_used = "deterministic_guardrail"`, `pending_handled = True`.
- [ ] **Step 3: Quantity-only recall from `last_products` (`app/engine.py:1239-1264`)**
  - After `cart_items = parse_cart_items(text, products)` (`L1239`), if `not cart_items and has_explicit_qty and not is_explain_ask and not is_comparison and last_products`:
    - Check buy/take cue or bare `<qty> <unit>`: `bool(re.search(r"\b(?:mua|lay|dat|chot|cho|them|tinh)\b", norm)) or len(norm.split()) <= 4`.
    - Exclude usage/dosage cues: `not re.search(r"\b(?:uong|an|ngay|bao quan|tac dung|may tuoi|bao lau|tot khong|duoc khong)\b", norm)`.
    - Look up `recalled = [by_sku[s] for s in last_products if s in by_sku]`.
    - Extract unit word from `EXPLICIT_QTY_RE.search(norm)` and quantity `qty_val`. Filter `unit_matched = [p for p in recalled if normalize_text(infer_product_unit(p["name"])) == unit_tok]` (if any); choose `pool = unit_matched or recalled`.
    - If `len(pool) == 1` and `qty_val`: set `cart_items = [{"product": pool[0], "qty": qty_val}]` and `matched_prods = [pool[0]]`.
    - If `len(pool) > 1` (ambiguous multi-SKU with same unit): set `matched_prods = pool[:4]` so the engine lists the recalled candidates with prices and asks which SKU to pick (rather than falling into `deterministic_fallback`).
- [ ] **Step 4: Allow concise direct `<qty> <unit> <product>` in `has_calc_intent` (`app/engine.py:1249-1256`)**
  - Define `is_usage_or_dosage = bool(re.search(r"\b(?:uong|an|ngay|bao quan|tac dung|may tuoi|bao lau|tot khong|duoc khong)\b", norm))`.
  - Allow `has_calc_intent` to also be `True` when `has_explicit_qty and not is_explain_ask and not is_usage_or_dosage and len(cart_items) >= 1 and len(norm.split()) <= 8` (covers `"20 gói rong nho"`, `"5 hũ yến đường phèn"` without breaking dosage questions).
- [ ] **Step 5: Phase 1 Verification**
  Run:
  ```powershell
  python -m pytest tests/test_accuracy_regressions.py tests/test_end_to_end.py tests/test_order_catalog_root_regressions.py tests/test_round1_regressions.py tests/test_round2_regressions.py -v
  ```
  Expected: All pass (excluding `test_00_real_workspace_stays_empty_shell` if running full `test_end_to_end.py` — run with `-k "not test_00_real_workspace_stays_empty_shell"`).

---

# PHASE 2 — Regression Tests & End-to-End Verification

### Task 4: Add 4-Turn Conversation Regression Test in `tests/test_accuracy_regressions.py`

**Files:**
- Modify: `tests/test_accuracy_regressions.py` (append `test_06_cart_ok_qty_recall_and_homonym_goi_vs_goi`)

**Interfaces:**
- Consumes: `accuracy_client`, `_ask`, `main_mod.db`.

- [ ] **Step 1: Add `test_06_cart_ok_qty_recall_and_homonym_goi_vs_goi(accuracy_client)`**
  - Seed `DT-RT100` (`Okinawa - Rong nho tách nước (Gói zip 100g)`, `77000`), `DT-RH100`, `DT-RH240`, and `DT28` (`Rong nho hay còn được gọi là gì?`, exact: `rong nho còn gọi là gì|...`, answer: `Được gọi là "nho biển" (Sea Grapes) do có hình dạng chùm tròn giống quả nho.`) on `main_mod.db`.
  - Note: Use `dry_run=False` helper (`client.post("/api/chat", json={"user_id": uid, "message": msg})`) for multi-turn session state persistence (`order_state`, `last_products`)!
  - Assert **Flow A (Cart → `"ok"` promotes to `order_flow`)**:
    1. Turn 1: `"tôi  mua 20 gói rong nho tách nước"` → `intent == "hard_pricing_cart"`, `order_active is False`, `"1.540.000"` in reply.
    2. Turn 2: `"ok"` → `intent == "order_flow"`, `order_active is True`, `"chưa có thông tin khớp"` not in reply, asks for recipient name (`"họ tên"` in reply.lower()).
  - Assert **Flow B (Cart → `"tui mua 20 gói"` recalls `last_products`)**:
    1. Turn 1 (fresh user): `"tôi  mua 20 gói rong nho tách nước"` → `hard_pricing_cart`.
    2. Turn 2: `"tui mua 20 gói"` → `intent == "hard_pricing_cart"`, `"1.540.000"` in reply, `mode_used != "deterministic_fallback"`.
  - Assert **Flow C (Direct `"20 gói rong nho"` calculates cart & never triggers `DT28` `"nho biển"`)**:
    1. Fresh user: `"20 gói rong nho"` → `intent == "hard_pricing_cart"`, `"1.540.000"` in reply, `"nho biển"` not in reply.lower().
  - Assert **Flow D (Genuine `DT28` still works & dosage question does NOT trigger cart)**:
    1. `"rong nho còn gọi là gì"` → `"nho biển"` in reply.lower().
    2. `"uống 2 hũ yến 1 ngày được không"` → `intent != "hard_pricing_cart"`.

- [ ] **Step 2: Run full verification suite**
  Run:
  ```powershell
  python -m pytest tests/test_accuracy_regressions.py -v
  python -m pytest -q -k "not test_00_real_workspace_stays_empty_shell"
  ```
  Expected: `test_accuracy_regressions.py` passes `6/6`; full filtered suite passes (`125 passed`).
