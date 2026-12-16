# Consultative Sales Upsell & 1-Tap Acceptance Implementation Plan

> **For agentic workers:** Execute Phase 1 then Phase 2 strictly in order. Run each phase's verification command before advancing. Keep diffs minimal and localized to `app/pricing.py`, `app/order_flow.py`, `app/engine.py`, and `tests/test_consultative_upsell.py`.

**Goal:** Upgrade SKU promo suggestions from robotic hints into a consultative sales flow across all 4 touchpoints (cart quote, order opener, mid-order total/promo side-question, confirmation summary) with value framing (extra cost, gift value, total received, effective unit price), smart threshold (`need <= 2` or `progress >= 60%`, including next tier `11→12`), 1-tap acceptance (`ok`/`lên luôn`/`thêm 1 gói`), and non-canceling decline (`upsell_declined`).

**Architecture:** `app/pricing.py` computes structured upsell offers (`build_sku_upsell_offer`, `format_upsell_pitch`) and attaches them to `calculate_cart()`. `app/order_flow.py` renders the consultative pitch on order open and confirmation, tracks `pending_upsell` and `upsell_declined` inside `order_state`, and processes 1-tap accepts, relative `+N` additions, and safe declines via `_try_handle_pending_upsell()`. `app/engine.py` wires the consultative pitch into `_format_cart_reply()`, `_answer_side_question()`, and `pending_cart` (`"lên luôn"` / `"thêm 1 gói"`), while shielding upsell declines from `cancel_now`.

**Tech Stack:** Python 3.10+, FastAPI, SQLite, `pytest`.

## Global Constraints
- Run tests via `python -m pytest` (bare `pytest` fails with `ModuleNotFoundError: No module named 'app'`).
- Baseline: `169 passed` (`python -m pytest -q -k "not test_00_real_workspace_stays_empty_shell"`). All `169` existing tests + `5` new tests (`174 passed`) MUST pass.
- Preserve `"lấy thêm {need} {unit_lbl}"` substring in `format_upsell_pitch()` and `calculate_cart()["promo_hints"]` (required by `tests/test_qty_disambiguation_and_promo_inquiry.py:181` and `tests/test_sku_channel_and_promos.py:244`).
- Preserve `"Anh/chị cho em xin họ tên người nhận nhé?"` at the end of order opener, and preserve `"ok"` / `"Xác nhận"` meaning at `step == "confirm"` and `pending_cart` (bare `"ok"` at `confirm`/`pending_cart` MUST NOT be hijacked into upsell).
- Do NOT touch `static/`, `data/`, `app/main.py`, `app/database.py`, `app/sheets_sync.py`, `app/matcher.py`, `app/pronoun.py`, or `app/llm_client.py`.

## Review Focus
1. **Relative `"thêm 1 gói"` addition vs overwrite:** Saying `"thêm 1 gói"` or `"lấy thêm 1 gói"` when `current_qty == 5` MUST set `quantity = 6` (not `1`).
2. **Safe decline without cancelling:** Saying `"thôi giữ 5 gói thôi không cần thêm"` or `"không cần"` when `pending_upsell` is active MUST keep `order_active is True`, set `upsell_declined = True`, clear `pending_upsell`, and suppress upsell pitches for the rest of that order.
3. **Confirm-step safety:** At `step == "confirm"`, bare `"Xác nhận"` or `"ok"` MUST place the existing order (never auto-bump quantity); only explicit upsell phrases (`"lên 6 gói"`, `"lên luôn"`, `"thêm 1 gói"`, `"áp quà"`) upgrade quantity.
4. **Far-from-milestone restraint:** For `1/7` (`need=6`, `progress=14%`), `is_hot=False` — do NOT pitch upsell at order open or confirm; on cart/promo inquiry show only a light 1-line CTKM note.
5. **Next-tier upsell (`11 → 12` for `Mua 6 tặng 1`):** `11` receives 1 gift (`6→1`) and is `1` away (`91.7%` toward 2nd milestone); `build_sku_upsell_offer` must detect `is_next_tier=True`, `need=1`, `target_qty=12`, `target_earned_gifts=2`, `total_received=14`, `effective_unit_price=66000`.

---

## Phase 1: Pricing Upsell Engine, Order-Flow 1-Tap & Engine Touchpoints

### Task 1: Add `build_sku_upsell_offer()` & `format_upsell_pitch()` in `app/pricing.py`

**Files:**
- Modify: `app/pricing.py:385-445`

**Interfaces:**
- Produces in `app/pricing.py`:
  - `build_sku_upsell_offer(product: dict[str, Any], qty: int, promotions: dict[str, Any] | None) -> dict[str, Any] | None`
  - `format_upsell_pitch(offer: dict[str, Any], *, cta_mode: str = "question") -> str`
  - `calculate_cart()` lines include `"upsell_offer": offer` and top-level dict includes `"upsell_offers": list[dict[str, Any]]`.

- [ ] **Step 1: Implement `build_sku_upsell_offer(product, qty, promotions)`**
  - Check `rule = get_sku_promo(product.get("sku", ""), promotions)`; return `None` if no rule or `buy_qty < 1` or `free_qty < 1` or `qty < 1`.
  - If `qty < buy_qty`: `need = buy_qty - qty`, `progress = qty / buy_qty`, `is_next_tier = False`.
  - Else if `qty % buy_qty != 0`: `rem = qty % buy_qty`, `need = buy_qty - rem`, `progress = rem / buy_qty`, `is_next_tier = True`.
  - Else (`qty % buy_qty == 0`): return `None`.
  - Compute:
    - `unit_price = int(product.get("retail_price") or 0)`
    - `unit_label = infer_product_unit(str(product.get("name") or ""))`
    - `gift_type = str(rule.get("gift_type") or "same_sku").strip().lower()`
    - `gift_unit = str(rule.get("gift_unit") or "gói cùng loại").strip()`
    - `is_hot = (need <= 2) or (progress >= 0.6)`
    - `target_qty = qty + need`
    - `extra_cost = need * unit_price`
    - `target_subtotal = target_qty * unit_price`
    - `target_earned_gifts = (target_qty // buy_qty) * free_qty`
    - `gift_value = free_qty * unit_price if gift_type == "same_sku" else 0`
    - `total_received = target_qty + target_earned_gifts if gift_type == "same_sku" else target_qty`
    - `effective_unit_price = round(target_subtotal / total_received) if (gift_type == "same_sku" and total_received > 0) else unit_price`
  - Return dict with all above keys + `sku`, `product_name`, `current_qty`, `buy_qty`, `free_qty`, `need`, `progress`, `is_hot`, `is_next_tier`, `gift_type`, `gift_unit`.

- [ ] **Step 2: Implement `format_upsell_pitch(offer, *, cta_mode="question")`**
  - When `not offer["is_hot"]`:
    - `gift_desc = offer["gift_unit"] if offer["gift_type"] == "bonus_item" else f"{offer['unit_label']} cùng loại"`
    - Return `f"CTKM hiện có: mua {offer['buy_qty']} tặng {offer['free_qty']} {gift_desc} (nếu lấy thêm {offer['need']} {offer['unit_label']} sẽ đủ mốc quà tặng ạ)."`
  - When `offer["is_hot"]`:
    - Build persuasive value body:
      - If `gift_type == "bonus_item"`:
        `f"Tiếc quá anh/chị đang lấy {offer['current_qty']} {offer['unit_label']}, chỉ cần lấy thêm {offer['need']} {offer['unit_label']} (+{format_vnd(offer['extra_cost'])}, tổng {format_vnd(offer['target_subtotal'])}) là đủ mốc mua {offer['buy_qty']} tặng {offer['free_qty']} {offer['gift_unit']} (nhận ngay {offer['target_earned_gifts']} {offer['gift_unit']}) ạ!"`
      - Elif `offer["is_next_tier"]`:
        `f"Đơn {offer['current_qty']} {offer['unit_label']} của anh/chị sát mốc ưu đãi tiếp theo rồi ạ, chỉ cần lấy thêm {offer['need']} {offer['unit_label']} (+{format_vnd(offer['extra_cost'])}, tổng {format_vnd(offer['target_subtotal'])}) là được tặng tổng cộng {offer['target_earned_gifts']} {offer['unit_label']} miễn phí — nhận đủ {offer['total_received']} {offer['unit_label']} tính ra chỉ còn {format_vnd(offer['effective_unit_price'])}/{offer['unit_label']} ạ!"`
      - Else (`same_sku`, Tier 1):
        `f"Tiếc quá anh/chị đang lấy {offer['current_qty']} {offer['unit_label']}, chỉ cần lấy thêm {offer['need']} {offer['unit_label']} (+{format_vnd(offer['extra_cost'])}, tổng {format_vnd(offer['target_subtotal'])}) là được tặng ngay {offer['free_qty']} {offer['unit_label']} trị giá {format_vnd(offer['gift_value'])} — nhận đủ {offer['total_received']} {offer['unit_label']} tính ra chỉ còn {format_vnd(offer['effective_unit_price'])}/{offer['unit_label']} ạ!"`
    - Append CTA by `cta_mode`:
      - `"question"`: `f" Anh/chị có muốn em lên luôn {offer['target_qty']} {offer['unit_label']} nhận ưu đãi không?"`
      - `"confirm"`: `f" Anh/chị nhắn 'lên {offer['target_qty']} {offer['unit_label']}' để nhận thêm quà, hoặc nhắn 'Xác nhận' để chốt đơn {offer['current_qty']} {offer['unit_label']} hiện tại nhé!"`
      - `"cart"`: `f" Anh/chị có muốn lên luôn {offer['target_qty']} {offer['unit_label']} không (nhắn 'lên {offer['target_qty']} {offer['unit_label']}' để áp quà, hoặc nhắn 'ok' / địa chỉ để chốt đơn hiện tại nhé)?"`
      - `"none"`: `""`.

- [ ] **Step 3: Wire `build_sku_upsell_offer` into `calculate_cart()` (`L402-L443`)**
  - Compute `offer = build_sku_upsell_offer(p, qty, promotions)`; keep `line_hint` / `promo_hints` populated when `offer` is not `None`, and attach `"upsell_offer": offer` + `"upsell_offers": [o for o in ... if o]`.

---

### Task 2: Wire Upsell Touchpoints, 1-Tap Accept & Safe Decline in `app/order_flow.py` & `app/engine.py`

**Files:**
- Modify: `app/order_flow.py:10-20`, `app/order_flow.py:245-270`, `app/order_flow.py:320-435`, `app/order_flow.py:1010-1280`
- Modify: `app/engine.py:64-82`, `app/engine.py:180-198`, `app/engine.py:485-505`, `app/engine.py:963-975`, `app/engine.py:1100-1158`, `app/engine.py:1650-1690`

**Interfaces:**
- Produces in `app/order_flow.py`:
  - `is_upsell_decline(norm: str, pending_upsell: dict[str, Any] | None = None) -> bool`
  - `is_upsell_accept(norm: str, step: str, pending_upsell: dict[str, Any] | None = None) -> int | None` (returns target quantity or `None`)

- [ ] **Step 1: Add upsell helpers, opener pitch, confirm pitch & 1-tap handler in `app/order_flow.py`**
  - Import `build_sku_upsell_offer`, `format_upsell_pitch` from `app.pricing`.
  - Add `_attach_hot_upsell_for_state(state, promotions)` -> returns hot offer if `not state.get("upsell_declined")` and single-SKU (or primary item) has `is_hot=True`, storing `state["pending_upsell"]`; otherwise pops `pending_upsell` and returns `None`.
  - Update `_format_order_start_intro()` (`L335-L345`): if hot offer exists, append `format_upsell_pitch(offer, cta_mode="question") + "\n\n"` after subtotal intro.
  - Update `_format_confirm_message()` (`L250-L266`): pass `promotions` to `_attach_hot_upsell_for_state(state, promotions)`; if hot offer exists, insert `format_upsell_pitch(offer, cta_mode="confirm")` and shorten footer to `"Anh/chị có thể sửa thông tin (vd: 'sửa sđt ...', 'sửa địa chỉ ...') hoặc nhắn 'Hủy' nếu chưa chốt nhé!"` (only when hot offer already provides the `'Xác nhận'` CTA).
  - Implement `is_upsell_decline(norm, pending_upsell)` (matches `thoi giu`, `thoi khong can`, `thoi ko can`, `thoi khoi`, `thoi lay <current>`, `khong can`, `ko can`, `k can`, `khong them`, `ko them`, `giu nguyen`, `giu <current>`, `khong len`, `ko len`, `khoi len`, `khoi them`, `khong lay them`; returns `False` for `"huy"`, `"huy don"`, `"khong dat nua"`, `"khong mua nua"`).
  - Implement `is_upsell_accept(norm, step, pending_upsell)`:
    - Relative `"them N"` (`re.search(r"\bthem\s+(\d{1,3})\b", norm)`): returns `current_qty + int(m.group(1))`.
    - Explicit `"len N"` (`re.search(r"\blen(?:\s+luon)?\s+(\d{1,3})\b", norm)`): returns `int(m.group(1))` if `> current_qty`.
    - Explicit phrases (`len luon`, `len di`, `them di`, `ok len`, `co len`, `cho len`, `ap qua`, `nhan uu dai`, `len luon di`): returns `target_qty`.
    - Short affirmatives (`ok`, `oke`, `okie`, `ok em`, `ok nha`, `co`, `co em`, `co chu`, `duoc`, `duoc em`, `duoc day`, `duoc nha`, `chot luon`, `u`, `vang`, `da co`): ONLY when `step in {"name", "phone", "address"}` (returns `target_qty`).
  - Implement `_try_handle_pending_upsell(text, norm, state, promotions)` inside `handle_order_step()` right after `choose_product` and BEFORE `CANCEL_WORDS` check (if `is_upsell_decline(...)` is True, bypass `CANCEL_WORDS`!) and BEFORE `_try_mid_flow_edit`:
    - On decline: `state["upsell_declined"] = True`, `state.pop("pending_upsell", None)`, return `"Dạ vâng em giữ nguyên {qty} {unit_label} cho anh/chị ạ!\n\n"` + (`_format_confirm_message(state, promotions=promotions)` if `step == "confirm"` else `side_question_reminder(state)`).
    - On accept: update `state["quantity"] = new_qty` (+ `items[0]["quantity"]` if `items`), `state["total_price"] = _state_total(state)`, `state.pop("pending_upsell", None)`, compute unlocked gift text, reply `"Dạ tuyệt vời ạ! Em đã lên {new_qty} {unit_label} {name} (tổng {subtotal}, {gift_note}) cho anh/chị rồi nhé!\n\n"` + (`_format_confirm_message` if `step == "confirm"` else `side_question_reminder(state)`).
    - On neither accept nor decline: `state.pop("pending_upsell", None)` and fall through normally.
  - Also in `_try_mid_flow_edit` (`app/order_flow.py`): when user says `"them N"` / `"lay them N"` (`re.search(r"\bthem\s+\d{1,3}\b", norm)`), add `qty` to `current_qty` instead of overwriting `quantity = qty`.

- [ ] **Step 2: Wire upsell into `app/engine.py` (`_format_cart_reply`, `_answer_side_question`, `cancel_now`, `pending_cart`)**
  - Import `format_upsell_pitch` from `app.pricing` and `is_upsell_decline` from `app.order_flow`.
  - In `_format_cart_reply` (`L189-L190`): if `ln.get("upsell_offer")` exists, replace `+ Gợi ý: ...` with `format_upsell_pitch(offer, cta_mode="cart")` (when `offer["is_hot"]`) or `format_upsell_pitch(offer, cta_mode="none")` (when not hot).
  - In `cancel_now` (`L966`): add `and not (order_state.get("pending_upsell") and is_upsell_decline(norm_order, order_state["pending_upsell"]))`.
  - In `_answer_side_question()` (`L490-L500`): when `not order_state.get("upsell_declined")` and `calc.get("upsell_offers")` has an offer, pick the first hot offer (or first non-hot offer); if hot, store `order_state["pending_upsell"]` and append `"\n\n" + format_upsell_pitch(offer, cta_mode="question")`; if not hot, append `"\n- " + format_upsell_pitch(offer, cta_mode="none")` (instead of dry `- Gợi ý ưu đãi: ...`).
  - In `hard_pricing_cart` (`pending_cart` save): if `cart_calc.get("upsell_offers")` has a hot offer, store `order_state["pending_upsell"]` alongside `pending_cart`. In block `1d` (`pending_cart` handler), if `order_state.get("pending_upsell")` and `norm_pc` matches explicit upsell (`len luon`, `len <target>`, `them <need>`, `them <N> <unit>`), upgrade `pending_items[0]["qty"]`, recalculate `calculate_cart`, update `pending_cart`, and return the upgraded cart quote!

- [ ] **Step 3: Phase 1 Verification**
  Run:
  ```powershell
  python -m pytest tests/test_qty_disambiguation_and_promo_inquiry.py tests/test_sku_channel_and_promos.py tests/test_flexible_checkout_conversational.py tests/test_checkout_flow_ux.py tests/test_accuracy_regressions.py -v
  ```
  Expected: All PASS.

---

## Phase 2: Consultative Upsell Regression Tests & Full Suite

### Task 3: Add `tests/test_consultative_upsell.py`

**Files:**
- Create: `tests/test_consultative_upsell.py`

- [ ] **Step 1: Write 5 focused regression tests covering all Review Focus items**
  1. `test_upsell_value_math_tier1_and_next_tier_and_far_threshold`: verifies `5/6` Rong nho (`extra_cost=77000`, `target_subtotal=462000`, `gift_value=77000`, `total_received=7`, `effective_unit_price=66000`), `11/12` next tier (`is_next_tier=True`, `target_earned_gifts=2`, `total_received=14`, `effective_unit_price=66000`), `6/6` -> `None`, and `1/7` Yến hũ -> `is_hot=False`.
  2. `test_mid_order_side_question_upsell_and_one_tap_accept`: reproduces `"cho anh đặt 5 gói rong nho"` -> `"tổng của anh bao nhiêu anh được nhận ưu đãi gì kh"` (verifies `462.000`, `66.000`, `7 gói`) -> `"ok em"` upgrades to `quantity == 6` (`462.000đ`, `tặng 1 gói`), keeps `step == "name"`; also verifies `"thêm 1 gói"` adds `5 → 6` (not `1`).
  3. `test_upsell_decline_does_not_cancel_order_and_stops_nagging`: `"cho anh đặt 5 gói rong nho"` -> `"thôi giữ 5 gói thôi không cần thêm"` keeps `order_active is True`, `quantity == 5`, `upsell_declined is True`, and reaching `confirm` shows NO upsell pitch.
  4. `test_confirm_step_upsell_distinguishes_upgrade_vs_confirm`: at `step == "confirm"` with 5 gói, `"lên 6 gói"` upgrades to `6` (`462.000đ`, `tặng 1 gói`) at `confirm`; fresh user typing `"Xác nhận"` places the 5-gói order (`385.000đ`).
  5. `test_cart_quote_upsell_and_one_tap_upgrade_before_checkout`: `"tính giúp anh 5 gói rong nho"` shows consultative pitch; `"lên luôn"` recalculates cart to `6 gói` (`462.000đ` + `tặng 1 gói`) with `order_active is False`.

- [ ] **Step 2: Phase 2 & Final Verification**
  Run:
  ```powershell
  python -m pytest tests/test_consultative_upsell.py -v
  python -m pytest -q -k "not test_00_real_workspace_stays_empty_shell"
  ```
  Expected: `test_consultative_upsell.py` passes `5/5`; full filtered suite passes (`174 passed`). Report `git diff --stat` and test results.
