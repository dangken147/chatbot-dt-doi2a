# Proxy/Gift Order Isolation & Cross-Turn Checkout Pronoun Softening Plan

> **For agentic workers:** Execute Phase 1 then Phase 2 strictly in order. Run each phase's verification command before advancing. Keep diffs minimal and localized to `app/pronoun.py`, `app/order_flow.py`, `app/engine.py`, and `tests/test_proxy_order_and_checkout_pronoun.py`.

**Goal:** Prevent proxy/gift orders ("đặt hộ / mua biếu người thân") from leaking the recipient's name, gender, or address region onto the buyer's session, block 3rd-person recipient phrases (`"ship cho chú Hùng"`, `"giao cho chị Lan"`) from hijacking Tier-1 pronoun detection, clarify completion copy for proxy orders, and soften repeated `"Anh/chị"` → `"Mình"` across consecutive intermediate checkout steps when buyer pronoun is unknown.

**Architecture:** `app/pronoun.py` adds 3rd-person recipient noise filtering, `detect_proxy_order_signal(text)`, and `soften_first_subject` support in `apply_pronoun()`. `app/order_flow.py` persists `state["is_proxy_order"] = True` when proxy/gift signals appear and adjusts the final confirmation copy when `is_proxy_order` is `True`. `app/engine.py` tracks `was_order_active` + `recent_proxy` across turns, withholds recipient `customer_name` / `address` from `resolve_pronoun` / `resolve_region` during proxy orders, and enables `soften_first_subject=True` only on ongoing intermediate checkout steps (`phone`, `address`, `quantity`) when `customer_pronoun == ""`.

**Tech Stack:** Python 3.10+, FastAPI, SQLite, `pytest`.

## Global Constraints
- Run tests via `python -m pytest` (bare `pytest` fails with `ModuleNotFoundError: No module named 'app'`).
- Baseline: `161 passed` (`python -m pytest -q -k "not test_00_real_workspace_stays_empty_shell"`). All `161` existing tests + `4` new tests (`165 passed`) MUST pass.
- Preserve existing self-order behavior: `"Đặt hàng SP-01"` → `"Trần Văn Nam"` MUST still upgrade `customer_pronoun` to `"anh"` (`tests/test_end_to_end.py:1032-1037` and `tests/test_pronoun_formal_and_soften.py:138-140`).
- Preserve Turn-1 order opening `"Anh/chị cho em xin họ tên người nhận nhé?"` (`soften_first_subject` is ONLY enabled when `was_order_active` is `True` and `order_state.get("step") in {"phone", "address", "quantity"}` and `not customer_pronoun`).
- Preserve 1st-person object pronoun detection (`"ship cho chị nhé"` → `"chị"`, `"giao cho anh ở Nha Trang"` → `"anh"`).
- Do NOT touch `static/`, `data/`, `app/main.py`, `app/database.py`, `app/sheets_sync.py`, `app/matcher.py`, or `app/llm_client.py`.

## Review Focus
1. **3rd-person recipient vs 1st-person buyer:** `"Ship cho chú Hùng ở Nha Trang"`, `"Giao cho chị Lan sđt 0912345678"`, `"Đặt hộ bác mình 2 hộp"`, `"Mua tặng cô ruột"` must return `""` from `detect_pronoun_from_text()`, while `"Ship cho chị nhé"` → `"chị"` and `"Giao cho anh ở Nha Trang"` → `"anh"`.
2. **Proxy/gift buyer isolation:** Buyer in Sài Gòn ordering `"mua yến biếu mẹ"` for `"Nguyễn Thị Lan"` at `"15 Cầu Giấy, Hà Nội"` must keep `customer_pronoun == "anh/chị"` (not `"chị"`) and `customer_region == "nam"` (not `"bac"`), and final saved reply must say `cho người nhận (Nguyễn Thị Lan)`.
3. **Formal `"tôi"` proxy order:** Buyer saying `"Tôi muốn đặt 1 hộp SP-01 tặng mẹ"` and entering `"Nguyễn Thị Lan"` must stay `"quý khách"` (not overwritten to `"chị"`).
4. **Cross-turn checkout softening without breaking Turn-1:** In multi-turn un-gendered checkout (`name` → `phone` → `address` → `skip` → `ward`), Turn 1 keeps `"Anh/chị cho em xin họ tên"`, intermediate turns (`phone`, `address`, `quantity`) soften subject `"Anh/chị"` → `"Mình"`, and `confirm` keeps 1 polite `"anh/chị"` in header + `"Mình"` in footer.

---

## Phase 1: Pronoun Filters, Proxy Order Isolation & Cross-Turn Softening

### Task 1: Expand 3rd-Person Noise Guards, Add `detect_proxy_order_signal()` & `soften_first_subject` in `app/pronoun.py`

**Files:**
- Modify: `app/pronoun.py:15-30`, `app/pronoun.py:220-295`

**Interfaces:**
- Produces in `app/pronoun.py`:
  - `detect_proxy_order_signal(text: str) -> bool`
  - `apply_pronoun(reply: str, pronoun: str, region: str = "", *, soften_first_subject: bool = False) -> str`

- [ ] **Step 1: Expand `_NOISE_PHRASES_RE` (`app/pronoun.py:16-28`)**
  - Add alternatives inside `_NOISE_PHRASES_RE` to strip 3rd-person proxy/recipient phrases before Tier-1 matching:
    - `r"(?:đặt|mua|lấy|nhận|gửi|ship|giao)\s+(?:hộ|giùm|dùm)\s+(?:cho\s+)?(?:anh|chị|cô|chú|bác)"`
    - `r"(?:anh|chị|cô|chú|bác)\s+(?:mình|tôi|tui|em|tớ|ruột|họ|vợ|chồng|bạn|đồng\s+nghiệp)"`
    - `r"(?:người\s+nhận|tên\s+người\s+nhận)\s*(?:là|:)?\s*(?:anh|chị|cô|chú|bác)"`
    - `r"(?:cho|giao|ship|gửi|tặng|biếu)\s+(?:cho\s+)?(?:anh|chị|cô|chú|bác)\s+(?!(?:nhé|nha|ạ|với|xem|luôn|ngay|đi|nhỉ|hen|nghen|giùm|dùm|ở|tại|về|ra|vào|vô|nhận|kiểm|chốt|đặt|lấy|mua|hỏi|cần|muốn)\b)[a-zà-ỹđ]{2,}"`

- [ ] **Step 2: Add `detect_proxy_order_signal(text: str) -> bool`**
  - Define `_PROXY_ORDER_RE` matching:
    1. `\b(?:đặt|mua|nhận|giao|lấy|gửi|ship)\s+(?:hộ|giùm|dùm)\b`
    2. `\b(?:mua|đặt|gửi)\s+(?:làm\s+)?(?:quà\s+)?(?:tặng|biếu)\b|\b(?:quà\s+(?:tặng|biếu)|biếu\s+(?:tặng|mẹ|má|bố|ba|ông|bà|cô|chú|bác|sếp|người\s+thân))\b`
    3. `\b(?:giao|ship|gửi|đặt|mua)\s+(?:hàng\s+|đơn\s+|quà\s+)?(?:về\s+|ra\s+|vô\s+|vào\s+)?cho\s+(?:mẹ|má|bố|ba|ông|bà|vợ|chồng|con|bạn|sếp|khách|người\s+thân|người\s+nhà|gia\s+đình)\b`
    4. `^\s*(?:người\s+nhận\s*[:\-]?\s*)?(?:cô|chú|bác|ông|bà|mẹ|má|bố|ba)\s+[a-zà-ỹđ]{2,}`
  - Return `bool(_PROXY_ORDER_RE.search((text or "").strip().lower()))`.

- [ ] **Step 3: Support `soften_first_subject` in `_soften_repeated_anh_chi()` and `apply_pronoun()`**
  - Update `_soften_repeated_anh_chi(reply: str, *, include_first: bool = False) -> str`: only skip `seen == 1` when `not include_first`; keep all existing prefix/suffix subject-position guards unchanged.
  - Update `apply_pronoun(reply: str, pronoun: str, region: str = "", *, soften_first_subject: bool = False) -> str`: when `p not in VALID_PRONOUNS`, return `_soften_repeated_anh_chi(reply, include_first=soften_first_subject)`.

---

### Task 2: Persist `is_proxy_order` in `app/order_flow.py` & Isolate Buyer State in `app/engine.py`

**Files:**
- Modify: `app/order_flow.py:15-20`, `app/order_flow.py:348-356`, `app/order_flow.py:1010-1020`, `app/order_flow.py:1162-1182`, `app/order_flow.py:1325-1335`
- Modify: `app/engine.py:80-85`, `app/engine.py:802-816`, `app/engine.py:1006-1022`, `app/engine.py:1060-1146`, `app/engine.py:2408-2416`

**Interfaces:**
- Consumes: `detect_proxy_order_signal`, `apply_pronoun(..., soften_first_subject=...)` from `app/pronoun.py`.

- [ ] **Step 1: Set `state["is_proxy_order"]` and proxy completion copy in `app/order_flow.py`**
  - Import `detect_proxy_order_signal` from `app.pronoun`.
  - In `start_order_flow()` (`L351`): if `detect_proxy_order_signal(text)`, set `state["is_proxy_order"] = True`.
  - In `handle_order_step()` (`L1017`): if `detect_proxy_order_signal(text)`, set `state["is_proxy_order"] = True`.
  - At `step == "name"` (`L1178`) when `state["customer_name"] = name`: if `detect_proxy_order_signal(name)`, set `state["is_proxy_order"] = True`.
  - At order completion (`L1329`):
    - If `state.get("is_proxy_order")`:
      `f"Nhân viên {brand} sẽ sớm liên hệ số {saved['phone']} để xác nhận giao hàng cho người nhận ({saved['customer_name']}) ạ!"`
    - Else: keep existing `f"Nhân viên {brand} sẽ sớm liên hệ số {saved['phone']} để xác nhận giao hàng cho anh/chị ạ!"`.

- [ ] **Step 2: Isolate buyer pronoun/region and enable `soften_first_subject` in `app/engine.py`**
  - Import `detect_proxy_order_signal` from `app.pronoun`.
  - In `_chat_impl` (`L804-815`):
    - `was_order_active = bool(order_state.get("active"))`
    - `recent_proxy = bool(order_state.get("is_proxy_order")) or detect_proxy_order_signal(text) or any(detect_proxy_order_signal(m.get("content", "")) for m in history[-6:] if m.get("role") == "user")`
    - If `order_state.get("active")` and `recent_proxy`: `order_state["is_proxy_order"] = True`.
    - Pass `customer_name if recent_proxy else (customer_name or order_state.get("customer_name", ""))` to initial `resolve_pronoun(...)`.
  - After `start_order_flow` / `start_order_from_cart` / `handle_order_step` (`L1008-1016`, `L1065`, `L1111`, `L1132`):
    - Propagate `if recent_proxy and order_state.get("active"): order_state["is_proxy_order"] = True`.
    - At `L1008-1016`: only call `resolve_pronoun(customer_pronoun, "", order_state.get("customer_name", ""))` and `resolve_region(customer_region, order_state.get("address", ""))` when `not order_state.get("is_proxy_order")`.
  - At `L2412`:
    - `soften_checkout_turn = bool(not customer_pronoun and was_order_active and intent == "order_flow" and order_state.get("step") in {"phone", "address", "quantity"})`
    - `reply = apply_pronoun(reply, customer_pronoun, customer_region, soften_first_subject=soften_checkout_turn)`.

- [ ] **Step 3: Phase 1 Verification**
  Run:
  ```powershell
  python -m pytest tests/test_end_to_end.py -k "pronoun or region" -v
  python -m pytest tests/test_pronoun_formal_and_soften.py tests/test_checkout_flow_ux.py -v
  ```
  Expected: All PASS.

---

## Phase 2: Automated Regression Tests & Full Suite

### Task 3: Add `tests/test_proxy_order_and_checkout_pronoun.py`

**Files:**
- Create: `tests/test_proxy_order_and_checkout_pronoun.py`

- [ ] **Step 1: Write 4 focused tests covering every Review Focus item**
  1. `test_third_person_recipient_phrases_do_not_hijack_buyer_pronoun`: verifies `"Ship cho chú Hùng ở Nha Trang"`, `"Giao cho chị Lan sđt 0912345678"`, `"Đặt hộ bác mình 2 hộp"`, `"Mua tặng cô ruột"` return `""` from `detect_pronoun_from_text`, while `"Ship cho chị nhé"` -> `"chị"` and `"Giao cho anh ở Nha Trang"` -> `"anh"`.
  2. `test_proxy_gift_order_does_not_adopt_recipient_gender_or_region`: buyer in Sài Gòn says `"Mình ở Sài Gòn, muốn mua yến biếu mẹ"` (`nam`, `anh/chị`), orders `SP-01` for `"Nguyễn Thị Lan"`, `"0912345678"`, `"15 Cầu Giấy, Hà Nội"`, `"Xác nhận"` -> `customer_pronoun` never becomes `"chị"`, `customer_region` stays `"nam"`, final reply contains `"cho người nhận (Nguyễn Thị Lan)"`.
  3. `test_formal_toi_proxy_order_keeps_quy_khach_despite_female_recipient_name`: `"Tôi muốn đặt 1 hộp SP-01 tặng mẹ"` -> recipient `"Nguyễn Thị Lan"` -> `customer_pronoun` remains `"quý khách"`.
  4. `test_cross_turn_checkout_softens_consecutive_anh_chi_to_minh`: runs `"đặt 2 gói..."` -> `"Nguyễn Gia Huy"` -> `"0912345678"` -> `"không có số nhà"` -> `"xã Diên An"` -> `"Khánh Hòa"` -> verifies Turn 1 keeps `"Anh/chị"`, intermediate turns (`phone`, `address`, `skip`, `ward`) soften subject `"Anh/chị"` -> `"Mình"`, and `confirm` keeps 1 polite `"anh/chị"` + `"Mình"` in footer.

- [ ] **Step 2: Phase 2 & Final Verification**
  Run:
  ```powershell
  python -m pytest tests/test_proxy_order_and_checkout_pronoun.py -v
  python -m pytest -q -k "not test_00_real_workspace_stays_empty_shell"
  ```
  Expected: `test_proxy_order_and_checkout_pronoun.py` passes `4/4`; full filtered suite passes (`165 passed`). Report `git diff --stat` and test results.
