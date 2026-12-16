# Checkout Flow UX Optimization Implementation Plan

> **For agentic workers:** Execute Phase 1 then Phase 2 strictly in order. Run each phase's verification command before advancing. Keep diffs minimal and localized to `app/order_flow.py` and `tests/test_checkout_flow_ux.py`.

**Goal:** Optimize checkout UX in `app/order_flow.py` with (1) Hybrid Progressive Address collection (1-shot pass when complete, fill-only-missing follow-ups with house-number skip & escape hatch), (2) in-place quick field editing at `step == "confirm"` without forcing cancel/restart, and (3) brand-only ambiguity protection in `choose_product` plus product-switch rescue in `step == "name"`.

**Architecture:** Keep `state["step"] = "address"` unchanged during progressive address collection and store intermediate slots in `state["address_parts"]` (popped on completion). Zero database schema changes and zero edits to `app/engine.py`, `app/main.py`, or `static/`.

**Tech Stack:** Python 3.10+, FastAPI, SQLite, `pytest`.

## Global Constraints
- Run tests with `python -m pytest` (bare `pytest` fails with `ModuleNotFoundError: No module named 'app'`).
- Baseline: `148 passed` (`python -m pytest -q -k "not test_00_real_workspace_stays_empty_shell"`). All `148` existing tests + `7` new tests (`155 passed`) MUST pass.
- Preserve verbatim 1-shot complete addresses: `"12 Lê Lợi Nha Trang"` MUST produce `state["address"] == "12 Lê Lợi Nha Trang"` (asserted by `tests/test_round1_regressions.py:126`), and `"12 Nguyễn Thiện Thuật, Nha Trang"`, `"15 Lê Lợi, Nha Trang"`, `"28 Nguyễn Huệ, Huế"` MUST reach `confirm` in 1 turn.
- Keep `state["step"] == "address"` during incomplete address follow-ups (asserted by `tests/test_audit_cleanup_regressions.py:184, 263`).
- Do NOT touch `app/engine.py`, `app/main.py`, `app/database.py`, `static/`, or `data/`.
- Do NOT break numeric list selection (`1`, `2`, `3`) in `choose_product` (`tests/test_numbered_list_selection.py:217-240`) or mid-flow product changes (`tests/test_security_hardening.py:231-240`).

## Review Focus
1. **No-comma 1-shot addresses:** `"12 Lê Lợi Nha Trang"` (no comma) MUST detect `city = "Nha Trang"` and `detail = "12 Lê Lợi"` and keep `state["address"] == "12 Lê Lợi Nha Trang"` verbatim.
2. **`"bỏ qua"` at `step == "address"` must NOT cancel the order:** `CANCEL_WORDS` (`L22`) contains `"bo qua"`. At `step == "address"`, `"bỏ qua"` / `"bỏ qua số nhà"` / `"không có số nhà"` must skip `detail` (`detail_skipped = True`) and ask for `ward`/`city`, while `"hủy"` / `"hủy đơn"` / `"thôi"` still cancels normally.
3. **Pure digits or city-only rejection without losing data:** `"123"` is rejected; `"Nha Trang"` alone retains `city = "Nha Trang"` in `address_parts` and asks ONLY for street/ward so the user never re-types `"Nha Trang"`.
4. **Escape hatch prevents infinite loops:** After `2` address follow-ups (`asks >= 2`) or when user says `"chỉ có vậy"` / `"shipper gọi chỉ đường"` / `"tới đó gọi"`, accept combined non-numeric address (`>= 5` chars) and proceed to `confirm`.
5. **Confirm quick-edit safety:** `"không xác nhận"` / `"sai rồi"` must NEVER confirm the order; `"sửa sđt 0988777666"`, `"đổi 3 hộp"`, `"sửa địa chỉ 15 Lê Lợi, Nha Trang"`, `"sửa tên Lê Thị Hoa"` update state in place and re-display the confirmation summary.

---

## Phase 1: Hybrid Progressive Address, Confirm Quick-Edit & Product-Step Rescue

### Task 1: Implement Hybrid Progressive Address Collection in `app/order_flow.py`

**Files:**
- Modify: `app/order_flow.py:517-535`, `app/order_flow.py:576-592`, `app/order_flow.py:642-676`, `app/order_flow.py:705-733`

**Interfaces:**
- Produces internal helpers in `app/order_flow.py`:
  - `_extract_address_parts(raw: str, waiting_for: str = "any") -> dict[str, Any]`
  - `_merge_address_input(state: dict[str, Any], raw: str) -> tuple[bool, str | None]`

- [ ] **Step 1: Add Vietnamese city/province dictionary and address parsing helpers**
  - Add `_VN_CITY_TERMS: tuple[str, ...]` (sorted longest-first, accent-stripped via `normalize_text`) covering all 63 provinces/municipalities + major cities & common aliases (`tp hcm`, `tphcm`, `ho chi minh`, `sai gon`, `ha noi`, `da nang`, `hai phong`, `can tho`, `nha trang`, `khanh hoa`, `da lat`, `lam dong`, `quy nhon`, `binh dinh`, `vung tau`, `ba ria`, `phu quoc`, `kien giang`, `buon ma thuot`, `dak lak`, `thu duc`, `bien hoa`, `dong nai`, `phan thiet`, `binh thuan`, `hue`, `thua thien hue`, `hoi an`, `quang nam`, `cam ranh`, `ninh hoa`, `dien khanh`, `phan rang`, `ninh thuan`, `tuy hoa`, `phu yen`, `pleiku`, `gia lai`, `kon tum`, `dak nong`, `binh duong`, `binh phuoc`, `tay ninh`, `long an`, `tien giang`, `my tho`, `ben tre`, `tra vinh`, `vinh long`, `dong thap`, `an giang`, `long xuyen`, `hau giang`, `soc trang`, `bac lieu`, `ca mau`, `quang ngai`, `quang binh`, `quang tri`, `ha tinh`, `nghe an`, `vinh`, `thanh hoa`, `ninh binh`, `nam dinh`, `thai binh`, `ha nam`, `hung yen`, `hai duong`, `quang ninh`, `ha long`, `bac ninh`, `bac giang`, `vinh phuc`, `phu tho`, `thai nguyen`, `lang son`, `cao bang`, `bac kan`, `tuyen quang`, `ha giang`, `lao cai`, `yen bai`, `son la`, `dien bien`, `lai chau`, `hoa binh`, `hcm`, `hn`, `dn`, `sg`).
  - Add `_SKIP_HOUSE_NO_RE` matching `"không có số nhà"`, `"ko có số nhà"`, `"k có số nhà"`, `"không nhớ số nhà"`, `"không biết số nhà"`, `"chưa có số nhà"`, `"nhà không có số"`, `"bỏ qua số nhà"`, `"bỏ qua"`, `"không có"`, `"không biết"` (matched on normalized text).
  - Add `_ADDRESS_ESCAPE_RE` matching `"chi co vay"`, `"toi do goi"`, `"shipper goi"`, `"goi chi duong"`.
  - Implement `_extract_address_parts(raw: str, waiting_for: str = "any") -> dict[str, Any]`:
    - Detect & strip skip-house-number phrase (`detail_skipped = True` if matched).
    - Detect `city`: explicit `(?:tỉnh|tinh|thành\s+phố|thanh\s+pho|tp\.?)\s+[A-Za-zÀ-ỹĐđ\s]{2,30}` OR longest word-boundary match from `_VN_CITY_TERMS` on normalized text (preserving original casing slice from `raw`). Works with OR without commas (e.g., `"12 Lê Lợi Nha Trang"` extracts `city = "Nha Trang"` and leaves `"12 Lê Lợi"` as remainder!).
    - Detect `ward`: explicit `(?:phường|phuong|p\.?|xã|xa|thị\s+trấn|thi\s+tran|tt\.?|quận|quan|q\.?|huyện|huyen|h\.?|thị\s+xã|thi\s+xa|tx\.?)\s*[A-Za-zÀ-ỹĐđ0-9][A-Za-zÀ-ỹĐđ0-9\s\-]{0,30}` (stops at `,` or city boundary; supports `"Q1"`, `"P. Vĩnh Phước"`, `"xã Diên An"`).
    - Compute remaining text after stripping matched `city` and `ward` (cleaned of punctuation `,.-;/`).
    - Reject purely numeric remainder (`re.fullmatch(r"[\d\s/\.-]+", rem)` like `"123"`) as invalid `detail`.
    - Bind contextual short replies via `waiting_for`:
      - If `waiting_for == "city"` and no `city` matched yet and cleaned remainder has `>= 3` alpha chars (no digits): treat as `city`.
      - If `waiting_for == "ward"` and no `ward` matched yet and cleaned remainder has `>= 3` chars (not purely digits): treat as `ward`.
      - Otherwise if cleaned remainder has `>= 3` chars and contains at least 2 letters: assign to `detail` (or `ward` if `waiting_for == "detail_or_ward"` and `detail_skipped` is already True).
  - Implement `_merge_address_input(state: dict[str, Any], raw: str) -> tuple[bool, str | None]`:
    - Initialize or load `parts = state.get("address_parts") or {"detail": "", "ward": "", "city": "", "detail_skipped": False, "asks": 0, "waiting_for": "any"}`.
    - Track `had_prior = bool(parts["detail"] or parts["ward"] or parts["city"] or parts["detail_skipped"])`.
    - Merge new extracted `detail`, `ward`, `city`, `detail_skipped` into `parts`.
    - Completeness: `is_complete = bool(parts["city"]) and bool(parts["detail"] or parts["ward"])`.
    - Assemble helper `_assemble_address(parts)` joining unique non-empty `[parts["detail"], parts["ward"], parts["city"]]` with `", "` (skipping a piece if its normalized form is already contained in another piece).
    - If `is_complete`:
      - If `not had_prior` and not `_SKIP_HOUSE_NO_RE.search(normalize_text(raw))`: set `state["address"] = raw.strip()` (verbatim!).
      - Else: set `state["address"] = _assemble_address(parts)`.
      - `state.pop("address_parts", None)` and return `(True, None)`.
    - Escape hatch: if (`_ADDRESS_ESCAPE_RE.search(normalize_text(raw))` or `parts["asks"] >= 2`):
      - Candidate = `_assemble_address(parts)` or raw cleaned; if `len(candidate) >= 5` and not purely digits: set `state["address"] = candidate`, `state.pop("address_parts", None)`, return `(True, None)`.
    - Otherwise increment `parts["asks"] += 1`, save `state["address_parts"] = parts`, set `parts["waiting_for"]` and return targeted prompt:
      - Only `city` present (`not detail and not ward`):
        - If `detail_skipped`: `waiting_for = "ward"`, ask `"Dạ em ghi nhận khu vực {city} và bỏ qua số nhà ạ. Anh/chị cho em xin tên phường/xã (hoặc thôn/đường) nhé?"`
        - Else: `waiting_for = "detail_or_ward"`, ask `"Dạ em ghi nhận khu vực {city} ạ. Anh/chị bổ sung thêm số nhà/tên đường (hoặc mốc gần nhà) và phường/xã giúp shipper dễ giao nhé! (Nếu không có số nhà cứ nhắn 'không có số nhà' kèm phường/xã ạ)"`
      - `detail` or `ward` present, missing `city`:
        - `waiting_for = "city"`, saved_label = `_assemble_address(parts)`, ask `"Dạ em ghi nhận {saved_label} ạ. Anh/chị cho em xin thêm tỉnh/thành phố nhé?"`
      - `detail_skipped` only (`not ward and not city`):
        - `waiting_for = "ward"`, ask `"Dạ không sao ạ, em bỏ qua số nhà nhé. Anh/chị cho em xin phường/xã và tỉnh/thành phố nhận hàng ạ?"`
      - Nothing valid yet (e.g. `"123"`):
        - `waiting_for = "any"`, ask `"Dạ địa chỉ hơi ngắn hoặc chưa đủ thông tin giao hàng. Anh/chị ghi giúp em số nhà/tên đường (hoặc thôn), phường/xã và tỉnh/thành phố nhé! (Nếu không có số nhà cứ nhắn 'không có số nhà' ạ)"`

- [ ] **Step 2: Wire progressive address into `handle_order_step()` & `side_question_reminder()`**
  - At `L589`: guard cancel check so `norm in {"bo qua", "bo qua so nha"}` when `state.get("step") == "address"` does NOT cancel the order.
  - At `L524` (`side_question_reminder`): if `step == "address"` and `state.get("address_parts")` has `city` without `detail`/`ward`, remind for street/ward at `{city}`; if it has `detail`/`ward` without `city`, remind for `tỉnh/thành phố`.
  - At `L655` (multi-field capture): replace direct `state["address"] = addr_guess` with `_merge_address_input(state, addr_guess)`; if incomplete (returned `(False, prompt)`), keep `state["step"] = "address"` and return `(state, prompt, None)` after capturing `name`/`phone`.
  - Update initial address prompts (`L671`, `L711`) to:
    `"Dạ em đã lưu SĐT ạ. Anh/chị gửi giúp em địa chỉ giao hàng (số nhà/đường hoặc thôn, phường/xã, tỉnh/thành phố) nhé! (Nếu không có số nhà cứ nhắn 'không có số nhà' kèm phường/xã và tỉnh/thành ạ)"`
  - At `L713-L732` (`step == "address"`): call `done, addr_prompt = _merge_address_input(state, addr_guess if (addr_guess and len(addr_guess) >= 5) else text.strip())`; if `not done`: return `(state, addr_prompt, None)`; else advance to `confirm` / `quantity` / `product` as today.

---

### Task 2: In-Place Confirm Quick-Edit + Brand Ambiguity & Name-Step Product Rescue

**Files:**
- Modify: `app/order_flow.py:247-264`, `app/order_flow.py:592-633`, `app/order_flow.py:688-696`, `app/order_flow.py:783-850`

- [ ] **Step 1: Guard brand-only ambiguity in `choose_product` (`L592-620`)**
  - When `num_idx is None` and `cart` is found from `allowed`, compute `user_toks = _content_tokens(norm)` and check if `user_toks` is non-empty AND at least 2 SKUs in `allowed` contain ALL tokens of `user_toks` in their normalized `name`+`brand` AND `not re.search(r"\d", norm)` AND no pack/distinguisher token (`zip`, `hop`, `tui`, `goi`, `loc`, `khay`, `combo`, `set`, `qua`) narrows it down to 1 SKU.
  - If ambiguous, keep `state["step"] = "choose_product"` and return the numbered list (`1..N`) asking the customer to pick a number (`1–{len(allowed)}`) or specific weight/pack.

- [ ] **Step 2: Rescue catalog product input at `step == "name"` (`L688-695`)**
  - Before returning `"Dạ anh/chị vui lòng nhập lại họ tên người nhận..."`, if `not _looks_like_name(name)` and `cart` (from `parse_product_change(text, products)`) is non-empty and not `phone_guess` and not `addr_guess`:
    - Call `cart = pick_cart_by_brand(text, cart, products)` and `_apply_cart_to_state(state, cart)`.
    - Return `(state, f"Dạ em đã đổi sang {cart_display_name(state)} ({format_vnd(state['unit_price'])}) ạ.\n\nAnh/chị cho em xin họ tên người nhận nhé?", None)`.

- [ ] **Step 3: Add in-place quick editing at `step == "confirm"` (`L262`, `L783-850`)**
  - Update `_format_confirm_message()` footer (`L262`) to:
    `"Anh/chị nhắn 'Xác nhận' để chốt đơn, nhắn mục cần sửa (vd: 'sửa sđt ...', 'đổi 3 hộp', 'sửa địa chỉ ...') hoặc 'Hủy' nhé!"`
  - Add helper `_try_edit_at_confirm(text: str, norm: str, state: dict[str, Any], products: list[dict[str, Any]], promotions: dict[str, Any] | None) -> tuple[dict[str, Any], str, None] | None` called in `step == "confirm"` right after `if product_changed_this_turn:` and BEFORE `is_confirmed`:
    1. **Edit phone:** if `re.search(r"\b(?:sdt|so dien thoai|dien thoai|phone)\b", norm)` or (`re.search(r"\b(?:sua|doi|nham|sai|cap nhat)\b", norm)` and `_extract_phone(text)`):
       - If `_extract_phone(text)` passes `validate_vn_phone`: update `state["phone"]`, return `(state, "Dạ em đã cập nhật SĐT mới ạ.\n\n" + _format_confirm_message(state, promotions=promotions), None)`.
       - Else: `state.pop("phone", None)`, `state["step"] = "phone"`, return `(state, "Dạ anh/chị nhập lại số điện thoại mới (đủ 10 số, bắt đầu bằng số 0) giúp em nhé!", None)`.
    2. **Edit address:** if `re.search(r"\b(?:sua|doi|cap nhat|nham|sai)\s+dia\s+chi\b|\bdia\s+chi\s*(?:la|moi|:)\b", norm)`:
       - Extract substring after `địa chỉ` / `dia chi` (stripping leading `là|mới|thành|:|-`).
       - `state.pop("address", None)`; `state.pop("address_parts", None)`.
       - If substring is non-empty: call `done, prompt = _merge_address_input(state, sub)`; if `done`: return `(state, "Dạ em đã cập nhật địa chỉ mới ạ.\n\n" + _format_confirm_message(state, promotions=promotions), None)`; else `state["step"] = "address"`, return `(state, prompt, None)`.
       - Else: `state["step"] = "address"`, return `(state, "Dạ anh/chị gửi giúp em địa chỉ giao hàng mới (số nhà/đường hoặc thôn, phường/xã, tỉnh/thành phố) nhé!", None)`.
    3. **Edit recipient name:** if `re.search(r"\b(?:sua|doi|cap nhat)\s+(?:ho\s+)?ten\b", norm)`:
       - Extract substring after `tên` / `ten` (stripping `người nhận|là|mới|thành|:|-`).
       - If `_looks_like_name(cand)`: `state["customer_name"] = cand`, return `(state, "Dạ em đã cập nhật tên người nhận mới ạ.\n\n" + _format_confirm_message(state, promotions=promotions), None)`.
       - Else: `state.pop("customer_name", None)`, `state["step"] = "name"`, return `(state, "Dạ anh/chị nhập lại họ tên người nhận mới giúp em nhé!", None)`.
    4. **Bare product change:** if `re.search(r"\b(?:sua|doi)\s+(?:san\s+pham|mau|mon)\b", norm)`:
       - `state["step"] = "product"`, hint = `_sample_sku_hint(products)`, return `(state, f"Dạ anh/chị muốn đổi sang sản phẩm nào ạ{hint}?", None)`.
    5. **Edit quantity:** if `re.search(r"\b(?:so luong|doi|sua|lay|thanh|tang|giam|them|bot)\b", norm)` or `_extract_qty_from_text(text)`:
       - Extract `qty = _extract_qty_from_text(text)`; if None and explicit cue (`so luong|thanh|doi|sua`), match `re.search(r"\b(\d{1,3})\b", norm)` (`1 <= qty <= 500`).
       - Guard against negative (`-\s*\d`) or `0`.
       - If valid `qty`: update `state["quantity"] = qty` (and `items[0]["quantity"] = qty` if `state.get("items")`), return `(state, "Dạ em đã cập nhật số lượng mới ạ.\n\n" + _format_confirm_message(state, promotions=promotions), None)`.
       - If bare `"sửa số lượng"` / `"đổi số lượng"` without number: `state["step"] = "quantity"`, return `(state, f"Dạ anh/chị muốn đổi số lượng thành bao nhiêu cho {state.get('product_name', 'sản phẩm này')} ạ?", None)`.

- [ ] **Step 4: Phase 1 Verification**
  Run:
  ```powershell
  python -m pytest tests/test_round1_regressions.py tests/test_round2_regressions.py tests/test_numbered_list_selection.py tests/test_order_catalog_root_regressions.py tests/test_audit_cleanup_regressions.py tests/test_security_hardening.py -v
  ```
  Expected: All PASS.

---

## Phase 2: Regression Test Suite & Full Verification

### Task 3: Add `tests/test_checkout_flow_ux.py`

**Files:**
- Create: `tests/test_checkout_flow_ux.py`

- [ ] **Step 1: Write 7 focused regression tests covering all Review Focus items**
  1. `test_address_one_shot_complete_passes_verbatim`: verifies both `"335 Ngô Đến, Vĩnh Phước, Nha Trang, Khánh Hòa"` and no-comma `"12 Lê Lợi Nha Trang"` advance directly to `confirm` with verbatim `state["address"]`.
  2. `test_address_city_only_retains_city_and_prompts_missing`: verifies `"123"` is rejected; `"Nha Trang"` stays in `step == "address"` with `city` saved; replying `"335 Ngô Đến, P. Vĩnh Phước"` merges cleanly into `confirm` without re-asking for `"Nha Trang"`.
  3. `test_address_skip_house_number_and_progressive_ward_city`: verifies `"không có số nhà"` and `"bỏ qua"` at `step == "address"` do NOT cancel the order; progressive `"xã Diên An"` -> `"Khánh Hòa"` produces `"xã Diên An, Khánh Hòa"` at `confirm`.
  4. `test_address_one_shot_skip_house_number`: verifies `"không có số nhà, xã Diên An, Khánh Hòa"` reaches `confirm` in 1 turn with `"xã Diên An, Khánh Hòa"`.
  5. `test_address_escape_hatch_prevents_infinite_loop`: verifies escape phrase `"tới đó gọi shipper chỉ đường"` and 2-ask cap prevent trapping the user.
  6. `test_confirm_quick_edits_phone_qty_address_name`: at `step == "confirm"`, verifies `"đổi thành 3 hộp"`, `"sửa sđt 0988777666"`, `"sửa địa chỉ 15 Lê Lợi, Nha Trang"`, `"sửa tên Lê Thị Hoa"`, then `"Xác nhận"` saves all updated values without cancelling.
  7. `test_choose_product_brand_ambiguity_and_name_step_product_switch`: seeds 3 Okinawa SKUs (`DT-RT100`, `DT-RH100`, `DT-RH240`); verifies `"okinawa"` in `choose_product` stays in `choose_product` asking for `1/2/3`; verifies `"Okinawa - Rong nho tách nước 100gr"` at `step == "name"` switches to `DT-RH100` instead of rejecting as invalid recipient name.

- [ ] **Step 2: Phase 2 & Final Verification**
  Run:
  ```powershell
  python -m pytest tests/test_checkout_flow_ux.py -v
  python -m pytest -q -k "not test_00_real_workspace_stays_empty_shell"
  ```
  Expected: `test_checkout_flow_ux.py` passes `7/7`; full filtered suite passes (`155 passed`). Report `git diff --stat` and test results.
