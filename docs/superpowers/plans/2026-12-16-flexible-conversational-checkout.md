# Flexible Conversational Checkout Flow Implementation Plan

> **For agentic workers:** Execute Phase 1 then Phase 2 strictly in order. Run each phase's verification command before advancing. Keep diffs minimal and localized to `app/order_flow.py`, `app/engine.py`, and `tests/test_flexible_checkout_conversational.py`.

**Goal:** Make the 6-step checkout flow resilient to natural Messenger/Zalo speech by (1) recognizing Vietnamese side questions without `?` (total/promo/COD/policy/usage), (2) tightening `_looks_like_name()` so questions never get saved as `customer_name`, (3) answering active-order totals, promos, policies, and Q&A accurately in `_answer_side_question()`, and (4) showing upfront subtotals/gifts on Turn 1 (`qty >= 2`) plus allowing quantity/phone/name edits at intermediate checkout steps.

**Architecture:** `app/order_flow.py` owns Turn-1 subtotal/gift intro formatting, structural name validation, no-`?` side-question detection, and `_try_mid_flow_edit()` for `name`/`phone`/`address`. `app/engine.py` upgrades `_answer_side_question()` to calculate active-order totals via `calculate_cart`, evaluate `detect_policy_query()`, and search `match_qa_3_levels()`, while passing `promotions` to order-start helpers.

**Tech Stack:** Python 3.10+, FastAPI, SQLite, `pytest`.

## Global Constraints
- Run tests via `python -m pytest` (bare `pytest` fails with `ModuleNotFoundError: No module named 'app'`).
- Baseline: `165 passed` (`python -m pytest -q -k "not test_00_real_workspace_stays_empty_shell"`). All `165` existing tests + `4` new tests (`169 passed`) MUST pass.
- Preserve homonym Vietnamese names (`"Nguyễn Gia Huy"`, `"Hoàng Gia Bảo"`, `"Trần Ngọc Mây"`, `"Lê Thị Sao Mai"`, `"Cô Nguyễn Thị Lan"`): NEVER reject bare `gia`, `bao`, `may`, or `sao` in `_looks_like_name()` or classify them as `is_side_question()`.
- Preserve existing `test_round2_side_question_keeps_order_and_never_becomes_name` assertions (shipping reply contains `ship`/`giao hàng`; out-of-catalog reply contains `không bán`; `is_side_question` returns `False` for `"không có số nhà"`, `"bỏ qua"`, edit commands, and `has_contact_payload` inputs).
- Preserve all `calculate_cart` / `detect_policy_query` / `match_qa_3_levels` contracts; do NOT touch `static/`, `data/`, `app/main.py`, `app/database.py`, `app/sheets_sync.py`, `app/matcher.py`, `app/pronoun.py`, or `app/llm_client.py`.

## Review Focus
1. **No-`?` total inquiry must not become name:** `"cho anh đặt 5 gói rong nho"` followed by `"tổng của anh nhiêu e"` (no `?`) must keep `step == "name"`, leave `customer_name` empty, answer `"385.000đ"` (+ promo if any), and remind `"Anh cho em xin họ tên người nhận"`.
2. **No-`?` promo/policy/usage side questions mid-order:** `"5 gói có được tặng gì ko em"`, `"nhận hàng kiểm tra được ko shop"`, and `"ngâm mấy phút vậy em"` across `name`/`phone`/`address` steps must answer truthfully and keep all collected slots intact.
3. **Mid-flow quantity/phone/name updates before confirm:** `"à lấy 10 gói nha em"` at `step == "name"` updates `quantity == 10` (`770.000đ`) and stays at `name`; `"sửa sđt 0988777666"` at `step == "address"` updates `phone` and stays at `address`; `"sửa tên ..."` updates `customer_name` without losing progress.
4. **Homonym-safe name validation & address skips:** Real names (`Gia`, `Bảo`, `Mây`, `Sao`) pass `_looks_like_name()`; `"không có số nhà"` / `"bỏ qua"` at `step == "address"` are NOT hijacked by `is_side_question()`.
5. **Other-SKU price inquiry mid-order:** If user is ordering SKU A (`DT-RT100`) and asks `"còn loại hộp 240gr giá nhiêu em"` while ordering, `_answer_side_question()` quotes `DT-RH240`'s price instead of repeating SKU A's total.

---

## Phase 1: Order Flow Guards, Intro Subtotal, Mid-Flow Edits & Context Side-QA

### Task 1: Upgrade `_format_order_start_intro`, `_looks_like_name`, `is_side_question`, & Mid-Flow Edits in `app/order_flow.py`

**Files:**
- Modify: `app/order_flow.py:320-425`, `app/order_flow.py:750-782`, `app/order_flow.py:913-923`, `app/order_flow.py:1167-1235`

**Interfaces:**
- Updates signatures (all new params optional with default `None` for 100% backward compatibility):
  - `_format_order_start_intro(state: dict[str, Any], show_sku: bool = False, promotions: dict[str, Any] | None = None) -> str`
  - `start_order_flow(..., promotions: dict[str, Any] | None = None)`
  - `start_order_from_cart(..., promotions: dict[str, Any] | None = None)`
- Produces internal helper in `app/order_flow.py`:
  - `_try_mid_flow_edit(text: str, norm: str, state: dict[str, Any], promotions: dict[str, Any] | None = None) -> tuple[dict[str, Any], str, None] | None`

- [ ] **Step 1: Add Turn-1 subtotal & SKU promo preview in `_format_order_start_intro()` (`L320-L425`)**
  - Add optional `promotions: dict[str, Any] | None = None` to `_format_order_start_intro()`, `start_order_flow()`, and `start_order_from_cart()`.
  - When single-SKU `qty >= 2`: format `price_part` as `({sku_prefix}{format_vnd(state['unit_price'])}/{unit_lbl}, tạm tính {format_vnd(qty * int(state['unit_price']))})`. When `qty == 1`, keep existing `({sku_prefix}{format_vnd(state['unit_price'])})`.
  - If `promotions`: check `rule = get_sku_promo(state["product_sku"], promotions)`; if `buy_qty >= 1 and free_qty >= 1 and qty >= buy_qty`, compute `earned = (qty // buy_qty) * free_qty` and append ` (ưu đãi: tặng {earned} ...)` before ` ạ.\n\n`.

- [ ] **Step 2: Tighten `_looks_like_name()` (`L750-L781`)**
  - Reject `len(norm.split()) > 7`.
  - Reject possessive, interrogative, and commerce/shipping phrases (without blocking `gia`, `bao`, `may`, `sao`):
    - `r"\b(?:cua|cho)\s+(?:anh|chi|em|minh|toi|tui)\b"`
    - `r"\b(?:tong|nhieu|bn|bao\s+nhieu|bao\s+lau|bao\s+gio|thanh\s+tien|tam\s+tinh|tien|khuyen\s+mai|uu\s+dai|freeship|free\s+ship|ship|phi\s+ship|giao\s+hang|thanh\s+toan|chuyen\s+khoan|cod|kiem\s+hang|kiem\s+tra|doi\s+tra|bao\s+quan|han\s+dung|hsd|hoa\s+don|vat)\b"`
    - `r"(?:^|\s)(?:khong|ko|chua|ha|nhi)\s*$"` or `r"\b(?:sao|vay|the)\s+(?:em|e|shop|ad)\b"`

- [ ] **Step 3: Upgrade `is_side_question(text, norm=None)` (`L913-L922`)**
  - Return `False` immediately for confirm/cancel words, `_SKIP_HOUSE_NO_RE` (`"không có số nhà"`, `"bỏ qua"`), `_ADDRESS_ESCAPE_RE`, `has_contact_payload(raw)`, and explicit edit commands (`sửa/đổi sđt|địa chỉ|tên|số lượng|sản phẩm`, `(?:đổi|lấy|sửa|chốt|tăng|giảm|thêm|bớt)\s+(?:thành\s+|lại\s+)?\d{1,3}\b`, `"không xác nhận"`, `"sai rồi"`, `"tôi muốn sửa"`).
  - Return `True` if `"?" in raw`, `n.startswith(...)` in `_SIDE_QUESTION_LEADS`, or any no-`?` question pattern matches:
    - Total/price/promo cues (`tong`, `thanh tien`, `tam tinh`, `nhieu tien`, `het bao nhieu/nhieu/bn`, `bao nhieu`, `\bbn\b`, `gia sao/nhieu/bn/bao nhieu/the nao`, `khuyen mai`, `uu dai`, `freeship`, `tang gi/kem/them`, `co tang/giam/km`, or `(cua anh/chi/minh/toi|don nay) ... (nhieu|bn|bao nhieu|het|tien)`).
    - Policy/delivery/usage cues (`bao lau`, `may ngay/thang/phut/gio/tien`, `khi nao`, `chung nao`, `thanh toan sao`, `tra tien sao`, `kiem hang`, `kiem tra hang`, `doi tra`, `bao quan`, `han su dung`, `hsd`, `cach dung/ngam/an/uong/che`, `(an|uong|dung|ngam) sao`).
    - Clause-ending Vietnamese question particles (`duoc khong/ko`, `dc ko/khong`, `(?:sao|vay|ha|khong|ko)\s+(?:em|e|shop)` at end of string).

- [ ] **Step 4: Add `_try_mid_flow_edit()` for `step in {"name", "phone", "address"}` (`L1167`)**
  - Run right before `if step == "name":` when `not phone_guess and not addr_guess` for quantity/name, OR when `phone_guess` accompanies explicit `sua|doi|cap nhat` `sdt|phone` at `step == "address"`:
    1. **Mid-flow quantity update** (when `state.get("product_sku")` is set and `re.search(r"\b(?:doi|sua|lay|thanh|tang|giam|them|bot|so luong)\b", norm)` and `_extract_qty_from_text(text)` returns `1..500`, without `"?"` and without new catalog product tokens):
       - Update `state["quantity"] = qty` (and `items[0]["quantity"] = qty` if `state.get("items")`), `state["total_price"] = _state_total(state)`.
       - Build unit/promo-aware confirmation line + `"\n\n" + side_question_reminder(state)` and return `(state, msg, None)`.
    2. **Phone correction at `step == "address"`** (`re.search(r"\b(?:sua|doi|cap nhat)\s+(?:sdt|so dien thoai|dien thoai|phone)\b", norm)` and `validate_vn_phone`): updates `state["phone"]` and prompts remaining `address` step via `side_question_reminder(state)`.
    3. **Name correction at `step in {"phone", "address"}`** (`re.search(r"\b(?:sua|doi|cap nhat)\s+(?:ho\s+)?ten\b", norm)` + `_looks_like_name(cand)`): updates `state["customer_name"]` and returns `side_question_reminder(state)`.

---

### Task 2: Upgrade `_answer_side_question()` & Pass `promotions` in `app/engine.py`

**Files:**
- Modify: `app/engine.py:48-63`, `app/engine.py:404-436`, `app/engine.py:1000-1015`, `app/engine.py:1075-1155`, `app/engine.py:1425-1438`

**Interfaces:**
- Consumes: `match_qa_3_levels` from `app.matcher`, `detect_policy_query` and `lookup_company_profile_answer` from `app.guardrails`, `calculate_cart` from `app.pricing`.

- [ ] **Step 1: Upgrade `_answer_side_question()` (`app/engine.py:404-436`)**
  - Add optional `policies_cfg: dict[str, Any] | None = None, qa_list: list[dict[str, Any]] | None = None` params and pass them from `L1005`.
  - Priority inside `_answer_side_question()`:
    1. Shipping query (`is_shipping_query(norm)` or `"ship" in norm` or `"giao hang" in norm`) -> `format_shipping_reply(promotions, hotline)`.
    2. Other-SKU price vs Active Order Total & Promo check:
       - Parse `mentioned_cart = parse_cart_items(text, products)`; determine active order SKUs (`{i["sku"] for i in items}` or `{product_sku}`).
       - If `mentioned_cart` mentions a SKU NOT in active order SKUs and asks price (`gia|bao nhieu|nhieu|bn`): return `f"Dạ, {p['name']} hiện có giá {format_vnd(int(p['retail_price']))} ạ."` (+ SKU promo label if any).
       - Else if `order_state.get("product_sku")` and query asks total/price/money/promo (`tong`, `nhieu`, `bao nhieu`, `bn`, `thanh tien`, `tam tinh`, `tien`, `gia`, `khuyen mai`, `uu dai`, `tang`, `giam`, `dat duoc gi`, `co duoc gi`):
         - Build `active_items` from `order_state` (`items` or single `product_sku`+`quantity`) via `by_sku` (with fallback dict from `order_state` fields), run `calc = calculate_cart(active_items, promotions=promotions)`, and format exact line summary + promo gifts/discounts + subtotal/payable (`chưa gồm phí ship`) + freeship threshold note if active.
    3. Out-of-catalog (`detect_out_of_catalog_query` / `co ban` / `tra sua` / `ca phe`): preserve exact existing branch (`L413-423`).
    4. Policy query (`policies_cfg`): call `detect_policy_query(text, norm, policies_cfg, identity)`; if matched, return `policy_res["draft"]` if `policy_res["enabled"]` else `policy_res["reply"]`.
    5. Knowledge Q&A (`qa_list`): call `match_qa_3_levels(text, qa_list)` (retrying with `f"{order_state.get('product_name', '')} {text}"` if no hit and `order_state.get("product_name")`); if matched (and not a trap with empty answer), return `self._apply_brand(qa["answer"], identity)`.
    6. Storage/HSD fallback (`L424-429`) & `lookup_company_profile_answer` fallback, else honest fallback pointing to Hotline or finishing the order.

- [ ] **Step 2: Pass `promotions=promotions` into `start_order_flow` and `start_order_from_cart` calls in `app/engine.py`**
  - Update calls at `L1081`, `L1129`, `L1149`, and `L1429` to include `promotions=promotions`.

- [ ] **Step 3: Phase 1 Verification**
  Run:
  ```powershell
  python -m pytest tests/test_round1_regressions.py tests/test_round2_regressions.py tests/test_checkout_flow_ux.py tests/test_proxy_order_and_checkout_pronoun.py -v
  ```
  Expected: All PASS.

---

## Phase 2: Conversational Checkout Regression Tests & Full Suite

### Task 3: Add `tests/test_flexible_checkout_conversational.py`

**Files:**
- Create: `tests/test_flexible_checkout_conversational.py`

- [ ] **Step 1: Write 4 focused regression tests covering all Review Focus items**
  1. `test_no_question_mark_total_inquiry_never_becomes_recipient_name`:
     - Seed `DT-RT100` (`77000`, `gói`) + optional promo/policy/QA.
     - Turn 1: `"cho anh đặt 5 gói rong nho"` -> `order_active is True`, `"385.000"` in Turn-1 reply, `"Anh cho em xin họ tên người nhận"` in reply.
     - Turn 2: `"tổng của anh nhiêu e"` (no `?`) -> `step == "name"`, `customer_name` empty (`not state.get("customer_name")`), `"385.000"` in reply, `"Anh cho em xin họ tên người nhận"` reminded.
  2. `test_no_question_mark_promo_policy_and_qa_side_questions_mid_order`:
     - Seed SKU promo (`buy_qty=5, free_qty=1` on `DT-RT100`), enabled `inspection`/`cod` policy, and QA (`"Rong nho ngâm mấy phút?"` -> `"Ngâm nước sạch 3-5 phút là ăn được ngay ạ."`).
     - Test `"5 gói có được tặng gì ko em"` (at `name`), `"nhận hàng kiểm tra được ko shop"` (at `phone` after entering `"Trần Văn Hùng"`), and `"ngâm mấy phút vậy em"` (at `address` after `"0912345678"`). Verify each answers from promo/policy/QA and preserves `customer_name` / `phone` / current step.
     - Also test other-SKU price check `"còn loại hộp 240gr giá nhiêu em"` mid-order -> returns `209.000đ`.
  3. `test_mid_flow_quantity_phone_and_name_updates_before_confirm`:
     - `"cho anh đặt 5 gói rong nho"` -> at `name`: `"à lấy 10 gói nha em"` (updates `quantity == 10`, shows `770.000đ`, stays `step == "name"`) -> `"Trần Văn Nam"` -> `"0912345678"` -> at `address`: `"sửa sđt 0988777666"` (updates `phone == "0988777666"`, stays `step == "address"`) -> `"12 Lê Lợi, Nha Trang"` -> `"Xác nhận"` saves `quantity == 10` and `phone == "0988777666"`.
  4. `test_homonym_vietnamese_names_still_accepted_cleanly`:
     - Verify `"Nguyễn Gia Huy"`, `"Hoàng Gia Bảo"`, `"Trần Ngọc Mây"`, `"Lê Thị Sao Mai"`, `"Cô Nguyễn Thị Lan"` are ALL accepted cleanly at `step == "name"` (advance to `step == "phone"`) and `"không có số nhà"` / `"bỏ qua"` at `step == "address"` are NOT treated as side questions.

- [ ] **Step 2: Phase 2 & Final Verification**
  Run:
  ```powershell
  python -m pytest tests/test_flexible_checkout_conversational.py -v
  python -m pytest -q -k "not test_00_real_workspace_stays_empty_shell"
  ```
  Expected: `test_flexible_checkout_conversational.py` passes `4/4`; full filtered suite passes (`169 passed`). Report `git diff --stat` and test results.
