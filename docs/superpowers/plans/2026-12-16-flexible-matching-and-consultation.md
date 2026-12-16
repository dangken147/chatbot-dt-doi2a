# Flexible Product Ranking, Natural Single-Unit Buy Intent & Contextual Sales Advisor Plan

> **For agentic workers:** Execute Phase 1 -> Phase 2 in exact order. Steps use checkbox (`- [ ]`) syntax for tracking. Run each Phase's verification command before advancing.

**Goal:** Fix two systemic chatbot weaknesses exposed by real Zalo conversations: (1) 2-word synonym tie-break poisoning (`"chè yến"`) ignoring full product names and packaging units (`hộp` vs `chén`) on `"cho anh 1 hộp chè yến rong nho ngủ vị"`, and (2) cold `"chưa có thông tin khớp"` fallbacks on buyer hesitation/purpose queries like `"anh đang phân vân"` or `"anh mua đi biếu"`.

**Architecture:** Improve `match_products_3_levels()` in `app/matcher.py` to cap generic `<= 2`-word synonym scores and tie-break by full `name_norm` similarity + unit alignment (`+10.0`/`-6.0`). Extend `app/engine.py` to handle natural `cho/lấy <pronoun> <qty>=1 <unit> <product>` disambiguation/quoting and insert a data-driven Contextual Sales Advisor layer before the deterministic fallback.

**Tech Stack:** Python 3.12, RapidFuzz, SQLite3, pytest.

---

## Global Constraints

- **Allowed modified/created files ONLY:**
  - `app/matcher.py`
  - `app/engine.py`
  - `tests/test_smart_matching_and_consultation.py` (new)
- **Do NOT touch:** `app/pronoun.py`, `app/order_flow.py`, `app/pricing.py`, `app/database.py`, `app/main.py`, `app/sheets_sync.py`, `app/llm_client.py`, `static/`, `data/`.
- **Zero hardcoded SKU/brand/product responses:** All product options, prices, categories, and promos in the Contextual Sales Advisor MUST come dynamically from `products` and `promotions`.
- **Preserve existing behavior & safety guards:**
  - `"Câu hỏi chưa có trong kho"` (`tests/test_end_to_end.py`) has no hesitation/purpose cue and no `last_products` -> MUST still hit standard fallback/Hotline.
  - `"cho anh đặt 5 gói rong nho"` still matches `order_intent` (`đặt`) and opens `order_flow` directly.
  - Generic 2-word queries like `"chè yến"` still return all matching Chè Yến SKUs.
- **Test runner & baseline:** Always run `python -m pytest` (never bare `pytest`). Current filtered baseline on HEAD `1c793dd` is `180 passed, 1 deselected` (`-k "not test_00_real_workspace_stays_empty_shell"`).

## Review Focus

1. **Unit-aware ranking across families:** `"cho anh 1 hộp chè yến rong nho ngủ vị"` ranks box SKUs (`Hộp 2...`, `Hộp ... Premium`) strictly above single cups (`chén`) despite all sharing synonym `"chè yến"`.
2. **Natural single-unit buy clarification:** `"cho anh 1 hộp chè yến rong nho ngủ vị"` lists matching box SKUs numbered `1.`, `2.` with `pending_qty` + `last_products`, and replying `"1"` computes the exact 1-box cart quote immediately.
3. **Single matching SKU fast quote:** `"cho anh 1 hộp 2 chè yến"` resolves to 1 unique SKU and quotes immediately without slow LLM fallback.
4. **Contextual Sales Advisor on hesitation & gift/trial refinement:** `"anh đang phân vân"` and `"anh mua đi biếu"` (and fresh-user `"anh đang phân vân chưa biết chọn gì"`) return grounded comparisons + 1 guiding question and NEVER `"chưa có thông tin khớp"`.
5. **No over-triggering on off-topic queries:** `"Câu hỏi chưa có trong kho"` still hits the standard Hotline fallback verbatim.

---

### Phase 1 — Systemic Product Ranking, Natural Single-Unit Buy Intent & Sales Advisor

#### Task 1: Full-name & unit-aware ranking in `app/matcher.py`

**Files:**
- Modify: `app/matcher.py` (`L1-25` imports, `match_products_3_levels` at `L468-L558`)

**Interfaces:**
- Consumes: `extract_explicit_qty_and_unit`, `infer_product_unit` from `app.pricing`.
- Preserves signature: `match_products_3_levels(query: str, products: list[dict[str, Any]], limit: int = 5) -> tuple[list[dict[str, Any]], str]`

- [ ] **Step 1: Extract requested packaging unit in `match_products_3_levels()`**
  - Call `_, req_unit = extract_explicit_qty_and_unit(norm)` and fall back to standalone unit tokens `\b(hop|chen|hu|goi|loc|khay|tho|chai|lon)\b` in `norm` when `req_unit` is empty.

- [ ] **Step 2: Fix synonym tie-break poisoning and add content-token + unit alignment bonus**
  - Compute `name_sim = 0.55 * fuzz.token_sort_ratio(norm, name_norm) + 0.45 * fuzz.token_set_ratio(norm, name_norm)`.
  - When a `<= 2`-word synonym matches all words: set `sc = 95.0` (instead of `100.0`) and `sort_sc = name_sim` (instead of `fuzz.token_sort_ratio(norm, cand)`).
  - For `>= 3`-word candidates: keep `sc = max(ts, pr)` and set `sort_sc = max(fuzz.token_sort_ratio(norm, cand), name_sim)`.
  - Count `name_token_hits` (content tokens `len >= 2` in `norm` matching `name_norm`, allowing 1-char accentless/typo tolerance) and add `min(8.0, 1.5 * name_token_hits)` to `best_sort`.
  - After scoring all products: if `req_unit` is set and at least one candidate has `normalize_text(infer_product_unit(p["name"])) == req_unit`, add `+10.0` to matching-unit products and `-6.0` to non-matching-unit products before final sort.

---

#### Task 2: Natural single-unit buy intent & Contextual Sales Advisor in `app/engine.py`

**Files:**
- Modify: `app/engine.py` (helpers near `_format_cart_reply` / module helpers, single-unit buy logic at `L1850-L2095`, advisor fallback hook at `L2560-L2645`)

**Interfaces:**
- Produces module/class helpers in `app/engine.py`:
  - `_detect_consultative_intent(norm: str, has_last_products: bool) -> str` (returns `"hesitation" | "purpose_gift" | "purpose_trial" | ""`)
  - `_build_consultative_advice(mode: str, last_products: list[str], products: list[dict[str, Any]], promotions: dict[str, Any], identity: dict[str, Any], show_sku: bool) -> tuple[str, list[dict[str, Any]]]`

- [ ] **Step 1: Extend natural buy request handling for `qty >= 1`**
  - Detect `is_natural_buy_qty = bool(has_explicit_qty and not is_explain_ask and not is_usage_or_dosage and re.search(r"\b(?:cho|lay|gui|ship)\s+(?:anh|chi|em|minh|toi|tui|co|chu|bac)\s+\d{1,3}\b", norm))`.
  - Extend `ambiguous_qty_clarify` (`L1853-L1880`) to also run when `qty_req >= 1 and is_natural_buy_qty`:
    - Filter `matched_prods` by `unit_req` via `filter_products_by_unit(matched_prods, unit_req)`.
    - Run `resolve_single_sku_from_candidates(norm, unit_cands)`:
      - If 1 SKU resolves -> set `cart_items = [{"product": resolved_sku, "qty": qty_req}]` and allow `is_multi_or_calc = True` so it quotes immediately (`hard_pricing_cart` + `pending_cart`).
      - If `len(unit_cands) >= 2` -> set `ambiguous_qty_clarify = (qty_req, unit_req, unit_cands[:4])` so `L2084` lists numbered options with `pending_qty` + `last_products`.

- [ ] **Step 2: Implement `_detect_consultative_intent()` and `_build_consultative_advice()`**
  - `_detect_consultative_intent`:
    - `"hesitation"`: cues `phan van`, `can nhac`, `suy nghi`, `chua biet chon`, `khong biet chon`, `ko biet chon`, `khong biet lay`, `ko biet lay`, `kho chon`, `nen lay`, `chon giup`, `tu van giup`, `goi y giup`, `loai nao ok`, `loai nao ngon`, `mau nao ngon`, `ban chay nhat`, `khac nhau cho nao`, `khac gi nhau`, `chua quyet dinh`, `de anh xem lai`, `de chi xem lai`, `de minh xem lai`.
    - `"purpose_gift"` (only when `has_last_products`): `di bieu`, `lam qua`, `qua tang`, `qua bieu`, `cao cap hon`, `sang hon`.
    - `"purpose_trial"` (only when `has_last_products`): `dung thu`, `an thu`, `uong thu`, `re hon`, `tiet kiem`, `nha dung`, `tu dung`, `hang ngay`.
  - `_build_consultative_advice`:
    - Recall online `last_products`; if `len == 1`, expand with up to 3 online siblings from the same `category`.
    - Contrast options dynamically by unit/price tier (`purpose_gift` sorts boxed/higher-tier first; `purpose_trial` sorts lowest-price/single-unit first) + active SKU promos, ending with 1 natural guiding question.
    - When `last_products` is empty, list top online categories from `products` and ask 1 warm discovery question.

- [ ] **Step 3: Wire advisor before `"chưa có thông tin khớp"` fallback (`L2587-L2645`)**
  - Right after `is_stray_address` / `is_positive_gratitude` / `is_emotional_chitchat` and before the `"chưa có thông tin khớp"` fallback:
    - If `consult_mode := _detect_consultative_intent(norm, bool(last_products))`:
      - Build `(draft, advised_prods) = _build_consultative_advice(...)`.
      - Set `intent = "product_price_recommend"`, `matched_level = "related"`, update `last_products` & `cards`, and polish with `generate_llm_reply` (grounded in `_build_context_block(advised_prods, ...)`).

- [ ] **Step 4: Phase 1 Verification**
  - Run: `python -m pytest tests/test_accuracy_regressions.py tests/test_qty_disambiguation_and_promo_inquiry.py tests/test_numbered_list_selection.py tests/test_order_catalog_root_regressions.py -v`
  - Expected: All existing tests pass.

---

### Phase 2 — Automated Regression Tests

#### Task 3: Create `tests/test_smart_matching_and_consultation.py`

**Files:**
- Create: `tests/test_smart_matching_and_consultation.py`

- [ ] **Step 1: Write 4 focused tests covering all 5 Review Focus items**
  1. `test_box_combo_query_ranks_box_skus_above_single_cups`
  2. `test_natural_single_unit_buy_clarifies_matching_boxes_and_picks_by_number`
  3. `test_hesitation_and_purpose_followups_advise_instead_of_fallback`
  4. `test_unknown_off_topic_still_hits_hotline_fallback`

- [ ] **Step 2: Phase 2 Verification**
  - Run:
    ```powershell
    python -m pytest tests/test_smart_matching_and_consultation.py -v
    python -m pytest -q -k "not test_00_real_workspace_stays_empty_shell"
    ```
  - Expected: `4 passed` in new file, `184 passed, 1 deselected` on full filtered suite.
