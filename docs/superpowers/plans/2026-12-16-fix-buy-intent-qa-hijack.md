# Fix Fuzzy QA Hijacking of Product Buy & Discovery Queries

> **For agentic workers:** Execute Phase by Phase (Phase 1 → verify → Phase 2 → verify). Steps use checkbox (`- [ ]`) syntax for tracking. Keep diffs minimal and localized to `app/matcher.py`, `app/engine.py`, and `tests/test_accuracy_regressions.py`.

**Goal:** Prevent Level-2 RapidFuzz Q&A matches (such as `DT29`/`DT31`/`DT36` in `cach_dung_bao_quan`) from hijacking product purchase and availability queries (`"tôi muốn mua rong nho"`, `"mua rong nho"`, `"có bán rong nho không"`, `"rong nho bán sao"`) while keeping genuine Q&A queries accurate.

**Architecture:** Fix root cause in two layers: (1) tighten Level-2 fuzzy QA matching in `app/matcher.py` via distinctive-token overlap and candidate-coverage checks so shared product nouns alone never trigger `expanded` QA hits; (2) enforce `product_price_recommend` precedence over non-exact non-trap QA when `matched_prods` is non-empty and `has_product_buy_browse_intent(norm)` holds, in both `route_message()` and `ChatEngine`.

**Tech Stack:** Python 3.11, FastAPI, SQLite, RapidFuzz, Pytest (`python -m pytest`).

## Global Constraints

- **Run tests via `python -m pytest`:** Bare `pytest` fails with `ModuleNotFoundError: No module named 'app'`.
- **Pre-existing baseline note:** Baseline `python -m pytest -q` has `123 passed` and `1` pre-existing expected failure `test_00_real_workspace_stays_empty_shell` (because `data/bot_identity.json` contains live brand data). All `123` passing tests + new tests MUST pass.
- **Do not touch `static/` or `data/`:** Keep edits strictly in `app/matcher.py`, `app/engine.py`, and `tests/test_accuracy_regressions.py`.
- **Keep Level-1 `exact` QA matching and trap categories (`cau_bay`, `thong_tin_cong_ty`, `mua_si_ngoai_43_sku`, `is_trap`) intact:** Only guard Level-2 `expanded` fuzzy hits and non-exact informational QA hijacking.

## Review Focus

1. **Typo tolerance preservation on Level-2 QA:** Distinctive-token matching in `has_meaningful_qa_overlap` must allow single-token `fuzz.ratio >= 85` so misspelled genuine QA queries (e.g. `"bao qan rong nho"`, `"tac dug cua rong nho"`) still match `DT30`/`DT29`.
2. **Subset-inflation blocking (`token_set_ratio` trap):** Queries like `"mua rong nho"` vs `"mua rong nho o sieu thi"` (`DT36`, score `85.9`) or `"có bán rong nho không"` vs `"rong nho có bán ở siêu thị không"` (`DT36`, score `90.7`) share all query tokens with the candidate while missing the candidate's distinguishing qualifiers (`sieu`, `thi`). Coverage check (`matched_cand_distinct / len(cand_distinct) < 0.5`) must reject these.
3. **Where-to-buy vs farm-location separation:** `"mua rong nho ở đâu"` must NOT match `DT14` (`"vùng nuôi rong nho ở đâu"`) because distinctive qualifiers `{"vung", "nuoi"}` are absent from the query. Keep `"o"` in generic stopwords and `"dau"` as distinctive, or ensure `"vung"`, `"nuoi"` count as missing distinguishing tokens (`1/3 < 0.5` -> rejected).
4. **Genuine multi-word product QA still resolves:** Queries with explicit informational cues (`"ăn rong nho có tác dụng gì"`, `"rong nho bảo quản sao"`, `"cách dùng yến chưng"`, `"cách ngâm rong nho ăn có giòn không"`, `"rong nho có bán ở siêu thị không"`) must STILL hit their `company_qa` / `cach_dung_bao_quan` Q&A.
5. **Isolated test DB seeding in `accuracy_client`:** `accuracy_client` (`tests/test_accuracy_regressions.py:19-163`) seeds only 5 products and 5 QAs (`NL17`, `NL07`, `NL20`, `SP16`, `DT60`). The new test must upsert `DT29`, `DT30`, `DT31`, `DT36`, `DT14` and additional rong nho SKUs via `main_mod.db` inside the test body.

---

# PHASE 1 — Fix Fuzzy QA & Routing Precedence

### Task 1: Tighten Level-2 Fuzzy QA Matching & Add Buy-Intent Precedence in `app/matcher.py`

**Files:**
- Modify: `app/matcher.py:289-399` (`match_qa_3_levels`), `app/matcher.py:800-831` (`route_message`)

**Interfaces:**
- Produces: `has_product_buy_browse_intent(norm: str) -> bool` (public helper imported by `app/engine.py`).
- Produces: `_has_meaningful_qa_overlap(norm: str, cand: str) -> bool` (internal helper used inside `match_qa_3_levels`).

- [ ] **Step 1: Add generic stopword set and `_has_meaningful_qa_overlap(norm, cand)` right above `match_qa_3_levels` (`L289`)**
  - `_QA_GENERIC_TOKENS`: common pronouns, filler words, and catalog family nouns (`{"toi", "minh", "em", "anh", "chi", "co", "chu", "bac", "shop", "ben", "dt", "food", "group", "muon", "can", "tim", "mua", "ban", "hoi", "xem", "cho", "giup", "khong", "duoc", "la", "cua", "va", "voi", "o", "tai", "nha", "nhe", "a", "sao", "the", "nao", "gi", "san", "pham", "hang", "mon", "loai", "rong", "nho", "yen", "chung", "che", "thach", "nuoc", "baby", "joy", "tach"}`).
  - Extract `cand_distinct = [w for w in cand.split() if len(w) >= 2 and w not in _QA_GENERIC_TOKENS]` and `norm_tokens = [w for w in norm.split() if len(w) >= 2 and w not in _QA_GENERIC_TOKENS]`.
  - If `not cand_distinct`: return `True` (nothing distinctive to require).
  - Count `hits`: tokens `cw` in `cand_distinct` where `cw in norm_tokens` or any `nw in norm_tokens` has `fuzz.ratio(cw, nw) >= 85.0`.
  - Return `False` if `hits == 0` OR (`len(cand_distinct) >= 2` and `hits / len(cand_distinct) < 0.5`). Otherwise return `True`.

- [ ] **Step 2: Gate Level-2 `expanded` candidates in `match_qa_3_levels()` (`L323-379`)**
  - On `q_norm` (`L334`): require `_has_meaningful_qa_overlap(norm, q_norm)` before updating `best_expanded`.
  - On `cand` (`L376`): require `_has_meaningful_qa_overlap(norm, cand)` before updating `best_expanded`.
  - Keep Level-1 `exact` (`L302-321`) and Level-3 `related` (`L381-396`) unchanged.

- [ ] **Step 3: Add `has_product_buy_browse_intent(norm: str) -> bool` and apply in `route_message()` (`L800-831`)**
  - `has_product_buy_browse_intent(norm)`:
    - Buy/availability cue regex: `r"\b(?:muon mua|can mua|tim mua|mua|co ban|ban sao|ban nhu the nao|xem gia|mua thu)\b"`.
    - Explicit QA info cue regex: `r"\b(?:tac dung|loi ich|tot cho|bao quan|cach dung|cach ngam|gion|sieu thi|vung nuoi|nha may|quy trinh|cong nghe|ky luc|oem|gia cong|bao lau|het han|thanh phan)\b"`.
    - Return `bool(re.search(buy_rx, norm) and not re.search(info_rx, norm))`.
  - In `route_message()` (`L813-821`), before returning `branch = "company_qa"`:
    - Check `is_protected_qa = qa_level == "exact" or bool(qa_match.get("is_trap")) or qa_match.get("category") in {"thong_tin_cong_ty", "mua_si_ngoai_43_sku", "cau_bay"}`.
    - If `matched_prods and not is_protected_qa and has_product_buy_browse_intent(norm)`: skip the `company_qa` return so execution falls through to `if matched_prods:` (`L823`, returning `branch = "product_price_recommend"`, `qa_match = None`).

---

### Task 2: Sync Parity Guard in `app/engine.py`

**Files:**
- Modify: `app/engine.py:46`, `app/engine.py:1068-1077`

**Interfaces:**
- Consumes: `has_product_buy_browse_intent` from `app/matcher.py`.

- [ ] **Step 1: Import `has_product_buy_browse_intent` at `app/engine.py:46`**
- [ ] **Step 2: Clear non-exact, non-protected `qa_match` on buy/browse product intent (`app/engine.py:1068-1077`)**
  - Extend the condition at `L1073` to `(wants_spec or asks_price or self._has_pronoun_ref(norm_query_raw) or (matched_level != "exact" and has_product_buy_browse_intent(norm_query)))` so `qa_match = None` stays consistent inside `ChatEngine`.

- [ ] **Step 3: Phase 1 Verification**
  Run:
  ```powershell
  python -m pytest tests/test_round1_regressions.py tests/test_round2_regressions.py tests/test_order_catalog_root_regressions.py tests/test_accuracy_regressions.py -v
  ```
  Expected: ALL pass.

---

# PHASE 2 — Add Regression Tests & Run Full Verification

### Task 3: Add Regression Test `test_05_buy_and_availability_queries_never_hijacked_by_fuzzy_qa`

**Files:**
- Modify: `tests/test_accuracy_regressions.py:225-240`

**Interfaces:**
- Consumes: `accuracy_client`, `_ask`, `main_mod.db` (`tests/test_accuracy_regressions.py`).

- [ ] **Step 1: Append `test_05_buy_and_availability_queries_never_hijacked_by_fuzzy_qa(accuracy_client)` in `tests/test_accuracy_regressions.py`**
  - Upsert 2 more rong nho SKUs (`DT-RH100`, `DT-RH240`) and the 5 real Q&A records (`DT14`, `DT29`, `DT30`, `DT31`, `DT36`) onto `main_mod.db`.
  - Assert **buy/availability queries** (`"tôi muốn mua rong nho"`, `"mua rong nho"`, `"cần mua rong nho"`, `"tìm mua rong nho"`, `"có bán rong nho không"`, `"shop bán rong nho không"`, `"rong nho bán sao"`, `"mua rong nho ở đâu"`) satisfy:
    - `r["intent"] == "product_price_recommend"`
    - `len(r["cards"]) >= 1`
    - `"vitamin"` not in `r["reply"].lower()` and `"siêu thị"` not in `r["reply"].lower()`
  - Assert **genuine Q&A queries** (`"ăn rong nho có tác dụng gì"`, `"rong nho có tốt cho sức khỏe không"`, `"rong nho có bán ở siêu thị không"`, `"rong nho bảo quản sao"`, `"cách ngâm rong nho ăn có giòn không"`, `"vùng nuôi rong nho ở đâu"`) satisfy:
    - `r["intent"] == "company_qa"` (or expected QA reply keywords: `"vitamin"`, `"siêu thị"`, `"bảo quản"`/`"lạnh"`, `"giòn"`, `"ninh hòa"`/`"khánh hòa"`).

- [ ] **Step 2: Run full regression suite & live-DB routing sweep**
  Run:
  ```powershell
  python -m pytest tests/test_accuracy_regressions.py -v
  python -m pytest -q -k "not test_00_real_workspace_stays_empty_shell"
  ```
  Expected: `test_accuracy_regressions.py` passes `100%`; full filtered suite passes (`124+ passed`).
  Also run a quick one-off read-only python check against `dt_chatbot.db` for `"tôi muốn mua rong nho"`, `"có bán rong nho không"`, `"mua rong nho"`, and `"ăn rong nho có tác dụng gì"` to confirm live DB routing matches expectations.
