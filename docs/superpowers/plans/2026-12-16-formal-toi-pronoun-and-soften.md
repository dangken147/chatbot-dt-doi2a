# Formal `"tôi"` → `"quý khách"` & Anti-Repetition Pronoun Plan

> **For agentic workers:** Execute Phase 1 then Phase 2 strictly in order. Run each phase's verification command before advancing. Keep diffs minimal and localized to `app/pronoun.py`, `app/llm_client.py`, `static/index.html`, and `tests/test_pronoun_formal_and_soften.py`.

**Goal:** Address customers who use formal `"tôi"` as `"quý khách"` (0ms deterministic, no external Graph API calls), enforce a strict pronoun specificity hierarchy so `"tôi"` never downgrades known gender/age pronouns and Tier-2 names upgrade `"quý khách"`, soften repeated subject-position `"anh/chị"` to `"mình"` for neutral/unknown customers (`"mình"`/`"tui"`/`""`), lock LLM prompts against guessing gender, and add `"quý khách"` to the Admin UI pronoun selector.

**Architecture:** `app/engine.py` already delegates resolution and rendering to `resolve_pronoun()` / `apply_pronoun()`, and `app/main.py` already validates `PATCH /api/conversations/{user_id}/profile` against `VALID_PRONOUNS`. Therefore no edits are needed in `app/engine.py` or `app/main.py` — all logic lives cleanly in `app/pronoun.py`, `app/llm_client.py`, and `static/index.html`.

**Tech Stack:** Python 3.10+, FastAPI, SQLite, vanilla HTML/JS (`static/index.html`), `pytest`.

## Global Constraints
- Run tests via `python -m pytest` (bare `pytest` fails with `ModuleNotFoundError: No module named 'app'`).
- Exclude pre-existing live-workspace failure with `-k "not test_00_real_workspace_stays_empty_shell"` (current baseline: `131 passed` after the cart/qty fix commit).
- Preserve existing `test_20_pronoun_3_tier_detection_persistence_and_homonym_guards` assertions verbatim (including `'gọi khách là "anh"'` in LLM `<reminder>` and `apply_pronoun(..., "chị"|"cô"|"chú")`).
- Do NOT call Facebook Graph API or add external network calls.
- Do NOT touch `app/engine.py`, `app/main.py`, `app/matcher.py`, `app/order_flow.py`, `static/graph.html`, `static/ai_map.html`, or `data/`.
- In `static/index.html`: never put `${esc(` inside `onclick|onchange|oninput|ontoggle`; keep `npx.cmd -y modern-web-guidance@latest legacy-scan static --json` at `0 findings`.
- Keep all Vietnamese copy and regex patterns verbatim as specified.

## Review Focus
1. **Homonym/noise guards for `"tôi"` / `"toi"`:** `"tối nay"`, `"giao tới Nha Trang"`, `"tội nghiệp"`, `"tỏi đen"`, `"buoi toi"`, `"giao toi"` must return `""` (never `"quý khách"`). `"mình muốn mua"` and `"tui lấy 2 gói"` must also return `""`.
2. **Specificity hierarchy (no downgrade, clean upgrade):** Known `"chị"` + later `"Tôi ở Nha Trang"` stays `"chị"`. `"Tôi muốn đặt SP-01"` (`"quý khách"`) + later name `"Trần Văn Nam"` upgrades to `"anh"`. Explicit `"gọi tôi là quý khách"` overrides `"chị"` → `"quý khách"`. `"tôi là nam"` → `"anh"`.
3. **No ambiguous object `"mình"`:** In `apply_pronoun(reply, "")`, keep the 1st `"anh/chị"`, soften 2nd+ subject-position `"anh/chị"` (`"Anh/chị nhắn..."` → `"Mình nhắn..."`), and NEVER replace object/prepositional phrases (`"cho anh/chị"`, `"của anh/chị"`, `"gửi anh/chị"`, `"với anh/chị"`).
4. **No elder self-ref leak on `"quý khách"`:** `apply_pronoun("Dạ em chào anh/chị ạ!", "quý khách", "nam")` must produce `"Dạ em chào quý khách ạ!"` (keeps `"em"`, never `"con"`/`"cháu"`).
5. **LLM guardrail when pronoun is empty or `"quý khách"`:** Both `_build_upbase_question()` and `generate_llm_reply()` `<reminder>` must explicitly prevent LLM from guessing `"anh"`, `"chị"`, or `"bạn"`.

---

## Phase 1: Core Pronoun Engine & LLM Prompt Guardrails

### Task 1: Upgrade `app/pronoun.py` with `"quý khách"`, specificity hierarchy, and `"anh/chị"` softening

**Files:**
- Modify: `app/pronoun.py:10-42`, `app/pronoun.py:96-205`

**Interfaces:**
- Produces in `app/pronoun.py`:
  - `SPECIFIC_PRONOUNS = {"anh", "chị", "cô", "chú", "bác"}`
  - `FORMAL_NEUTRAL_PRONOUN = "quý khách"`
  - `VALID_PRONOUNS = SPECIFIC_PRONOUNS | {FORMAL_NEUTRAL_PRONOUN}`
  - Updated `detect_pronoun_from_text(text: str) -> str`, `resolve_pronoun(current: str, text: str, full_name: str = "") -> str`, `apply_pronoun(reply: str, pronoun: str, region: str = "") -> str`.

- [ ] **Step 1: Add constants, `"quý khách"` explicit call, and formal `"tôi"` regexes (`L10-L70`)**
  - Define `SPECIFIC_PRONOUNS`, `FORMAL_NEUTRAL_PRONOUN`, `VALID_PRONOUNS`.
  - Extend `_EXPLICIT_CALL_RE` to include `quý\s+khách` (normalize whitespace `re.sub(r"\s+", " ", m.group(1).lower()).strip()`).
  - Add helper `_detect_explicit_pronoun(raw: str) -> str` checking `_EXPLICIT_CALL_RE`, `_EXPLICIT_MALE_RE` (`"anh"`), `_EXPLICIT_FEMALE_RE` (`"chị"`).
  - Add `_FORMAL_TOI_SUBJ_RE`, `_FORMAL_TOI_OBJ_RE`, and ASCII-only `_UNACCENTED_TOI_RE`:
    - `_FORMAL_TOI_SUBJ_RE`: `(?:^|[\s,;.!?])tôi\s+(?:muốn|cần|hỏi|đặt|lấy|mua|xem|tìm|chốt|nhận|ở|tên|dùng|uống|ăn|đang|sẽ|đã|chưa|thích|nhờ|xin|không|ko\b|có|biết|thấy|nghe|gửi)`
    - `_FORMAL_TOI_OBJ_RE`: `\b(?:cho|giúp|tư\s+vấn|báo\s+giá|lên\s+đơn|chốt|ship|giao|nhắn|gọi|gửi|của)\s+(?:giúp\s+|cho\s+)?tôi(?=$|[\s,;.!?])`
    - `_UNACCENTED_TOI_RE`: `(?:^|[\s,;.!?])toi\s+(?:muon|can|dat|mua|hoi|lay|xem|tim|chot)(?=$|[\s,;.!?])`
  - In `detect_pronoun_from_text(text)`: check `_detect_explicit_pronoun(raw)` first, then specific `anh/chị/cô/chú/bác` accented + unaccented rules, and ONLY if none matched, check `_FORMAL_TOI_SUBJ_RE` / `_FORMAL_TOI_OBJ_RE` (or `_UNACCENTED_TOI_RE` when `cleaned.isascii()`) -> return `FORMAL_NEUTRAL_PRONOUN`.

- [ ] **Step 2: Enforce specificity hierarchy in `resolve_pronoun(current, text, full_name="")` (`L160-L167`)**
  - Normalize `cur = (current or "").strip().lower()` and `raw = (text or "").strip().lower()`.
  - Order:
    1. `explicit = _detect_explicit_pronoun(raw)` -> if `explicit`: return `explicit`.
    2. `from_text = detect_pronoun_from_text(text)` -> if `from_text in SPECIFIC_PRONOUNS`: return `from_text`.
    3. If `cur in SPECIFIC_PRONOUNS`: return `cur`.
    4. `from_name = detect_pronoun_from_name(full_name)` -> if `from_name in SPECIFIC_PRONOUNS`: return `from_name`.
    5. If `from_text == FORMAL_NEUTRAL_PRONOUN`: return `FORMAL_NEUTRAL_PRONOUN`.
    6. If `cur == FORMAL_NEUTRAL_PRONOUN`: return `FORMAL_NEUTRAL_PRONOUN`.
    7. Return `""`.

- [ ] **Step 3: Soften repeated subject-position `"anh/chị"` in `apply_pronoun(reply, pronoun, region="")` (`L170-L204`)**
  - When `not reply`: return `reply`.
  - When `p in VALID_PRONOUNS`: keep existing placeholder substitution (now handles `"quý khách"` -> `"quý khách"` / `"Quý khách"` cleanly) and keep `em -> con/cháu` strictly for `p in {"cô", "chú", "bác"}`.
  - When `p not in VALID_PRONOUNS` (i.e. `""` / default `"anh/chị"`):
    - Add helper `_soften_repeated_anh_chi(reply: str) -> str`:
      - Track match index `seen` across `_PRONOUN_PLACEHOLDER_RE.finditer(reply)`.
      - Always keep the 1st occurrence (`seen == 1`) unchanged.
      - For `seen >= 2`, inspect text immediately before (`prefix = reply[:m.start()]`) and immediately after (`suffix = reply[m.end():]`):
        - Reject softening if `re.search(r"(?:^|\s)(?:cho|của|với|giúp|gửi|tới|đến|thương|hẹn|bên|cùng|chào|cảm\s+ơn)\s*$", prefix, re.IGNORECASE)` matches.
        - Soften to `"Mình"` (if `orig[0].isupper()`) or `"mình"` ONLY if `re.match(r"^\s+(?:nhắn|cho|cần|xem|chọn|muốn|đặt|ghi|nhập|kiểm\s+tra|gọi|để\s+lại|cứ|có\s+thể|vui\s+lòng|thử|tham\s+khảo|chốt|lấy|mua|dùng|uống|nghỉ|trả\s+lời|điền|xác\s+nhận|gửi|tiếp\s+tục|bấm|liên\s+hệ)\b", suffix, re.IGNORECASE)` matches.

---

### Task 2: Lock LLM Prompt Rules in `app/llm_client.py`

**Files:**
- Modify: `app/llm_client.py:360-366`, `app/llm_client.py:501-508`

**Interfaces:**
- Consumes: `FORMAL_NEUTRAL_PRONOUN` (or `"quý khách"`) from `app/pronoun.py`.

- [ ] **Step 1: Update `_build_upbase_question()` (`L361-L362`)**
  - If `customer_pronoun == "quý khách"`:
    `rules.append('Gọi khách là "quý khách" (xưng "em"), lịch sự trang trọng, không dùng "anh/chị" hay "bạn".')`
  - Elif `customer_pronoun`:
    `rules.append(f'Gọi khách là "{customer_pronoun}".')`
  - Else:
    `rules.append('Chưa rõ giới tính khách: xưng "em", gọi "anh/chị" (vế sau có thể đổi mềm sang "mình"), tuyệt đối không tự đoán "anh", "chị" hay "bạn".')`

- [ ] **Step 2: Update `generate_llm_reply()` `<reminder>` (`L502-L504`)**
  - If `customer_pronoun == "quý khách"`:
    `extra_rules.append(f'{rule_idx}. Xưng hô: gọi khách là "quý khách" (xưng "em"), lịch sự trang trọng, không dùng "anh/chị" hay "bạn".')`
  - Elif `customer_pronoun`:
    `extra_rules.append(f'{rule_idx}. Xưng hô: gọi khách là "{customer_pronoun}" (không dùng "anh/chị" chung chung).')`
  - Else:
    `extra_rules.append(f'{rule_idx}. Xưng hô: chưa rõ giới tính khách nên xưng "em", gọi "anh/chị" (vế sau có thể đổi mềm sang "mình" cho tự nhiên), tuyệt đối không tự đoán "anh", "chị" hay "bạn".')`
  - Increment `rule_idx += 1` in all 3 branches.

- [ ] **Step 3: Phase 1 Verification**
  Run:
  ```powershell
  python -m pytest tests/test_end_to_end.py -k "pronoun or region" -v
  ```
  Expected: All PASS.

---

## Phase 2: Admin UI Dropdown & Automated Regression Tests

### Task 3: Add `"quý khách"` to Admin UI Pronoun Dropdown

**Files:**
- Modify: `static/index.html:5540-5546`

- [ ] **Step 1: Update `pOpts` in `static/index.html:5543`**
  - Change `const pOpts = ["anh/chị", "anh", "chị", "cô", "chú", "bác"]`
    to `const pOpts = ["anh/chị", "quý khách", "anh", "chị", "cô", "chú", "bác"]`.

---

### Task 4: Add Comprehensive Regression Suite (`tests/test_pronoun_formal_and_soften.py`)

**Files:**
- Create: `tests/test_pronoun_formal_and_soften.py`

- [ ] **Step 1: Write 6 focused tests covering every Review Focus item**
  1. `test_detect_formal_toi_and_homonym_guards`: verifies accented `"tôi"` subject/object/possessive & strict ASCII `"toi muon dat hang"` -> `"quý khách"`, while `"tối nay"`, `"giao tới Nha Trang"`, `"tội nghiệp"`, `"tỏi đen"`, `"buoi toi"`, `"giao toi"`, `"mình muốn mua"`, `"tui lấy 2 gói"` -> `""`.
  2. `test_resolve_pronoun_specificity_hierarchy`: verifies `"quý khách"` + `"Trần Văn Nam"` -> `"anh"`; `"chị"` + `"Tôi ở Nha Trang"` -> `"chị"`; explicit `"gọi tôi là quý khách"` overrides `"chị"` -> `"quý khách"`; `"tôi là nam"` -> `"anh"`.
  3. `test_apply_pronoun_quy_khach_and_soften_repeated_anh_chi`: verifies `"quý khách"` preserves `"em"` (no `"con"`/`"cháu"`); empty `""` keeps 1st `"anh/chị"`, softens 2nd+ subject `"Anh/chị nhắn..."` -> `"Mình nhắn..."`, and preserves object `"cho anh/chị"` / `"của anh/chị"`.
  4. `test_chat_api_and_profile_patch_support_quy_khach_and_name_upgrade`: multi-turn `/api/chat` (`"Tôi muốn xem giá SP-01"` -> `customer_pronoun == "quý khách"`, no `"anh/chị"` in reply; then `"Đặt hàng SP-01"` + `"Trần Văn Nam"` upgrades to `"anh"`) + `PATCH /api/conversations/{uid}/profile` with `{"customer_pronoun": "quý khách"}` returns `200` and persists.
  5. `test_llm_prompt_guardrails_for_quy_khach_and_unknown`: verifies `_build_upbase_question()` and mocked `generate_llm_reply()` `<reminder>` contain the `"quý khách"` rule when `customer_pronoun="quý khách"` and the anti-guessing guardrail when `customer_pronoun=""`.
  6. `test_index_html_pronoun_dropdown_includes_quy_khach`: verifies `"quý khách"` is in `static/index.html` `pOpts` and zero inline `${esc(` XSS patterns exist.

- [ ] **Step 2: Phase 2 & Final Verification**
  Run:
  ```powershell
  python -m pytest tests/test_pronoun_formal_and_soften.py -v
  npx.cmd -y modern-web-guidance@latest legacy-scan static --json
  python -m pytest -q -k "not test_00_real_workspace_stays_empty_shell"
  ```
  Expected: `test_pronoun_formal_and_soften.py` passes `6/6`; `legacy-scan` reports `0 findings`; full filtered suite passes (`137 passed`). Report `git diff --stat` and test results.
