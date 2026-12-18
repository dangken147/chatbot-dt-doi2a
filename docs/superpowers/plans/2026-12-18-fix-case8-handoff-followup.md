# Fix Case #8: Handoff Phrasing & Post-Handoff Continuity

> **For OpenCode:** Execute Phase 1 → Phase 2 in order. Only modify `app/engine.py` and `tests/test_gd2_handoff_and_complaints.py`. Do NOT modify `data/`, `static/`, or `app/database.py`.

## Goal
1. Fix duplicated `"hoặc ... hoặc ..."` and off-topic `"tên sản phẩm"` phrasing in the 2-turn uncertainty handoff reply (`app/engine.py:2777-2782`).
2. Keep `intent == "handoff"` (`deterministic_handoff`) on Turn 3+ when the previous assistant turn already handed off to staff and the current turn still falls into fallback—without creating duplicate support tickets.
3. Expand `test_04_unbacked_contract_escrow_procedure_never_hallucinates_and_escalates` in `tests/test_gd2_handoff_and_complaints.py` to cover Turn 3 continuity and single-ticket invariant.

---

## Phase 1: `app/engine.py`

### Task 1.1: Clean up uncertainty handoff phrasing & preserve post-handoff state
**File:** `app/engine.py` (around lines `2763-2800`)

In the `else:` fallback branch inside `_chat_impl`:
1. Keep `prev_was_fallback`:
   ```python
   prev_was_fallback = any(
       k in prev_assistant.lower()
       for k in ("chưa có thông tin khớp", "chưa hiểu đúng ý", "chưa hiểu rõ ý")
   )
   ```
2. Add `prev_was_handoff`:
   ```python
   prev_was_handoff = any(
       k in prev_assistant.lower()
       for k in ("đã chuyển cho nhân viên hỗ trợ", "đã chuyển nhân viên hỗ trợ")
   )
   ```
3. In `if is_meaningful_uncertain_followup:` (lines `2776-2784`), replace the `draft` with:
   ```python
   brand_part = f" {brand_name}" if brand_name else ""
   contact_part = (
       f" để lại SĐT hoặc gọi Hotline {hotline}"
       if hotline
       else " để lại SĐT hoặc lời nhắn chi tiết"
   )
   draft = (
       f"Dạ em xin lỗi vì chưa chắc chắn về nội dung này, em đã chuyển cho nhân viên hỗ trợ{brand_part} rồi ạ.\n"
       f"Anh/chị{contact_part} để nhân viên liên hệ hỗ trợ trực tiếp nhé!"
   )
   ```
4. Right after `if is_meaningful_uncertain_followup:`, add `elif prev_was_handoff:` (before `elif prev_was_fallback or confusion_hit:`):
   ```python
   elif prev_was_handoff:
       phone_m = re.search(r"0\d{9}", re.sub(r"[\s\.\-]", "", text))
       hot_part = f" hoặc gọi Hotline {hotline}" if hotline else ""
       if phone_m:
           draft = (
               f"Dạ em đã ghi nhận SĐT {phone_m.group(0)} và chuyển kèm yêu cầu trước đó cho nhân viên hỗ trợ rồi ạ.\n"
               f"Nhân viên sẽ liên hệ anh/chị trong thời gian sớm nhất{hot_part} nhé!"
           )
       else:
           draft = (
               f"Dạ yêu cầu của anh/chị đã được chuyển cho nhân viên hỗ trợ rồi ạ.\n"
               f"Anh/chị vui lòng để lại SĐT{hot_part} để nhân viên liên hệ phản hồi trực tiếp nhé!"
           )
       intent = "handoff"
       mode_used = "deterministic_handoff"
   ```
   (Do NOT call `create_support_ticket` here so `support_saved` stays `None` and no duplicate ticket is created.)

**Phase 1 Check:**
```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_gd2_handoff_and_complaints.py -v
```

---

## Phase 2: `tests/test_gd2_handoff_and_complaints.py`

### Task 2.1: Cover Turn 3 post-handoff continuity in `test_04`
**File:** `tests/test_gd2_handoff_and_complaints.py` (lines `126-136`)

Extend `test_04_unbacked_contract_escrow_procedure_never_hallucinates_and_escalates` after `r2`:
```python
    assert "hoặc" not in r2["reply"].lower() or r2["reply"].lower().count("hoặc") == 1
    assert "tên sản phẩm" not in r2["reply"].lower()

    r3 = _chat(client, uid, "em kiểm tra giúp anh điều khoản bảo lãnh ngân hàng đó nha")
    assert r3["intent"] == "handoff", r3
    assert r3["mode_used"] == "deterministic_handoff", r3
    assert "chưa có thông tin khớp" not in r3["reply"].lower(), r3
    assert "đã được chuyển cho nhân viên hỗ trợ" in r3["reply"].lower(), r3
    assert r3["support_saved"] is None
    assert len(db.list_support_tickets()) == 1
```

**Phase 2 Verification:**
```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_gd2_handoff_and_complaints.py -v
.\.venv\Scripts\python.exe -m pytest -q -k "not test_00_real_workspace_stays_empty_shell"
```
Expected: `tests/test_gd2_handoff_and_complaints.py` → `4 passed`; full filtered suite → `204 passed, 1 deselected`.
