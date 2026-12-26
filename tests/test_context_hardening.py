"""TDD tests cho Context Hardening: Auto-Compact, compact_state injection, multi-search merge, items_mode, stale confirmation và last_order."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from app import agent_core, config
from app.agent_core import AgentCore
from app.agent_tools import AgentToolExecutor
from app.config import Settings
from app.database import Database
from app.engine import ChatEngine
from app.guardrails import compact_session_history
from tests.test_agent_core import _enable_live_settings, _run_turn
from tests.test_agent_tools import (
    _sample_identity,
    _sample_policies,
    _sample_profile,
    _sample_promotions,
    _sample_qa,
)
from tests.test_case44_hardening import _realistic_catalog


def _make_db_and_exec(
    tmp_path: Path,
    *,
    session: dict[str, Any] | None = None,
    turn_id: int = 1,
    known_phone: str = "",
) -> tuple[Database, AgentToolExecutor, dict[str, Any]]:
    db = Database(tmp_path / "ctx_hardening.db")
    db.upsert_products(_realistic_catalog())
    for q in _sample_qa():
        db.upsert_qa(q)
    sess = session if session is not None else db.get_session("u_ctx")
    sess.setdefault("order_state", {})["turn_id"] = turn_id
    ex = AgentToolExecutor(
        db=db,
        user_id="u_ctx",
        channel="messenger",
        session=sess,
        turn_id=turn_id,
        identity=_sample_identity(),
        company_profile=_sample_profile(),
        promotions=_sample_promotions(),
        policies_cfg=_sample_policies(),
        products=db.get_all_products(),
        qa_list=db.get_all_qa(),
        known_customer_phone=known_phone,
        dry_run=False,
    )
    return db, ex, sess


def test_default_compact_settings_are_10_and_6(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    empty_env = tmp_path / ".env"
    empty_env.write_text("", encoding="utf-8")
    monkeypatch.setattr(config, "ENV_PATH", empty_env)
    monkeypatch.delenv("COMPACT_AFTER_MESSAGES", raising=False)
    monkeypatch.delenv("COMPACT_KEEP_RECENT", raising=False)
    s = Settings()
    assert s.compact_after_messages == 10
    assert s.compact_keep_recent == 6


def test_compact_session_history_avoids_premature_compaction_and_extracts_early_delivery_info() -> None:
    # 2 lượt với danh sách sản phẩm ~1500 ký tự (<= 6*450=2700) KHÔNG được nén sớm
    short_hist = [
        {"role": "user", "content": "cho anh vài sản phẩm cho bé 5 tuổi, ngân sách dưới 300k"},
        {"role": "assistant", "content": "A" * 700},
        {"role": "user", "content": "phí ship sao em"},
        {"role": "assistant", "content": "B" * 700},
    ]
    kept_short, state_short, did_short = compact_session_history(
        short_hist, {}, products=_realistic_catalog(), threshold=6, keep_recent=4
    )
    assert did_short is False
    assert len(kept_short) == 4
    assert not state_short.get("compacted_count")

    # Hội thoại dài 12 tin (> threshold=10) -> nén tin cũ và trích đúng tên, địa chỉ, SĐT (bỏ hotline), đối tượng, ngân sách
    long_hist = [
        {"role": "user", "content": "chào em, anh tên Trần Văn Nam, sđt 0905123456, địa chỉ 25 Lê Lợi, Nha Trang"},
        {"role": "assistant", "content": "Dạ em chào anh Nam, Hotline bên em là 0833 83 11 83 ạ."},
        {"role": "user", "content": "nhà anh có bé 5 tuổi, ngân sách tầm 300k, địa chỉ shop ở đâu vậy em?"},
        {"role": "assistant", "content": "Dạ shop ở Nha Trang ạ."},
        {"role": "user", "content": "có mẫu nào ăn ngon không em"},
        {"role": "assistant", "content": "Dạ có yến trẻ em ạ."},
        {"role": "user", "content": "thanh toán QR được không em"},
        {"role": "assistant", "content": "Dạ có ạ."},
        {"role": "user", "content": "bảo quản sao em"},
        {"role": "assistant", "content": "Dạ bảo quản nơi khô ráo ạ."},
        {"role": "user", "content": "ship mấy ngày em"},
        {"role": "assistant", "content": "Dạ 2-4 ngày ạ."},
    ]
    kept, state, did = compact_session_history(
        long_hist, {}, products=_realistic_catalog(), threshold=10, keep_recent=6, known_skus=["KN-YKT70"]
    )
    assert did is True
    assert len(kept) == 6
    assert state.get("customer_name") == "Trần Văn Nam"
    assert "25 Lê Lợi, Nha Trang" in str(state.get("address") or "")
    assert state.get("phone") == "0905123456"
    assert "trẻ em" in str(state.get("audience") or "")
    assert state.get("budget") == "300.000đ"


def test_extract_known_phone_uses_compact_state_fallback_and_ignores_hotline(tmp_path: Path) -> None:
    db = Database(tmp_path / "phone.db")
    eng = ChatEngine(db)
    # History không còn SĐT vì đã nén -> lấy từ compact_state["phone"]
    phone = eng._extract_known_phone(
        "chốt đơn giúp anh",
        [{"role": "user", "content": "ship mấy ngày em"}],
        hotline="0833 83 11 83",
        compact_state={"phone": "0905888999"},
    )
    assert phone == "0905888999"

    # Nếu compact_state lỡ lưu trùng hotline công ty -> phải từ chối
    bad_phone = eng._extract_known_phone(
        "chốt đơn giúp anh",
        [],
        hotline="0833 83 11 83",
        compact_state={"phone": "0833831183"},
    )
    assert bad_phone == ""


def test_agent_injects_compact_state_into_prompt_without_whitelisting_budget_in_verifier(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _enable_live_settings(monkeypatch)
    db = Database(tmp_path / "budget_guard.db")
    db.upsert_products(_realistic_catalog())
    for q in _sample_qa():
        db.upsert_qa(q)

    session = db.get_session("u_budget")
    session["compact_state"] = {
        "customer_pronoun": "anh",
        "customer_region": "neutral",
        "compacted_count": 6,
        "audience": "trẻ em",
        "budget": "10.000đ",
        "customer_name": "Trần Văn Nam",
        "address": "25 Lê Lợi, Nha Trang",
        "phone": "0905123456",
        "skus": ["KN-YKT70"],
    }
    captured_sys: list[str] = []

    async def fake_hallucinate_budget_as_price(messages, tools, *, model, timeout_sec, **kw):
        captured_sys.extend(str(m["content"]) for m in messages if m["role"] == "system")
        return {
            "ok": True,
            "content": "Dạ mẫu yến trẻ em bên em chỉ có giá 10.000đ thôi anh Nam ạ!",
            "tool_calls": [],
            "model": model,
            "status_code": 200,
            "error": None,
        }

    monkeypatch.setattr(agent_core, "call_openai_with_tools", fake_hallucinate_budget_as_price)
    res = _run_turn(AgentCore(), db, session, "mẫu cho bé giá bao nhiêu em", turn_id=7)

    sys_blob = "\n".join(captured_sys)
    assert "trẻ em" in sys_blob
    assert "10.000đ" in sys_blob
    assert "Trần Văn Nam" in sys_blob
    assert "25 Lê Lợi, Nha Trang" in sys_blob
    # BẮT BUỘC chặn giá bịa 10.000đ dù 10.000đ nằm trong compact_state["budget"]!
    assert res["matched_level"].startswith("verifier_fallback:unverified_price")
    assert "10.000đ" not in res["reply"]


def test_multi_search_in_same_turn_merges_last_products_cards_and_indices(tmp_path: Path) -> None:
    _, ex, sess = _make_db_and_exec(tmp_path)

    r1 = ex.execute("search_products", {"audience": "tre em", "limit": 2})
    r2 = ex.execute("search_products", {"audience": "nguoi an kieng", "limit": 2})

    assert r1["count"] == 2
    assert r2["count"] == 2
    assert [p["index"] for p in r1["products"]] == [1, 2]
    assert [p["index"] for p in r2["products"]] == [3, 4]

    expected_skus = [p["sku"] for p in r1["products"]] + [p["sku"] for p in r2["products"]]
    assert sess["last_products"] == expected_skus
    assert [c["sku"] for c in ex.cards] == expected_skus
    # Giải mã số thứ tự phải khớp đúng cả 2 nhóm
    assert ex._resolve_sku("1")["sku"] == expected_skus[0]
    assert ex._resolve_sku("3")["sku"] == expected_skus[2]


def test_prepare_order_summary_items_mode_add_remove_and_replace(tmp_path: Path) -> None:
    _, ex, sess = _make_db_and_exec(tmp_path)

    # Khởi tạo đơn nháp 2 món
    r0 = ex.execute(
        "prepare_order_summary",
        {
            "items": [{"sku": "KN-YDP70", "qty": 2}, {"sku": "DT-RT100", "qty": 1}],
            "customer_name": "Nguyễn Văn A",
            "phone": "0905111222",
            "address": "12 Trần Phú, Nha Trang",
        },
    )
    assert r0["status"] == "ready_for_confirmation"
    assert sess["order_state"]["draft_order"]["items"] == [
        {"sku": "KN-YDP70", "qty": 2},
        {"sku": "DT-RT100", "qty": 1},
    ]

    # items_mode="add": thêm 1 Baby Joy + cộng thêm 1 KN-YDP70 không làm mất món cũ
    r_add = ex.execute(
        "prepare_order_summary",
        {"items": [{"sku": "BJVD", "qty": 1}, {"sku": "KN-YDP70", "qty": 1}], "items_mode": "add"},
    )
    assert r_add["status"] == "ready_for_confirmation"
    assert sess["order_state"]["draft_order"]["items"] == [
        {"sku": "KN-YDP70", "qty": 3},
        {"sku": "DT-RT100", "qty": 1},
        {"sku": "BJVD", "qty": 1},
    ]

    # items_mode="remove": bỏ DT-RT100, giữ lại 2 món còn lại
    r_rem = ex.execute(
        "prepare_order_summary",
        {"items": [{"sku": "DT-RT100", "qty": 1}], "items_mode": "remove"},
    )
    assert r_rem["status"] == "ready_for_confirmation"
    assert sess["order_state"]["draft_order"]["items"] == [
        {"sku": "KN-YDP70", "qty": 3},
        {"sku": "BJVD", "qty": 1},
    ]

    # Mặc định ("replace"): thay toàn bộ danh sách (tương thích ngược)
    r_rep = ex.execute(
        "prepare_order_summary",
        {"items": [{"sku": "BJVD", "qty": 2}]},
    )
    assert r_rep["status"] == "ready_for_confirmation"
    assert sess["order_state"]["draft_order"]["items"] == [{"sku": "BJVD", "qty": 2}]


def test_prepare_order_summary_autofills_early_name_and_address_from_compact_state(tmp_path: Path) -> None:
    db = Database(tmp_path / "autofill.db")
    sess = db.get_session("u_auto")
    sess["compact_state"] = {
        "customer_name": "Trần Văn Nam",
        "address": "25 Lê Lợi, Nha Trang",
        "phone": "0905123456",
    }
    _, ex, _ = _make_db_and_exec(tmp_path, session=sess, turn_id=5, known_phone="0905123456")

    res = ex.execute("prepare_order_summary", {"items": [{"sku": "KN-YDP70", "qty": 2}]})
    assert res["status"] == "ready_for_confirmation"
    assert "Trần Văn Nam" in res["summary_text"]
    assert "25 Lê Lợi, Nha Trang" in res["summary_text"]
    assert "0905123456" in res["summary_text"]


def test_stale_awaiting_confirmation_expires_after_two_intervening_turns(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _enable_live_settings(monkeypatch)
    db, ex3, sess = _make_db_and_exec(tmp_path, turn_id=3)
    r_sum = ex3.execute(
        "prepare_order_summary",
        {
            "items": [{"sku": "KN-YDP70", "qty": 2}],
            "customer_name": "Nguyễn Văn A",
            "phone": "0905111222",
            "address": "12 Trần Phú, Nha Trang",
        },
    )
    assert r_sum["status"] == "ready_for_confirmation"
    assert sess["order_state"]["draft_order"]["summary_turn_id"] == 3

    # Turn 5 (diff=2, xen 1 câu hỏi phụ): vẫn còn awaiting_confirmation nhưng prompt phải cảnh báo không chốt bằng "ok" cộc
    captured_sys_t5: list[str] = []

    async def capture_t5(messages, tools, *, model, timeout_sec, **kw):
        captured_sys_t5.extend(str(m["content"]) for m in messages if m["role"] == "system")
        return {"ok": True, "content": "Dạ anh nhắn Xác nhận nếu muốn em lên đơn nhé!", "tool_calls": [], "model": model, "status_code": 200, "error": None}

    monkeypatch.setattr(agent_core, "call_openai_with_tools", capture_t5)
    _run_turn(AgentCore(), db, sess, "ok em", turn_id=5)
    assert sess["order_state"]["draft_order"]["awaiting_confirmation"] is True
    assert "KHÔNG gọi confirm_order nếu khách chỉ nhắn 'ok'" in "\n".join(captured_sys_t5)

    # Turn 6 (diff=3, đã xen >=2 lượt): tự động hết hạn awaiting_confirmation + confirm_order bị khóa cứng!
    _, ex6, _ = _make_db_and_exec(tmp_path, session=sess, turn_id=6)
    res_stale = ex6.execute("confirm_order", {})
    assert res_stale["ok"] is False
    assert res_stale["error"] == "SUMMARY_STALE_RECONFIRM"
    assert sess["order_state"]["draft_order"]["awaiting_confirmation"] is False
    assert len(db.list_orders()) == 0


def test_confirm_order_saves_last_order_and_agent_grounds_post_order_recall(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _enable_live_settings(monkeypatch)
    db, ex1, sess = _make_db_and_exec(tmp_path, turn_id=1)
    ex1.execute(
        "prepare_order_summary",
        {
            "items": [{"sku": "KN-YDP70", "qty": 2}],
            "customer_name": "Nguyễn Văn A",
            "phone": "0905111222",
            "address": "12 Trần Phú, Nha Trang",
        },
    )
    _, ex2, _ = _make_db_and_exec(tmp_path, session=sess, turn_id=2)
    r_conf = ex2.execute("confirm_order", {})
    assert r_conf["ok"] is True
    last_order = sess["order_state"].get("last_order")
    assert isinstance(last_order, dict)
    assert last_order["id"] == 1
    assert last_order["total_price"] == 82000
    assert last_order["phone"] == "0905111222"

    # Sau nhiều lượt (history không còn tin chốt đơn), khách hỏi lại tổng tiền & mã đơn -> Agent trả đúng và PASS Verifier
    sess["history"] = [
        {"role": "user", "content": "shop ở đâu em"},
        {"role": "assistant", "content": "Dạ ở Nha Trang ạ."},
    ]
    captured_sys: list[str] = []

    async def fake_recall(messages, tools, *, model, timeout_sec, **kw):
        captured_sys.extend(str(m["content"]) for m in messages if m["role"] == "system")
        return {
            "ok": True,
            "content": "Dạ đơn hàng #1 vừa đặt của anh có tổng tiền hàng 82.000đ (chưa gồm phí ship), giao về 12 Trần Phú, Nha Trang ạ!",
            "tool_calls": [],
            "model": model,
            "status_code": 200,
            "error": None,
        }

    monkeypatch.setattr(agent_core, "call_openai_with_tools", fake_recall)
    res = _run_turn(AgentCore(), db, sess, "đơn vừa rồi mã mấy với tổng nhiêu em", turn_id=8)

    assert "82.000đ" in "\n".join(captured_sys)
    assert "82.000đ" in res["reply"]
    assert "#1" in res["reply"]
    assert not res["matched_level"].startswith("verifier_fallback:")


def test_reviewer_critical_fixes_verifier_isolation_remove_mode_and_post_order_confirm_phrase(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _enable_live_settings(monkeypatch)
    db, ex1, sess = _make_db_and_exec(tmp_path, turn_id=1)

    # Critical #2: items_mode="remove" khi giỏ trống TUYỆT ĐỐI không được thêm món!
    r_empty_rem = ex1.execute("prepare_order_summary", {"items": [{"sku": "BJVD", "qty": 1}], "items_mode": "remove"})
    assert r_empty_rem["status"] == "incomplete"
    assert r_empty_rem["draft"]["items"] == []
    assert any("chưa có sản phẩm" in err.lower() for err in r_empty_rem["invalid_fields"])

    # Tạo đơn nháp rồi xóa sạch -> phải xóa luôn draft_cart (không hồi sinh khi cập nhật SĐT)
    ex1.execute(
        "prepare_order_summary",
        {
            "items": [{"sku": "KN-YDP70", "qty": 2}],
            "customer_name": "Nguyễn Văn A",
            "phone": "0905111222",
            "address": "12 Lê Lợi khu freeship giảm giá 50% mua 1 tặng 1 10.000đ",
        },
    )
    # Critical #1: địa chỉ độc hại KHÔNG được lọt vào verified_facts
    assert all("freeship" not in f.lower() and "10.000" not in f for f in ex1.verified_facts)

    # Xóa sạch hết món trong giỏ -> draft_cart phải sạch
    r_clear = ex1.execute("prepare_order_summary", {"items": [{"sku": "KN-YDP70", "qty": 2}], "items_mode": "remove"})
    assert r_clear["draft"]["items"] == []
    assert not sess["order_state"].get("draft_cart")

    # Tạo lại & chốt đơn với địa chỉ chứa bẫy freeship/10.000đ -> last_order verifier facts KHÔNG được whitelist bẫy đó!
    ex1.execute(
        "prepare_order_summary",
        {
            "items": [{"sku": "KN-YDP70", "qty": 2}],
            "customer_name": "Nguyễn Văn A",
            "phone": "0905111222",
            "address": "12 Lê Lợi khu freeship 50% 10.000đ",
        },
    )
    _, ex2, _ = _make_db_and_exec(tmp_path, session=sess, turn_id=2)
    assert ex2.execute("confirm_order", {})["ok"] is True

    # Critical #1 kiểm tra: LLM bịa freeship/10.000đ dù address trong last_order chứa chuỗi đó -> VẪN BỊ CHẶN!
    async def fake_poison_addr_reply(messages, tools, *, model, timeout_sec, **kw):
        return {
            "ok": True,
            "content": "Dạ đơn hàng #1 của anh được freeship và giảm giá chỉ còn 10.000đ ạ!",
            "tool_calls": [],
            "model": model,
            "status_code": 200,
            "error": None,
        }

    monkeypatch.setattr(agent_core, "call_openai_with_tools", fake_poison_addr_reply)
    res_bad = _run_turn(AgentCore(), db, sess, "đơn vừa rồi sao em", turn_id=3)
    assert res_bad["matched_level"].startswith("verifier_fallback:")

    # Critical #3: LLM trả lời tra cứu đơn thật bằng cụm "đã được chốt thành công" -> KHÔNG bị _FAKE_ORDER_CONFIRM_RE phá!
    async def fake_real_recall_confirm_phrase(messages, tools, *, model, timeout_sec, **kw):
        return {
            "ok": True,
            "content": "Dạ đơn hàng #1 của anh đã được chốt thành công với tổng tiền hàng 82.000đ (chưa gồm phí ship) ạ!",
            "tool_calls": [],
            "model": model,
            "status_code": 200,
            "error": None,
        }

    monkeypatch.setattr(agent_core, "call_openai_with_tools", fake_real_recall_confirm_phrase)
    res_ok = _run_turn(AgentCore(), db, sess, "đơn vừa rồi mã mấy em", turn_id=4)
    assert "đã được chốt thành công" in res_ok["reply"]
    assert "chưa được ghi nhận" not in res_ok["reply"]


def test_reviewer_important_regex_hygiene_and_forward_multi_search_fallback(tmp_path: Path) -> None:
    # Important #5 & #8: không bắt nhầm "xem tên sản phẩm", "em tên gì", "giao về Hà Nội mất mấy ngày";
    # vẫn bắt đúng địa chỉ trước dấu chấm + câu hỏi và bỏ qua hotline trong tin user để lấy SĐT thật phía sau!
    hist = [
        {"role": "user", "content": "cho anh xem tên sản phẩm này, em tên gì thế?"},
        {"role": "assistant", "content": "Dạ em là trợ lý AI ạ."},
        {"role": "user", "content": "giao về Hà Nội mất mấy ngày em, gọi hotline 0833 83 11 83 bận nên gọi lại anh số 0905777888"},
        {"role": "assistant", "content": "Dạ 2-4 ngày ạ."},
        {"role": "user", "content": "địa chỉ 25 Lê Lợi, Nha Trang. Phí ship bao nhiêu vậy em?"},
        {"role": "assistant", "content": "Dạ để em báo phí ship ạ."},
        {"role": "user", "content": "ok"},
        {"role": "assistant", "content": "Dạ"},
    ]
    _, state, did = compact_session_history(
        hist, {}, products=_realistic_catalog(), threshold=6, keep_recent=2, hotline="0833 83 11 83"
    )
    assert did is True
    assert not state.get("customer_name")
    assert state.get("phone") == "0905777888"
    assert state.get("address") == "25 Lê Lợi, Nha Trang"

    # Important #6: multi-search fallback_render giữ đúng thứ tự xuôi 1..4 và chỉ có 1 tiêu đề
    _, ex, _ = _make_db_and_exec(tmp_path)
    ex.execute("search_products", {"audience": "tre em", "limit": 2})
    ex.execute("search_products", {"audience": "nguoi an kieng", "limit": 2})
    assert ex.fallback_render.count("Dạ em gửi các mẫu phù hợp") == 1
    assert ex.fallback_render.index("1.") < ex.fallback_render.index("2.") < ex.fallback_render.index("3.") < ex.fallback_render.index("4.")

