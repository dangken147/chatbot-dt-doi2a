from pathlib import Path
import sqlite3

from fastapi.testclient import TestClient

import app.config as cfg
import app.database as db_mod
import app.engine as eng_mod
import app.main as main_mod


def test_local_operator_takeover_pauses_bot_and_saves_staff_reply(tmp_path: Path, monkeypatch):
    test_db = db_mod.Database(tmp_path / "operator.db")
    monkeypatch.setattr(main_mod, "db", test_db)
    monkeypatch.setattr(main_mod, "engine", eng_mod.ChatEngine(test_db))
    monkeypatch.setattr(cfg.settings, "admin_password", "")
    client = TestClient(main_mod.app)

    mode_res = client.patch(
        "/api/conversations/local_customer/mode", json={"mode": "human"}
    )
    assert mode_res.status_code == 200

    inbound = client.post(
        "/api/chat",
        json={"user_id": "local_customer", "channel": "web", "message": "Tôi cần nhân viên hỗ trợ"},
    )
    assert inbound.status_code == 200
    assert inbound.json()["reply"] == ""
    assert test_db.count_conversation_messages("local_customer") == 1

    staff = client.post(
        "/api/conversations/local_customer/messages",
        json={"message": "Dạ nhân viên đang kiểm tra yêu cầu của anh/chị ạ."},
    )
    assert staff.status_code == 200
    saved = test_db.get_conversation_messages("local_customer")
    assert saved[-1]["role"] == "agent"
    assert "đang kiểm tra" in saved[-1]["message"]

    bot_res = client.patch(
        "/api/conversations/local_customer/mode", json={"mode": "bot"}
    )
    assert bot_res.status_code == 200
    assert test_db.get_conversation_mode("local_customer") == "bot"


def test_operator_controls_are_present_in_admin_ui():
    html = (Path(__file__).resolve().parents[1] / "static" / "index.html").read_text(
        encoding="utf-8"
    )
    assert "id=\"takeoverBtn\"" in html
    assert "data-open-support-user" in html
    assert "Nhập tin nhắn với tư cách nhân viên" in html


def test_customer_simulator_page_is_served_by_local_app(monkeypatch):
    monkeypatch.setattr(cfg.settings, "admin_password", "")
    response = TestClient(main_mod.app).get("/customer-sim")
    assert response.status_code == 200
    assert "Giả lập phía khách" in response.text
    assert "Nhân viên đang hỗ trợ" in response.text


def test_support_ticket_escalate_tool_and_safe_known_phone(tmp_path: Path, monkeypatch):
    """Kiểm chứng AgentToolExecutor.escalate_to_human tạo ticket, cập nhật SĐT và không bắt MST."""
    from app.agent_tools import AgentToolExecutor

    test_db = db_mod.Database(tmp_path / "complaint_phone.db")
    eng = eng_mod.ChatEngine(test_db)

    assert eng._extract_known_phone("MST công ty anh là 0101234567", []) == ""
    assert (
        eng._extract_known_phone(
            "gọi cho anh nhé",
            [
                {"role": "user", "content": "số cũ 0911111111"},
                {"role": "user", "content": "đổi sang 0988888888"},
            ],
        )
        == "0988888888"
    )

    uid = "w122_phone_check"
    session = test_db.get_session(uid)
    ex1 = AgentToolExecutor(
        db=test_db, user_id=uid, channel="web", session=session, turn_id=1,
        identity={"brand_name": "DT Food", "hotline": "0833 83 11 83"},
        company_profile={}, promotions={}, policies_cfg={},
        products=[], qa_list=[], raw_user_message="Hàng giao bị vỡ",
    )
    r1 = ex1.execute("escalate_to_human", {"reason": "Khiếu nại hàng bể vỡ"})
    assert r1["ok"] is True
    assert ex1.support_saved is not None
    assert ex1.support_saved["phone"] == ""

    ex2 = AgentToolExecutor(
        db=test_db, user_id=uid, channel="web", session=session, turn_id=2,
        identity={"brand_name": "DT Food", "hotline": "0833 83 11 83"},
        company_profile={}, promotions={}, policies_cfg={},
        products=[], qa_list=[], raw_user_message="033655497",
    )
    ex2.execute("escalate_to_human", {"reason": "Bổ sung SĐT", "customer_phone": "033655497"})
    assert test_db.list_support_tickets()[0]["phone"] == ""

    ex3 = AgentToolExecutor(
        db=test_db, user_id=uid, channel="web", session=session, turn_id=2,
        identity={"brand_name": "DT Food", "hotline": "0833 83 11 83"},
        company_profile={}, promotions={}, policies_cfg={},
        products=[], qa_list=[], raw_user_message="0336555497",
    )
    ex3.execute("escalate_to_human", {"reason": "Bổ sung SĐT", "customer_phone": "0336555497"})
    tickets = test_db.list_support_tickets()
    assert len(tickets) == 1
    assert tickets[0]["phone"] == "0336555497"


def test_support_ticket_can_be_deleted_from_api_and_ui(tmp_path: Path, monkeypatch):
    test_db = db_mod.Database(tmp_path / "delete_support.db")
    ticket = test_db.create_support_ticket(
        {"user_id": "delete_me", "reason": "Cần hỗ trợ", "original_message": "Test"}
    )
    monkeypatch.setattr(main_mod, "db", test_db)
    monkeypatch.setattr(cfg.settings, "admin_password", "")
    client = TestClient(main_mod.app)

    response = client.delete(f"/api/support/{ticket['id']}")
    assert response.status_code == 200
    assert test_db.list_support_tickets() == []
    assert client.delete(f"/api/support/{ticket['id']}").status_code == 404

    html = (Path(__file__).resolve().parents[1] / "static" / "index.html").read_text(
        encoding="utf-8"
    )
    assert "deleteSupportTicket" in html


def test_legacy_automatic_human_mode_does_not_pause_bot(tmp_path: Path):
    db_path = tmp_path / "legacy_mode.db"
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            "CREATE TABLE conversation_control (user_id TEXT PRIMARY KEY, mode TEXT NOT NULL, updated_at TEXT NOT NULL)"
        )
        conn.execute(
            "INSERT INTO conversation_control (user_id, mode, updated_at) VALUES (?, ?, ?)",
            ("old_auto_handoff", "human", "2026-12-24 09:00:00"),
        )
    migrated_db = db_mod.Database(db_path)
    assert migrated_db.get_conversation_mode("old_auto_handoff") == "bot"
    migrated_db.set_conversation_mode("old_auto_handoff", "human", source="manual")
    assert migrated_db.get_conversation_mode("old_auto_handoff") == "human"


def test_webhook_messenger_and_zalo_pause_in_human_mode_and_operator_delivers(tmp_path: Path, monkeypatch):
    """Fix #1: Webhook Messenger/Zalo tạm dừng bot khi mode=human và tin nhân viên gửi ra kênh ngoài."""
    test_db = db_mod.Database(tmp_path / "webhook_human.db")
    monkeypatch.setattr(main_mod, "db", test_db)
    monkeypatch.setattr(main_mod, "engine", eng_mod.ChatEngine(test_db))
    monkeypatch.setattr(cfg.settings, "admin_password", "")
    monkeypatch.setattr(cfg.settings, "meta_page_access_token", "fake_meta_token")
    monkeypatch.setattr(cfg.settings, "zalo_bot_token", "fake_zalo_token")
    sent_meta: list[tuple[str, str]] = []
    sent_zalo: list[tuple[str, str]] = []

    async def fake_meta_send(recipient_id: str, text: str) -> bool:
        sent_meta.append((recipient_id, text))
        return True

    async def fake_zalo_send(chat_id: str, text: str) -> dict:
        sent_zalo.append((chat_id, text))
        return {"ok": True}

    monkeypatch.setattr(main_mod, "_send_meta_message", fake_meta_send)
    monkeypatch.setattr(main_mod, "zalo_send_text", fake_zalo_send)
    client = TestClient(main_mod.app)

    test_db.set_conversation_mode("fb_psid99", "human", source="manual")
    meta_res = client.post(
        "/api/webhook/simulate",
        json={"sender_id": "psid99", "text": "Alo shop còn đó không", "is_echo": False},
    ).json()
    assert meta_res["processed"][0]["reply"] == ""
    assert meta_res["processed"][0]["mode_used"] == "human_handoff"
    assert sent_meta == []

    op_meta = client.post(
        "/api/conversations/fb_psid99/messages",
        json={"message": "Dạ em nhân viên hỗ trợ anh ngay ạ."},
    ).json()
    assert op_meta["delivered_external"] is True
    assert sent_meta == [("psid99", "Dạ em nhân viên hỗ trợ anh ngay ạ.")]

    test_db.set_conversation_mode("zalo_z99", "human", source="manual")
    zalo_res = client.post(
        "/api/webhook/zalo/simulate",
        json={"chat_id": "z99", "text": "Nhắn lại giúp mình", "display_name": "Ken"},
    ).json()
    assert zalo_res["processed"][0]["reply"] == ""
    assert zalo_res["processed"][0]["mode_used"] == "human_handoff"
    assert sent_zalo == []

    op_zalo = client.post(
        "/api/conversations/zalo_z99/messages",
        json={"message": "Dạ nhân viên Zalo đang hỗ trợ anh ạ."},
    ).json()
    assert op_zalo["delivered_external"] is True
    assert sent_zalo == [("z99", "Dạ nhân viên Zalo đang hỗ trợ anh ạ.")]

