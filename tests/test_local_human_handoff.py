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


def test_product_complaint_waits_for_valid_ten_digit_phone(tmp_path: Path, monkeypatch):
    test_db = db_mod.Database(tmp_path / "complaint_phone.db")
    monkeypatch.setattr(main_mod, "db", test_db)
    monkeypatch.setattr(main_mod, "engine", eng_mod.ChatEngine(test_db))
    monkeypatch.setattr(cfg.settings, "admin_password", "")
    monkeypatch.setattr(cfg.settings, "llm_mode", "offline")
    client = TestClient(main_mod.app)
    uid = "w122_phone_check"

    handoff = client.post(
        "/api/chat",
        json={
            "user_id": uid,
            "channel": "web",
            "message": "Con anh uống yến mà bị đau bụng, em có bồi thường không?",
        },
    ).json()
    assert handoff["intent"] == "handoff"
    assert handoff["support_saved"] is not None
    assert handoff["support_saved"]["phone"] == ""
    assert test_db.get_conversation_mode(uid) == "awaiting_phone"

    invalid = client.post(
        "/api/chat", json={"user_id": uid, "channel": "web", "message": "033655497"}
    ).json()
    assert invalid["intent"] == "handoff"
    assert "đủ 10 chữ số" in invalid["reply"]
    assert not invalid["support_saved"]
    assert test_db.list_support_tickets()[0]["phone"] == ""
    assert test_db.get_conversation_mode(uid) == "awaiting_phone"

    valid = client.post(
        "/api/chat", json={"user_id": uid, "channel": "web", "message": "0336555497"}
    ).json()
    assert valid["support_saved"]["phone"] == "0336555497"
    assert test_db.get_conversation_mode(uid) == "bot"

    ready_uid = "ready_for_staff"
    ready = client.post(
        "/api/chat",
        json={
            "user_id": ready_uid,
            "channel": "web",
            "message": "Hàng giao bị vỡ, SĐT 0901234567",
        },
    ).json()
    assert ready["support_saved"]["phone"] == "0901234567"
    assert test_db.get_conversation_mode(ready_uid) == "bot"


def test_wholesale_handoff_creates_support_ticket_before_phone_arrives(tmp_path: Path, monkeypatch):
    test_db = db_mod.Database(tmp_path / "wholesale_pending.db")
    monkeypatch.setattr(main_mod, "db", test_db)
    monkeypatch.setattr(main_mod, "engine", eng_mod.ChatEngine(test_db))
    monkeypatch.setattr(cfg.settings, "admin_password", "")
    monkeypatch.setattr(cfg.settings, "llm_mode", "offline")
    client = TestClient(main_mod.app)
    uid = "khhh_phone_check"

    handoff = client.post(
        "/api/chat", json={"user_id": uid, "channel": "web", "message": "anh cần mua sỉ"}
    ).json()
    assert handoff["intent"] == "handoff"
    assert handoff["support_saved"] is not None
    assert handoff["support_saved"]["user_id"] == uid
    assert handoff["support_saved"]["phone"] == ""

    invalid = client.post(
        "/api/chat", json={"user_id": uid, "channel": "web", "message": "033655497"}
    ).json()
    assert "đủ 10 chữ số" in invalid["reply"]
    assert test_db.list_support_tickets()[0]["phone"] == ""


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
