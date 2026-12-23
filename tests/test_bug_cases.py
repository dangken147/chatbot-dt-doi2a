"""Hồi quy Case lỗi hội thoại: snapshot bền vững, chống trùng, thủ công, triage, export an toàn và UI."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import app.config as cfg
import app.main as main_mod
from app.database import Database
from app.engine import ChatEngine

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def bug_env(tmp_path, monkeypatch):
    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    (data_dir / "bot_identity.json").write_text(
        json.dumps({"brand_name": "", "greeting_text": ""}, ensure_ascii=False),
        encoding="utf-8",
    )
    (data_dir / "company_profile.json").write_text("{}", encoding="utf-8")
    (data_dir / "promotions.json").write_text(
        json.dumps(cfg.normalize_promotions_payload({})), encoding="utf-8"
    )
    (data_dir / "policies.json").write_text(
        json.dumps(cfg.normalize_policies_payload({})), encoding="utf-8"
    )
    monkeypatch.setattr(cfg, "DATA_DIR", data_dir)
    monkeypatch.setattr(cfg, "PROMPTS_DIR", data_dir / "prompts")

    db = Database(db_path=tmp_path / "bug_cases.db")
    monkeypatch.setattr(main_mod, "db", db)
    monkeypatch.setattr(main_mod, "engine", ChatEngine(db))
    monkeypatch.setattr(cfg.settings, "admin_password", "")
    monkeypatch.setattr(cfg.settings, "meta_app_secret", "")
    main_mod._auth_fail_limiter._hits.clear()

    client = TestClient(main_mod.app)
    try:
        yield client, db
    finally:
        client.close()


def _seed_messages(db: Database, user_id: str = "u_bug", n: int = 8) -> list[int]:
    ids: list[int] = []
    for i in range(n):
        role = "user" if i % 2 == 0 else "assistant"
        ids.append(
            db.append_chat_message(
                user_id=user_id,
                channel="web",
                role=role,
                message=f"tin {i}",
                intent="general",
                matched_level="related",
                mode_used="offline_hybrid",
                latency_ms=10 + i,
            )
        )
    db.save_session(
        user_id=user_id,
        history=[],
        order_state={"active": True, "step": "phone"},
        last_products=["DT-RT100"],
        customer_pronoun="anh",
        customer_region="nam",
    )
    return ids


def _create_manual(client: TestClient, transcript: str = "Khách: hello\nBot: chào", **extra):
    payload = {"source": "manual", "category": "other", "manual_transcript": transcript}
    payload.update(extra)
    return client.post("/api/bug-cases", json=payload)


def test_01_empty_shell_and_flag_captures_6_turn_snapshot_and_survives_conv_delete(
    bug_env,
):
    client, db = bug_env
    empty = client.get("/api/bug-cases").json()
    assert empty["total"] == 0
    assert empty["open_count"] == 0
    assert empty["items"] == []

    ids = _seed_messages(db, n=14)
    target = ids[-1]
    res = client.post(
        "/api/bug-cases",
        json={
            "message_id": target,
            "category": "misunderstood",
            "expected_reply": "",
        },
    )
    assert res.status_code == 200, res.text
    item = res.json()["item"]
    assert item["source"] == "conversation"
    assert item["message_id"] == target
    assert item["expected_reply"] == ""
    assert len(item["transcript"]) == 12
    assert item["transcript"][-1]["id"] == target
    assert item["user_message"] == "tin 12"
    snap = item["session_snapshot"]
    assert snap["captured_at"]
    assert snap["customer_pronoun"] == "anh"
    assert snap["customer_region"] == "nam"
    assert snap["order_state"]["step"] == "phone"
    assert snap["target_meta"]["intent"] == "general"
    assert snap["target_meta"]["latency_ms"] == 23

    deleted = client.delete("/api/conversations/u_bug")
    assert deleted.status_code == 200, deleted.text
    after = client.get("/api/bug-cases").json()
    assert after["total"] == 1
    kept = after["items"][0]
    assert kept["transcript"] == item["transcript"]
    assert kept["session_snapshot"] == item["session_snapshot"]


def test_02_duplicate_message_flag_returns_409(bug_env):
    client, db = bug_env
    ids = _seed_messages(db, user_id="u_dup", n=2)
    target = ids[-1]
    first = client.post("/api/bug-cases", json={"message_id": target})
    assert first.status_code == 200, first.text
    bug_id = first.json()["item"]["id"]

    dup = client.post("/api/bug-cases", json={"message_id": target})
    assert dup.status_code == 409
    assert f"Case #{bug_id}" in dup.json()["detail"]

    detail = client.get("/api/conversations/u_dup").json()
    assert detail["reported_messages"] == {str(target): bug_id}


def test_03_manual_case_creation_and_empty_payload_rejected(bug_env):
    client, _ = bug_env
    ok = _create_manual(client)
    assert ok.status_code == 200, ok.text
    item = ok.json()["item"]
    assert item["source"] == "manual"
    assert len(item["transcript"]) == 2
    assert item["transcript"][0]["message"] == "Khách: hello"

    empty = client.post(
        "/api/bug-cases",
        json={"source": "manual", "manual_transcript": "   ", "user_message": "", "bot_reply": ""},
    )
    assert empty.status_code == 400
    assert "hội thoại" in empty.json()["detail"].lower()

    bad_cat = client.post("/api/bug-cases", json={"source": "manual", "category": "nope", "user_message": "x"})
    assert bad_cat.status_code == 400

    unknown_msg = client.post("/api/bug-cases", json={"message_id": 999999})
    assert unknown_msg.status_code == 404


def test_04_triage_status_filter_update_and_delete(bug_env):
    client, _ = bug_env
    a = _create_manual(client, "Khách: lỗi một\nBot: xin lỗi").json()["item"]
    b = _create_manual(
        client,
        "",
        user_message="Khách hỏi giá yến",
        bot_reply="Bot báo giá sai",
    ).json()["item"]
    assert client.get("/api/bug-cases").json()["open_count"] == 2

    patched = client.patch(f"/api/bug-cases/{a['id']}", json={"status": "resolved"})
    assert patched.status_code == 200, patched.text
    assert patched.json()["item"]["status"] == "resolved"
    assert patched.json()["open_count"] == 1

    assert client.patch(f"/api/bug-cases/{a['id']}", json={"status": "bogus"}).status_code == 400
    assert client.patch("/api/bug-cases/99999", json={"status": "open"}).status_code == 404

    resolved = client.get("/api/bug-cases?status=resolved").json()
    assert resolved["total"] == 1 and resolved["items"][0]["id"] == a["id"]

    searched = client.get("/api/bug-cases?q=giá yến").json()
    assert searched["total"] == 1 and searched["items"][0]["id"] == b["id"]
    by_hash = client.get(f"/api/bug-cases?q=%23{b['id']}").json()
    assert by_hash["total"] == 1 and by_hash["items"][0]["id"] == b["id"]

    by_ids = client.get(f"/api/bug-cases?ids={a['id']},{b['id']}").json()
    assert by_ids["total"] == 2
    assert client.get("/api/bug-cases?ids=abc").status_code == 400

    deleted = client.delete(f"/api/bug-cases/{a['id']}")
    assert deleted.status_code == 200
    assert deleted.json()["status"] == "deleted"
    assert deleted.json()["open_count"] == 1
    assert client.delete(f"/api/bug-cases/{a['id']}").status_code == 404
    assert client.get("/api/bug-cases").json()["total"] == 1


def test_05_exports_markdown_and_formula_safe_csv_and_auth_isolation(bug_env, monkeypatch):
    client, _ = bug_env
    created = client.post(
        "/api/bug-cases",
        json={
            "source": "manual",
            "category": "product_price",
            "user_message": "=CMD|' /C calc'!A0",
            "bot_reply": "+1+1",
            "expected_reply": "Báo đúng giá 209.000đ",
        },
    ).json()["item"]

    csv_res = client.get("/api/bug-cases/export?format=csv")
    assert csv_res.status_code == 200
    csv_text = csv_res.text
    assert csv_text.startswith("\ufeff")
    assert "'=CMD" in csv_text
    assert "'+1+1" in csv_text
    assert "text/csv" in csv_res.headers["content-type"]
    assert "chat-bug-cases.csv" in csv_res.headers["content-disposition"]

    md_res = client.get("/api/bug-cases/export?format=md")
    assert md_res.status_code == 200
    md_text = md_res.text
    assert f"## Case #{created['id']} [Sai SP / Giá] (Mới)" in md_text
    assert "**Mong muốn:** Báo đúng giá 209.000đ" in md_text
    assert "text/markdown" in md_res.headers["content-type"]
    assert client.get("/api/bug-cases/export?format=pdf").status_code == 400

    monkeypatch.setattr(cfg.settings, "admin_password", "secret")
    monkeypatch.setattr(cfg.settings, "chat_api_key", "chatkey")
    main_mod._auth_fail_limiter._hits.clear()
    assert client.get("/api/bug-cases").status_code == 401
    assert (
        client.get("/api/bug-cases", headers={"X-Chat-Api-Key": "chatkey"}).status_code
        == 401
    )
    authed = client.get("/api/bug-cases", auth=("admin", "secret"))
    assert authed.status_code == 200


def test_06_frontend_ui_markers_and_no_inline_esc_xss(bug_env):
    html = (REPO_ROOT / "static" / "index.html").read_text(encoding="utf-8")
    for marker in (
        'id="bugReportModal"',
        'closedby="any"',
        'aria-labelledby="bugReportModalTitle"',
        'id="sub-history-bugs"',
        'data-sub="bugs"',
        'id="bugCasesList"',
        'id="bugCategoryChips"',
        'id="btnCopySelectedBugs"',
        'id="btnExportBugsMd"',
        'id="btnExportBugsCsv"',
        "switchSubtab('history', 'bugs'",
        "navigator.clipboard.writeText",
        "legacyCopy",
        "dt_bug_reporter",
        "data-report-msg",
        "data-jump-bug",
    ):
        assert marker in html, f"Thiếu marker UI: {marker}"

    modal_tag = re.search(r"<dialog[^>]*id=\"bugReportModal\"[^>]*>", html)
    assert modal_tag is not None
    tag = modal_tag.group(0)
    assert 'closedby="any"' in tag
    assert 'role="dialog"' not in tag
    assert "aria-modal" not in tag
    assert "autofocus" in html

    dangerous = re.findall(
        r"""(?:onclick|onchange|oninput|ontoggle)="[^"]*\$\{esc\(""", html
    )
    assert dangerous == [], f"Phát hiện inline JS handler chứa esc(): {dangerous}"
