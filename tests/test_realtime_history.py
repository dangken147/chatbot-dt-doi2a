"""Hồi quy lịch sử chat gần thời gian thực: endpoint /updates và poller frontend."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import app.config as cfg
import app.main as main_mod
from app.database import Database
from app.engine import ChatEngine

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def rt_env(tmp_path, monkeypatch):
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

    db = Database(db_path=tmp_path / "realtime_history.db")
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


def _seed(db: Database, user_id: str = "u_rt", n: int = 6) -> list[int]:
    return [
        db.append_chat_message(
            user_id=user_id,
            channel="web",
            role="user" if i % 2 == 0 else "assistant",
            message=f"tin {i}",
            intent="general",
        )
        for i in range(n)
    ]


def test_01_updates_returns_only_newer_messages_in_order(rt_env):
    client, db = rt_env
    ids = _seed(db, n=6)

    res = client.get(f"/api/conversations/u_rt/updates?after_id={ids[2]}")
    assert res.status_code == 200, res.text
    data = res.json()
    assert data["user_id"] == "u_rt"
    assert [m["id"] for m in data["messages"]] == ids[3:]
    assert data["last_id"] == ids[-1]
    assert data["total"] == 6
    assert "order_active" in data
    assert data["customer_pronoun"] == "anh/chị"
    assert data["customer_region"] == "neutral"
    assert data["reported_messages"] == {}

    tail = client.get(f"/api/conversations/u_rt/updates?after_id={ids[-1]}").json()
    assert tail["messages"] == []
    assert tail["last_id"] == ids[-1]

    detail = client.get("/api/conversations/u_rt").json()
    assert detail["last_id"] == ids[-1]


def test_02_updates_after_delete_reports_reset(rt_env):
    client, db = rt_env
    ids = _seed(db, user_id="u_del", n=4)
    assert client.delete("/api/conversations/u_del").status_code == 200

    data = client.get(f"/api/conversations/u_del/updates?after_id={ids[-1]}").json()
    assert data["messages"] == []
    assert data["last_id"] == 0
    assert data["total"] == 0


def test_03_updates_isolated_per_user_and_requires_admin_auth(rt_env, monkeypatch):
    client, db = rt_env
    ids_a = _seed(db, user_id="u_a", n=2)
    _seed(db, user_id="u_b", n=3)

    data = client.get("/api/conversations/u_a/updates?after_id=0").json()
    assert [m["id"] for m in data["messages"]] == ids_a
    assert all(m["user_id"] == "u_a" for m in data["messages"])

    assert client.get("/api/conversations/u_a/updates?after_id=-1").status_code == 400

    monkeypatch.setattr(cfg.settings, "admin_password", "pw")
    monkeypatch.setattr(cfg.settings, "chat_api_key", "k")
    main_mod._auth_fail_limiter._hits.clear()
    assert client.get("/api/conversations/u_a/updates").status_code == 401
    assert (
        client.get(
            "/api/conversations/u_a/updates", headers={"X-Chat-Api-Key": "k"}
        ).status_code
        == 401
    )
    assert (
        client.get("/api/conversations/u_a/updates", auth=("admin", "pw")).status_code
        == 200
    )


def test_04_frontend_has_poller_and_no_inline_esc_handlers():
    html = (REPO_ROOT / "static" / "index.html").read_text(encoding="utf-8")
    for marker in (
        "pollActiveConversation",
        "refreshConversationListSilently",
        "visibilitychange",
        "chatNewMsgBtn",
        "/updates?after_id=",
        "setTimeout(",
        "chatPollInFlight",
    ):
        assert marker in html, f"Thiếu marker: {marker}"
    assert ".chat-new-msg[hidden]" in html
    assert "setInterval(" not in html
    dangerous = re.findall(
        r"""(?:onclick|onchange|oninput|ontoggle)="[^"]*\$\{esc\(""", html
    )
    assert dangerous == [], f"Phát hiện inline JS handler chứa esc(): {dangerous}"


def test_05_silent_list_refresh_does_not_reselect():
    html = (REPO_ROOT / "static" / "index.html").read_text(encoding="utf-8")
    m = re.search(
        r"async function refreshConversationListSilently\([^)]*\)\s*\{(.*?)\n    \}",
        html,
        re.S,
    )
    assert m, "Không tìm thấy refreshConversationListSilently"
    body = m.group(1)
    assert "selectConversation(" not in body
    assert "renderedUserId =" not in body


def test_06_inline_script_passes_node_check(tmp_path):
    html = (REPO_ROOT / "static" / "index.html").read_text(encoding="utf-8")
    scripts = re.findall(r"<script[^>]*>(.*?)</script>", html, re.S)
    node = shutil.which("node")
    if not node:
        pytest.skip("node không có sẵn")
    path = tmp_path / "inline.js"
    path.write_text(scripts[-1], encoding="utf-8")
    proc = subprocess.run(
        [node, "--check", str(path)], capture_output=True, text=True
    )
    assert proc.returncode == 0, proc.stderr
