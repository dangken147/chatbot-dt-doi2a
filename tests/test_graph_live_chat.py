"""Exercise the conversation feed used by Graph with an isolated offline bot."""
import json
import os
import shutil
import socket
import subprocess
import threading
import time
from pathlib import Path

import pytest
import uvicorn

try:
    from tests.test_end_to_end import isolated_env  # pytest fixture
except ImportError:
    from test_end_to_end import isolated_env  # type: ignore[no-redef]
import app.config as cfg
import app.main as main_mod


def test_graph_conversation_feed_updates(isolated_env, monkeypatch):
    client, db, _ = isolated_env
    monkeypatch.setattr(cfg.settings, "gsheet_id", "")
    assert client.post("/api/products", json={"sku": "HOP-01", "name": "Hộp Quà Tết", "retail_price": 250000}).status_code == 200
    assert client.post("/api/products", json={"sku": "SP-A", "name": "Trà Ô Long Đặc Biệt", "retail_price": 50000}).status_code == 200
    assert client.post("/api/products", json={"sku": "SP-B", "name": "Mật Ong Rừng Nguyên Chất", "retail_price": 120000}).status_code == 200
    cases = [
        ("greeting", "Xin chào shop", {"general", "empty", "sticker_greeting", "company_qa"}),
        ("product", "Tính giúp mình 2 SP-A + 1 SP-B", {"product_price_recommend", "product_catalog", "hard_pricing_cart"}),
        ("promotion", "HOP-01 có khuyến mãi gì không?", {"hard_pricing_promo_trap", "promo_policy", "product_price_recommend"}),
        ("staff", "Tôi muốn gặp nhân viên", {"handoff"}),
        ("outside", "Thời tiết Hà Nội hôm nay thế nào?", {"trap_off_topic", "general", "company_qa"}),
    ]
    graph_inputs = []
    expected_branches = []
    for uid, message, intents in cases:
        result = client.post("/api/chat", json={"user_id": uid, "message": message, "channel": "web_test"})
        assert result.status_code == 200
        reply = result.json()
        assert reply["intent"] in intents or (uid == "greeting" and reply["mode_used"] == "deterministic_greeting"), reply
        detail = client.get("/api/conversations/" + uid).json()
        assert detail["messages"][-1]["role"] == "assistant"
        assert detail["messages"][-1]["intent"] == reply["intent"]
        assert any(item["user_id"] == uid for item in client.get("/api/conversations").json()["items"])
        graph_inputs.append({"intent": reply["intent"], "mode_used": reply["mode_used"], "userText": message, "botText": reply["reply"]})
        expected_branches.append({"greeting": 1, "product": 2, "promotion": 3, "staff": 5, "outside": 6}[uid])

    for message in ["Đặt cho mình 2 hộp HOP-01", "Trần Văn B", "0912345678", "12 Nguyễn Thiện Thuật, Nha Trang", "Xác nhận"]:
        result = client.post("/api/chat", json={"user_id": "order", "message": message, "channel": "web_test"})
        assert result.status_code == 200
        assert result.json()["intent"] == "order_flow"
        reply = result.json()
        graph_inputs.append({"intent": reply["intent"], "mode_used": reply["mode_used"], "userText": message, "botText": reply["reply"]})
        expected_branches.append(4)
    detail = client.get("/api/conversations/order").json()
    assert len(detail["messages"]) == 10
    assert db.list_orders()
    if node := shutil.which("node"):
        runner = Path(__file__).with_name("graph_live_ui.cjs")
        result = subprocess.run(
            [node, str(runner), "--map"], input=json.dumps(graph_inputs, ensure_ascii=False),
            capture_output=True, text=True, encoding="utf-8", check=True,
        )
        assert [flow["branch"] for flow in json.loads(result.stdout)] == expected_branches


def test_graph_polling_over_local_http(isolated_env, monkeypatch):
    node = shutil.which("node")
    if not node:
        pytest.skip("Node.js is required for the Graph polling test")
    client, _, _ = isolated_env
    monkeypatch.setattr(cfg.settings, "gsheet_id", "")
    for sku, name in [("SP-A", "Trà Ô Long Đặc Biệt"), ("SP-B", "Mật Ong Rừng"), ("HOP-01", "Hộp Quà Tết")]:
        assert client.post("/api/products", json={"sku": sku, "name": name, "retail_price": 50000}).status_code == 200

    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        port = listener.getsockname()[1]
        server = uvicorn.Server(uvicorn.Config(main_mod.app, log_level="error", lifespan="off"))
        worker = threading.Thread(target=server.run, kwargs={"sockets": [listener]}, daemon=True)
        worker.start()
        try:
            deadline = time.monotonic() + 10
            while not server.started and worker.is_alive() and time.monotonic() < deadline:
                time.sleep(0.05)
            assert server.started
            runner = Path(__file__).with_name("graph_live_ui.cjs")
            result = subprocess.run(
                [node, str(runner)], env={**os.environ, "GRAPH_TEST_BASE_URL": f"http://127.0.0.1:{port}"},
                capture_output=True, text=True, encoding="utf-8", timeout=30,
            )
            assert result.returncode == 0, result.stdout + result.stderr
            assert "Graph live HTTP checks passed" in result.stdout
        finally:
            server.should_exit = True
            worker.join(timeout=5)
