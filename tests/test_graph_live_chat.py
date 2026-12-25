"""Exercise the conversation feed used by /graph with AgentCore + minimal offline fallback."""

from __future__ import annotations

import app.config as cfg

try:
    from tests.test_end_to_end import isolated_env  # pytest fixture
except ImportError:
    from test_end_to_end import isolated_env  # type: ignore[no-redef]


def test_graph_conversation_feed_updates(isolated_env, monkeypatch):
    client, db, _ = isolated_env
    monkeypatch.setattr(cfg.settings, "gsheet_id", "")
    assert client.post("/api/products", json={"sku": "HOP-01", "name": "Hộp Quà Tết", "retail_price": 250000}).status_code == 200
    assert client.post("/api/products", json={"sku": "SP-A", "name": "Trà Ô Long Đặc Biệt", "retail_price": 50000}).status_code == 200

    # Tra cứu SKU hoạt động trực tiếp ngay cả khi offline, và cập nhật feed /api/conversations cho /graph
    res_sku = client.post("/api/chat", json={"user_id": "graph_u1", "message": "Cho mình xem giá HOP-01", "channel": "web_test"})
    assert res_sku.status_code == 200
    body = res_sku.json()
    assert body["intent"] == "product_price_recommend"
    assert "250.000đ" in body["reply"]

    detail = client.get("/api/conversations/graph_u1").json()
    assert detail["messages"][-1]["role"] == "assistant"
    assert detail["messages"][-1]["intent"] == "product_price_recommend"
    assert any(item["user_id"] == "graph_u1" for item in client.get("/api/conversations").json()["items"])

    # Xác nhận đơn đang awaiting_confirmation cũng ghi vào feed & DB orders
    db.save_session(
        "graph_order",
        [],
        order_state={
            "turn_id": 1,
            "draft_order": {
                "items": [{"sku": "SP-A", "qty": 2}],
                "customer_name": "Trần Văn B",
                "phone": "0912345678",
                "address": "12 Nguyễn Thiện Thuật, Nha Trang",
                "awaiting_confirmation": True,
                "summary_turn_id": 1,
            },
        },
        last_products=["SP-A"],
    )
    res_ord = client.post("/api/chat", json={"user_id": "graph_order", "message": "Xác nhận", "channel": "web_test"})
    assert res_ord.status_code == 200
    assert res_ord.json()["intent"] == "order_flow"
    assert len(db.list_orders()) == 1
    assert client.get("/graph").status_code == 200
