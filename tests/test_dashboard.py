from datetime import date

import pytest

from app.dashboard import dashboard_summary
from app.database import Database


def test_dashboard_aggregates_period_and_status(tmp_path):
    db = Database(tmp_path / "dashboard.db")
    with db._connect() as conn:
        conn.executemany(
            "INSERT INTO chat_messages (created_at,user_id,channel,role,message,latency_ms) VALUES (?,?,?,?,?,?)",
            [
                ("2026-12-28 10:00:00", "a", "zalo", "user", "hello", 0),
                ("2026-12-29 10:00:00", "a", "zalo", "assistant", "hi", 200),
                ("2026-12-29 11:00:00", "b", "web", "user", "hello", 0),
                ("2026-12-20 10:00:00", "old", "web", "user", "hello", 0),
            ],
        )
        conn.executemany(
            "INSERT INTO orders (created_at,user_id,customer_name,phone,address,product_sku,product_name,quantity,unit_price,total_price,status) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            [
                ("2026-12-29 10:00:00", "a", "", "", "", "S1", "Product", 2, 100, 200, "Đã xác nhận"),
                ("2026-12-29 11:00:00", "b", "", "", "", "S1", "Product", 1, 100, 100, "Hủy"),
                ("2026-12-20 10:00:00", "old", "", "", "", "S1", "Product", 1, 100, 100, "Hoàn tất"),
            ],
        )
    result = dashboard_summary(db, 7, date(2026, 12, 29))
    assert result["users"] == 2
    assert result["orders"] == 2
    assert result["order_value"] == 200
    assert result["conversion"] == 50
    assert result["avg_latency_ms"] == 200
    assert result["products"][0]["quantity"] == 2
    assert len(result["daily"]) == 7
    assert sum(d["messages"] for d in result["daily"]) == 2
    assert "user_id" not in result["recent_orders"][0]


def test_dashboard_empty_and_invalid_period(tmp_path):
    db = Database(tmp_path / "empty.db")
    result = dashboard_summary(db, 1, date(2026, 12, 29))
    assert result["conversion"] is None
    assert result["avg_latency_ms"] is None
    assert result["order_value"] == 0
    with pytest.raises(ValueError):
        dashboard_summary(db, 14)
