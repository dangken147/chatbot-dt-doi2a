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


def test_dashboard_counts_moi_orders_excludes_cancelled_and_splits_multi_item_skus(tmp_path):
    db = Database(tmp_path / "moi_multi.db")
    db.upsert_products(
        [
            {"sku": "KN-YDP70", "name": "KhaNest - Yến chưng đường phèn 70ml", "retail_price": 41000},
            {"sku": "TTRN", "name": "Thạch thanh rong nho", "retail_price": 77000},
        ]
    )
    with db._connect() as conn:
        conn.executemany(
            "INSERT INTO chat_messages (created_at,user_id,channel,role,message,latency_ms) VALUES (?,?,?,?,?,?)",
            [
                ("2026-12-29 09:00:00", "u1", "messenger", "user", "chốt đơn", 0),
                ("2026-12-29 09:00:02", "u1", "messenger", "assistant", "ok", 1200),
                ("2026-12-29 10:00:00", "u2", "web", "user", "xem giá", 0),
            ],
        )
        conn.executemany(
            "INSERT INTO orders (created_at,user_id,customer_name,phone,address,product_sku,product_name,quantity,unit_price,total_price,status) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            [
                ("2026-12-29 09:05:00", "u1", "A", "0901234567", "HCM", "KN-YDP70x2, TTRNx1", "2 KN + 1 TTRN", 3, 53000, 159000, "Mới"),
                ("2026-12-29 10:05:00", "u2", "B", "0909999999", "HN", "TTRN", "Thạch thanh rong nho", 1, 77000, 77000, "Hủy"),
            ],
        )
    res = dashboard_summary(db, 7, date(2026, 12, 29))
    assert res["orders"] == 2
    assert res["active_orders"] == 1
    assert res["confirmed_orders"] == 0
    assert res["order_value"] == 159000
    assert res["conversion"] == 50.0
    by_sku = {p["sku"]: p for p in res["products"]}
    assert "KN-YDP70x2, TTRNx1" not in by_sku
    assert by_sku["KN-YDP70"]["quantity"] == 2
    assert by_sku["TTRN"]["quantity"] == 1


def test_dashboard_ignores_malformed_created_at_without_keyerror(tmp_path):
    db = Database(tmp_path / "bad_dates.db")
    with db._connect() as conn:
        conn.execute(
            "INSERT INTO chat_messages (created_at,user_id,channel,role,message,latency_ms) VALUES (?,?,?,?,?,?)",
            ("2026-12-29 10:00:00", "u1", "web", "user", "hi", 0),
        )
        # Lexicographically between '2026-12-23' and '2026-12-30', yet [:10] is not a valid ISO date in daily
        conn.execute(
            "INSERT INTO orders (created_at,user_id,customer_name,phone,address,product_sku,product_name,quantity,unit_price,total_price,status) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            ("2026-12-2x 09:00:00", "u1", "A", "0901234567", "HN", "S1", "SP1", 1, 50000, 50000, "Mới"),
        )
        conn.execute(
            "INSERT INTO chat_messages (created_at,user_id,channel,role,message,latency_ms) VALUES (?,?,?,?,?,?)",
            ("2026-12-2x 09:00:00", "u1", "web", "user", "hi2", 0),
        )
    res = dashboard_summary(db, 7, date(2026, 12, 29))
    assert res["order_value"] == 50000
    assert res["users"] == 1


def test_dashboard_http_endpoint_auth_and_validation(monkeypatch):
    import base64
    from fastapi.testclient import TestClient
    import app.config as cfg
    from app.main import app

    client = TestClient(app)
    r_ok = client.get("/api/dashboard?days=7")
    assert r_ok.status_code == 200
    assert "order_value" in r_ok.json()
    assert client.get("/api/dashboard?days=14").status_code == 400

    monkeypatch.setattr(cfg.settings, "admin_password", "secret_dash_pass")
    assert client.get("/api/dashboard?days=7").status_code == 401
    token = base64.b64encode(b"admin:secret_dash_pass").decode("ascii")
    assert client.get("/api/dashboard?days=7", headers={"Authorization": f"Basic {token}"}).status_code == 200


def test_dashboard_index_html_has_no_duplicate_fallback_or_double_init_load():
    from pathlib import Path

    root = Path(__file__).resolve().parent.parent
    index_html = (root / "static" / "index.html").read_text(encoding="utf-8")
    dash_css = (root / "dashboard-ui" / "src" / "style.css").read_text(encoding="utf-8")
    dash_tsx = (root / "dashboard-ui" / "src" / "main.tsx").read_text(encoding="utf-8")
    assert "function renderDashboard(" not in index_html
    assert "function renderDashChart(" not in index_html
    assert "else loadDashboard();" not in index_html
    assert "/static/dashboard-build/dashboard.js" in index_html
    # Compact, unified header & zero redundant dashboard descriptions
    assert "Tổng quan kinh doanh và vận hành chatbot" not in index_html
    assert "clamp(26px, 3vw, 36px)" not in dash_css
    assert "Thanh biểu thị tỷ trọng khách" not in dash_tsx
    assert "Theo ID hội thoại trong kỳ" not in dash_tsx

