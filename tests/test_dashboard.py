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


def test_dashboard_bi_deltas_aov_p50_containment_channel_revenue_and_exclude_test(tmp_path):
    db = Database(tmp_path / "bi_metrics.db")
    with db._connect() as conn:
        # Previous 7-day window (2026-12-16 .. 2026-12-22): 1 real user, 1 order of 100k
        # Current 7-day window (2026-12-23 .. 2026-12-29): 2 real users + 1 test user
        conn.executemany(
            "INSERT INTO chat_messages (created_at,user_id,channel,role,message,intent,latency_ms) VALUES (?,?,?,?,?,?,?)",
            [
                ("2026-12-20 10:00:00", "fb_100", "messenger", "user", "mua hang", "order_flow", 0),
                ("2026-12-20 10:00:01", "fb_100", "messenger", "assistant", "da ok", "order_flow", 900),
                # Current period — real user 1 (Zalo, converts 300k, fast replies)
                ("2026-12-28 09:00:00", "zalo_901", "zalo", "user", "dat yen", "order_flow", 0),
                ("2026-12-28 09:00:01", "zalo_901", "zalo", "assistant", "da ok", "order_flow", 700),
                ("2026-12-28 09:01:00", "zalo_901", "zalo", "assistant", "da chot", "order_flow", 800),
                # Current period — real user 2 (Messenger, handed off + 1 huge 60s outlier)
                ("2026-12-29 10:00:00", "fb_902", "messenger", "user", "gap nhan vien", "handoff", 0),
                ("2026-12-29 10:01:00", "fb_902", "messenger", "assistant", "chuyen nv", "handoff", 60000),
                # Current period — internal test user
                ("2026-12-29 11:00:00", "fb_test_999", "messenger", "user", "test", "general_chat", 0),
                ("2026-12-29 11:00:01", "fb_test_999", "messenger", "assistant", "ok", "general_chat", 500),
            ],
        )
        conn.executemany(
            "INSERT INTO orders (created_at,user_id,customer_name,phone,address,product_sku,product_name,quantity,unit_price,total_price,status) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            [
                ("2026-12-20 10:05:00", "fb_100", "A", "0901111111", "HN", "S_OLD", "Old", 1, 100000, 100000, "Mới"),
                ("2026-12-28 09:05:00", "zalo_901", "B", "0902222222", "HCM", "S_BIG", "Hộp quà", 1, 300000, 300000, "Mới"),
                ("2026-12-29 11:05:00", "fb_test_999", "Test", "0903333333", "NT", "S_SMALL", "Hũ lẻ", 5, 40000, 200000, "Mới"),
            ],
        )
        conn.executemany(
            "INSERT INTO support_tickets (created_at,user_id,reason,original_message,phone,status) VALUES (?,?,?,?,?,?)",
            [
                ("2026-12-10 08:00:00", "fb_old", "old", "old", "", "Chờ xử lý"),
                ("2026-12-29 10:01:00", "fb_902", "handoff", "gap nv", "", "Chờ xử lý"),
            ],
        )

    # 1. Include all (default)
    all_res = dashboard_summary(db, 7, date(2026, 12, 29), exclude_test=False)
    assert all_res["users"] == 3
    assert all_res["order_value"] == 500000
    assert all_res["avg_order_value"] == 250000
    assert all_res["deltas"]["order_value_pct"] == 400.0
    assert all_res["p50_latency_ms"] <= 800  # Median NOT distorted by 60000ms outlier
    assert all_res["p95_latency_ms"] == 60000
    assert all_res["ai_containment_rate"] == 66.7  # 2 of 3 users handled without handoff
    assert all_res["pending_support"] == 2
    assert all_res["new_support_in_period"] == 1
    # Top products sorted by revenue (value) first: S_BIG (300k, qty 1) above S_SMALL (200k, qty 5)
    assert all_res["products"][0]["sku"] == "S_BIG"
    ch_map = {c["channel"]: c for c in all_res["channels"]}
    assert ch_map["zalo"]["order_value"] == 300000
    assert ch_map["messenger"]["order_value"] == 200000

    # 2. Exclude internal test traffic
    real_res = dashboard_summary(db, 7, date(2026, 12, 29), exclude_test=True)
    assert real_res["users"] == 2
    assert real_res["orders"] == 1
    assert real_res["order_value"] == 300000
    assert real_res["avg_order_value"] == 300000
    assert real_res["conversion"] == 50.0
    assert real_res["ai_containment_rate"] == 50.0  # 1 of 2 real users contained
    assert real_res["deltas"]["order_value_pct"] == 200.0


