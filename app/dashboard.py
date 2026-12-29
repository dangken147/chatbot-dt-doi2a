"""Business dashboard aggregates from the local chat database."""

from datetime import date, timedelta
from typing import Any

from app.database import Database


def dashboard_summary(db: Database, days: int, today: date | None = None) -> dict[str, Any]:
    if days not in (1, 7, 30):
        raise ValueError("Khoảng thời gian không hợp lệ")
    end = today or date.today()
    start = end - timedelta(days=days - 1)
    stop = end + timedelta(days=1)
    bounds = (start.isoformat(), stop.isoformat())
    with db._connect() as conn:
        messages = conn.execute(
            "SELECT user_id, channel, role, latency_ms, created_at FROM chat_messages "
            "WHERE created_at >= ? AND created_at < ? ORDER BY created_at, id", bounds
        ).fetchall()
        orders = conn.execute(
            "SELECT id, user_id, created_at, product_sku, product_name, quantity, total_price, status "
            "FROM orders WHERE created_at >= ? AND created_at < ? ORDER BY created_at DESC, id DESC", bounds
        ).fetchall()
        pending = conn.execute(
            "SELECT COUNT(*) FROM support_tickets WHERE status IN ('Chờ xử lý', 'Đang hỗ trợ')"
        ).fetchone()[0]

    daily = { (start + timedelta(days=i)).isoformat(): {"messages": 0, "order_value": 0} for i in range(days) }
    users: dict[str, str] = {}
    latencies = []
    for msg in messages:
        if msg["role"] == "user":
            users[msg["user_id"]] = msg["channel"] or "unknown"
            daily[msg["created_at"][:10]]["messages"] += 1
        elif msg["role"] == "assistant" and (msg["latency_ms"] or 0) > 0:
            latencies.append(msg["latency_ms"])

    confirmed = [o for o in orders if o["status"] in ("Đã xác nhận", "Đang giao", "Hoàn tất")]
    converted = {o["user_id"] for o in confirmed if o["user_id"] in users}
    channels: dict[str, dict[str, int]] = {}
    for user, channel in users.items():
        row = channels.setdefault(channel, {"users": 0, "converted": 0})
        row["users"] += 1
        row["converted"] += int(user in converted)
    products: dict[str, dict[str, Any]] = {}
    for order in confirmed:
        daily[order["created_at"][:10]]["order_value"] += order["total_price"]
        sku = order["product_sku"]
        row = products.setdefault(sku, {"sku": sku, "name": order["product_name"], "quantity": 0, "value": 0})
        row["quantity"] += order["quantity"]
        row["value"] += order["total_price"]
    statuses: dict[str, int] = {}
    for order in orders:
        statuses[order["status"]] = statuses.get(order["status"], 0) + 1
    return {
        "start": start.isoformat(), "end": end.isoformat(),
        "users": len(users), "orders": len(orders), "confirmed_orders": len(confirmed),
        "order_value": sum(o["total_price"] for o in confirmed),
        "conversion": round(100 * len(converted) / len(users), 1) if users else None,
        "avg_latency_ms": round(sum(latencies) / len(latencies)) if latencies else None,
        "pending_support": pending, "daily": [{"date": d, **v} for d, v in daily.items()],
        "channels": [{"channel": c, **v} for c, v in sorted(channels.items())],
        "products": sorted(products.values(), key=lambda p: (-p["quantity"], -p["value"]))[:5],
        "statuses": statuses,
        "recent_orders": [
            {key: o[key] for key in ("id", "created_at", "product_name", "total_price", "status")}
            for o in orders[:5]
        ],
    }
