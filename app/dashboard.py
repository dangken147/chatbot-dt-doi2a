"""Business dashboard aggregates from the local chat database."""

from datetime import date, timedelta
import re
from typing import Any

from app.database import Database

_MULTI_SKU_PART_RE = re.compile(r"^([A-Za-z0-9_-]+)x(\d+)$")
_CONFIRMED_STATUSES = ("Đã xác nhận", "Đang giao", "Hoàn tất")


def _iter_order_items(
    order: dict[str, Any],
    catalog_by_sku: dict[str, tuple[str, int]],
) -> list[tuple[str, str, int, int]]:
    """Tách đơn nhiều món ('SKU1x2, SKU2x1') thành từng mã SKU thật cho Top sản phẩm."""
    raw_sku = str(order["product_sku"] or "").strip()
    total_price = int(order["total_price"] or 0)
    qty_total = int(order["quantity"] or 0)
    if "," in raw_sku:
        parts = [p.strip() for p in raw_sku.split(",") if p.strip()]
        parsed: list[tuple[str, int]] = []
        for part in parts:
            m = _MULTI_SKU_PART_RE.match(part)
            if not m:
                parsed = []
                break
            parsed.append((m.group(1), int(m.group(2))))
        if parsed:
            out: list[tuple[str, str, int, int]] = []
            sum_qty = sum(q for _, q in parsed) or 1
            for sku, qty in parsed:
                cat_name, cat_price = catalog_by_sku.get(sku.upper(), (sku, 0))
                est_val = cat_price * qty if cat_price > 0 else round(total_price * qty / sum_qty)
                out.append((sku, cat_name, qty, est_val))
            return out
    return [(raw_sku, str(order["product_name"] or raw_sku), qty_total, total_price)]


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
        catalog_rows = conn.execute("SELECT sku, name, retail_price FROM products").fetchall()

    catalog_by_sku = {
        str(r["sku"] or "").strip().upper(): (str(r["name"] or r["sku"] or ""), int(r["retail_price"] or 0))
        for r in catalog_rows
        if r["sku"]
    }
    daily = {(start + timedelta(days=i)).isoformat(): {"messages": 0, "order_value": 0} for i in range(days)}
    users: dict[str, str] = {}
    latencies = []
    for msg in messages:
        if msg["role"] == "user":
            users[msg["user_id"]] = msg["channel"] or "unknown"
            day_bucket = daily.get(str(msg["created_at"] or "")[:10])
            if day_bucket is not None:
                day_bucket["messages"] += 1
        elif msg["role"] == "assistant" and (msg["latency_ms"] or 0) > 0:
            latencies.append(msg["latency_ms"])

    active_orders = [o for o in orders if str(o["status"] or "").strip() != "Hủy"]
    confirmed = [o for o in orders if o["status"] in _CONFIRMED_STATUSES]
    converted = {o["user_id"] for o in active_orders if o["user_id"] in users}
    channels: dict[str, dict[str, int]] = {}
    for user, channel in users.items():
        row = channels.setdefault(channel, {"users": 0, "converted": 0})
        row["users"] += 1
        row["converted"] += int(user in converted)
    products: dict[str, dict[str, Any]] = {}
    for order in active_orders:
        day_bucket = daily.get(str(order["created_at"] or "")[:10])
        if day_bucket is not None:
            day_bucket["order_value"] += int(order["total_price"] or 0)
        for sku, name, qty, val in _iter_order_items(order, catalog_by_sku):
            row = products.setdefault(sku, {"sku": sku, "name": name, "quantity": 0, "value": 0})
            row["quantity"] += qty
            row["value"] += val
    statuses: dict[str, int] = {}
    for order in orders:
        statuses[order["status"]] = statuses.get(order["status"], 0) + 1
    return {
        "start": start.isoformat(), "end": end.isoformat(),
        "users": len(users), "orders": len(orders),
        "active_orders": len(active_orders), "confirmed_orders": len(confirmed),
        "order_value": sum(int(o["total_price"] or 0) for o in active_orders),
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
