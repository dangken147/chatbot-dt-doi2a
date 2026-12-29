"""Business dashboard aggregates from the local chat database."""

from datetime import date, timedelta
import math
import re
from typing import Any

from app.database import Database

_MULTI_SKU_PART_RE = re.compile(r"^([A-Za-z0-9_-]+)x(\d+)$")
_CONFIRMED_STATUSES = ("Đã xác nhận", "Đang giao", "Hoàn tất")
_TEST_USER_RE = re.compile(
    r"(?:^|_|\b)(?:test|qa|demo|gd1|gd2|khhh)(?:$|_|\b|\d)|^(?:a|ken|hello\s+em|don\s+hang)$",
    re.IGNORECASE,
)


def _is_test_user(user_id: Any) -> bool:
    uid = str(user_id or "").strip()
    return bool(uid and _TEST_USER_RE.search(uid))


def _pct_delta(cur: float, prev: float) -> float | None:
    if prev <= 0:
        return None
    return round(100.0 * (cur - prev) / prev, 1)


def _nearest_percentile(sorted_vals: list[int], pct: float) -> int | None:
    if not sorted_vals:
        return None
    idx = max(0, min(len(sorted_vals) - 1, math.ceil(len(sorted_vals) * pct) - 1))
    return int(sorted_vals[idx])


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


def dashboard_summary(
    db: Database,
    days: int,
    today: date | None = None,
    *,
    exclude_test: bool = False,
) -> dict[str, Any]:
    if days not in (1, 7, 30):
        raise ValueError("Khoảng thời gian không hợp lệ")
    end = today or date.today()
    start = end - timedelta(days=days - 1)
    prev_start = start - timedelta(days=days)
    stop = end + timedelta(days=1)
    start_iso = start.isoformat()
    wide_bounds = (prev_start.isoformat(), stop.isoformat())
    cur_bounds = (start_iso, stop.isoformat())
    with db._connect() as conn:
        all_messages = conn.execute(
            "SELECT user_id, channel, role, intent, latency_ms, created_at FROM chat_messages "
            "WHERE created_at >= ? AND created_at < ? ORDER BY created_at, id",
            wide_bounds,
        ).fetchall()
        all_orders = conn.execute(
            "SELECT id, user_id, created_at, product_sku, product_name, quantity, total_price, status "
            "FROM orders WHERE created_at >= ? AND created_at < ? ORDER BY created_at DESC, id DESC",
            wide_bounds,
        ).fetchall()
        all_pending_tickets = conn.execute(
            "SELECT user_id, created_at FROM support_tickets WHERE status IN ('Chờ xử lý', 'Đang hỗ trợ')"
        ).fetchall()
        period_tickets = conn.execute(
            "SELECT user_id FROM support_tickets WHERE created_at >= ? AND created_at < ?",
            cur_bounds,
        ).fetchall()
        open_bug_reports = int(
            conn.execute(
                "SELECT COUNT(*) FROM chat_bug_reports WHERE status IN ('open', 'in_progress')"
            ).fetchone()[0]
        )
        catalog_rows = conn.execute("SELECT sku, name, retail_price FROM products").fetchall()

    def _keep(uid: Any) -> bool:
        return not (exclude_test and _is_test_user(uid))

    messages = [m for m in all_messages if str(m["created_at"] or "") >= start_iso and _keep(m["user_id"])]
    prev_messages = [m for m in all_messages if str(m["created_at"] or "") < start_iso and _keep(m["user_id"])]
    orders = [o for o in all_orders if str(o["created_at"] or "") >= start_iso and _keep(o["user_id"])]
    prev_orders = [o for o in all_orders if str(o["created_at"] or "") < start_iso and _keep(o["user_id"])]
    pending = sum(1 for t in all_pending_tickets if _keep(t["user_id"]))
    period_ticket_users = [t["user_id"] for t in period_tickets if _keep(t["user_id"])]
    new_support_in_period = len(period_ticket_users)

    catalog_by_sku = {
        str(r["sku"] or "").strip().upper(): (str(r["name"] or r["sku"] or ""), int(r["retail_price"] or 0))
        for r in catalog_rows
        if r["sku"]
    }
    daily = {(start + timedelta(days=i)).isoformat(): {"messages": 0, "order_value": 0} for i in range(days)}
    users: dict[str, str] = {}
    latencies: list[int] = []
    handoff_users: set[str] = set(period_ticket_users)
    for msg in messages:
        if msg["role"] == "user":
            users[msg["user_id"]] = msg["channel"] or "unknown"
            day_bucket = daily.get(str(msg["created_at"] or "")[:10])
            if day_bucket is not None:
                day_bucket["messages"] += 1
        elif msg["role"] == "assistant":
            if (msg["latency_ms"] or 0) > 0:
                latencies.append(int(msg["latency_ms"]))
            if str(msg["intent"] or "").strip().lower() == "handoff":
                handoff_users.add(msg["user_id"])

    latencies.sort()
    p50_latency_ms = _nearest_percentile(latencies, 0.50)
    p95_latency_ms = _nearest_percentile(latencies, 0.95)
    slow_reply_rate = (
        round(100.0 * sum(1 for ms in latencies if ms > 5000) / len(latencies), 1)
        if latencies
        else None
    )

    active_orders = [o for o in orders if str(o["status"] or "").strip() != "Hủy"]
    confirmed = [o for o in orders if o["status"] in _CONFIRMED_STATUSES]
    converted = {o["user_id"] for o in active_orders if o["user_id"] in users}
    order_value = sum(int(o["total_price"] or 0) for o in active_orders)
    avg_order_value = round(order_value / len(active_orders)) if active_orders else None
    conversion = round(100.0 * len(converted) / len(users), 1) if users else None

    contained_users = sum(1 for uid in users if uid not in handoff_users)
    ai_containment_rate = round(100.0 * contained_users / len(users), 1) if users else None

    # Previous-period baseline for period-over-period deltas
    prev_users = {m["user_id"] for m in prev_messages if m["role"] == "user"}
    prev_active_orders = [o for o in prev_orders if str(o["status"] or "").strip() != "Hủy"]
    prev_order_value = sum(int(o["total_price"] or 0) for o in prev_active_orders)
    prev_converted = {o["user_id"] for o in prev_active_orders if o["user_id"] in prev_users}
    prev_conversion = round(100.0 * len(prev_converted) / len(prev_users), 1) if prev_users else None
    deltas = {
        "order_value_pct": _pct_delta(order_value, prev_order_value),
        "orders_pct": _pct_delta(len(orders), len(prev_orders)),
        "users_pct": _pct_delta(len(users), len(prev_users)),
        "conversion_pp": (
            round(conversion - prev_conversion, 1)
            if conversion is not None and prev_conversion is not None
            else None
        ),
    }

    channels: dict[str, dict[str, int]] = {}
    for user, channel in users.items():
        row = channels.setdefault(channel, {"users": 0, "converted": 0, "order_value": 0})
        row["users"] += 1
        row["converted"] += int(user in converted)
    products: dict[str, dict[str, Any]] = {}
    for order in active_orders:
        val = int(order["total_price"] or 0)
        day_bucket = daily.get(str(order["created_at"] or "")[:10])
        if day_bucket is not None:
            day_bucket["order_value"] += val
        ch_name = users.get(order["user_id"])
        if ch_name and ch_name in channels:
            channels[ch_name]["order_value"] += val
        for sku, name, qty, item_val in _iter_order_items(order, catalog_by_sku):
            row = products.setdefault(sku, {"sku": sku, "name": name, "quantity": 0, "value": 0})
            row["quantity"] += qty
            row["value"] += item_val
    statuses: dict[str, int] = {}
    for order in orders:
        statuses[order["status"]] = statuses.get(order["status"], 0) + 1
    return {
        "start": start_iso,
        "end": end.isoformat(),
        "exclude_test": bool(exclude_test),
        "users": len(users),
        "orders": len(orders),
        "active_orders": len(active_orders),
        "confirmed_orders": len(confirmed),
        "order_value": order_value,
        "avg_order_value": avg_order_value,
        "conversion": conversion,
        "deltas": deltas,
        "avg_latency_ms": round(sum(latencies) / len(latencies)) if latencies else None,
        "p50_latency_ms": p50_latency_ms,
        "p95_latency_ms": p95_latency_ms,
        "slow_reply_rate": slow_reply_rate,
        "ai_containment_rate": ai_containment_rate,
        "pending_support": pending,
        "new_support_in_period": new_support_in_period,
        "open_bug_reports": open_bug_reports,
        "daily": [{"date": d, **v} for d, v in daily.items()],
        "channels": sorted(
            [{"channel": c, **v} for c, v in channels.items()],
            key=lambda c: (-c["order_value"], -c["users"], c["channel"]),
        ),
        "products": sorted(products.values(), key=lambda p: (-p["value"], -p["quantity"]))[:5],
        "statuses": statuses,
        "recent_orders": [
            {key: o[key] for key in ("id", "created_at", "product_name", "total_price", "status")}
            for o in orders[:5]
        ],
    }
