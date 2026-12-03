"""Tầng SQLite nội bộ cho 43 SKU, Kho QA, Lịch sử chat, Bộ nhớ hội thoại, Đơn hàng & Cần hỗ trợ."""

from __future__ import annotations

import csv
import io
import json
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any

from app.config import settings


def now_iso() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


class Database:
    """Quản lý SQLite nội bộ — khởi tạo vỏ rỗng để đội tự nạp dữ liệu."""

    def __init__(self, db_path: Path | None = None) -> None:
        self.db_path = db_path or settings.db_path
        self.init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        return conn

    def init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS products (
                    sku TEXT PRIMARY KEY,
                    stt INTEGER,
                    barcode TEXT,
                    name TEXT NOT NULL,
                    brand TEXT,
                    category TEXT,
                    pack_spec TEXT,
                    case_price INTEGER DEFAULT 0,
                    retail_price INTEGER NOT NULL,
                    retail_price_no_vat INTEGER DEFAULT 0,
                    target_users_json TEXT DEFAULT '[]',
                    synonyms_json TEXT DEFAULT '[]',
                    buy_url TEXT,
                    notes TEXT
                );

                CREATE TABLE IF NOT EXISTS knowledge_qa (
                    id TEXT PRIMARY KEY,
                    category TEXT NOT NULL,
                    question TEXT NOT NULL,
                    exact_keywords TEXT DEFAULT '',
                    expanded_keywords TEXT DEFAULT '',
                    related_tags TEXT DEFAULT '',
                    answer TEXT NOT NULL,
                    is_trap INTEGER DEFAULT 0,
                    expected_behavior TEXT DEFAULT ''
                );

                CREATE TABLE IF NOT EXISTS sessions (
                    user_id TEXT PRIMARY KEY,
                    history_json TEXT DEFAULT '[]',
                    order_state_json TEXT DEFAULT '{}',
                    last_products_json TEXT DEFAULT '[]',
                    compact_state_json TEXT DEFAULT '{}',
                    updated_at TEXT
                );

                CREATE TABLE IF NOT EXISTS chat_messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    user_id TEXT NOT NULL,
                    channel TEXT NOT NULL DEFAULT 'messenger',
                    role TEXT NOT NULL,
                    message TEXT NOT NULL,
                    intent TEXT DEFAULT '',
                    matched_level TEXT DEFAULT '',
                    mode_used TEXT DEFAULT '',
                    latency_ms INTEGER DEFAULT 0
                );

                CREATE INDEX IF NOT EXISTS idx_chat_messages_user
                ON chat_messages (user_id, id);

                CREATE TABLE IF NOT EXISTS orders (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    user_id TEXT,
                    customer_name TEXT NOT NULL,
                    phone TEXT NOT NULL,
                    address TEXT NOT NULL,
                    product_sku TEXT NOT NULL,
                    product_name TEXT NOT NULL,
                    quantity INTEGER NOT NULL,
                    unit_price INTEGER NOT NULL,
                    total_price INTEGER NOT NULL,
                    status TEXT NOT NULL DEFAULT 'Mới',
                    sheet_synced INTEGER DEFAULT 0
                );

                CREATE TABLE IF NOT EXISTS support_tickets (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    user_id TEXT,
                    reason TEXT NOT NULL,
                    original_message TEXT NOT NULL,
                    phone TEXT DEFAULT '',
                    status TEXT NOT NULL DEFAULT 'Chờ xử lý',
                    sheet_synced INTEGER DEFAULT 0
                );

                CREATE TABLE IF NOT EXISTS eval_runs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    total INTEGER NOT NULL,
                    passed INTEGER NOT NULL,
                    failed INTEGER NOT NULL,
                    dangerous INTEGER NOT NULL,
                    pass_rate REAL NOT NULL,
                    details_json TEXT NOT NULL
                );
                """
            )
            # Tự động migrate an toàn nếu DB cũ chưa có cột compact_state_json
            cols = {
                r["name"] for r in conn.execute("PRAGMA table_info(sessions)").fetchall()
            }
            if "compact_state_json" not in cols:
                conn.execute(
                    "ALTER TABLE sessions ADD COLUMN compact_state_json TEXT DEFAULT '{}'"
                )

    # =========================================================================
    # PRODUCTS (SKU CRUD)
    # =========================================================================
    def upsert_products(self, items: list[dict[str, Any]]) -> int:
        with self._connect() as conn:
            for p in items:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO products (
                        sku, stt, barcode, name, brand, category, pack_spec,
                        case_price, retail_price, retail_price_no_vat,
                        target_users_json, synonyms_json, buy_url, notes
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        str(p["sku"]).strip().upper(),
                        int(p.get("stt", 0)),
                        str(p.get("barcode", "")).strip(),
                        str(p["name"]).strip(),
                        str(p.get("brand", "")).strip(),
                        str(p.get("category", "")).strip(),
                        str(p.get("pack_spec", "")).strip(),
                        int(p.get("case_price", 0) or 0),
                        int(p["retail_price"]),
                        int(p.get("retail_price_no_vat", 0) or 0),
                        json.dumps(p.get("target_users", []), ensure_ascii=False),
                        json.dumps(p.get("synonyms", []), ensure_ascii=False),
                        str(p.get("buy_url", "https://sieuthidt.com")).strip(),
                        str(p.get("notes", "")).strip(),
                    ),
                )
        return len(items)

    def upsert_product(self, item: dict[str, Any]) -> dict[str, Any]:
        sku = str(item["sku"]).strip().upper()
        if not item.get("stt"):
            with self._connect() as conn:
                existing = conn.execute(
                    "SELECT stt FROM products WHERE sku = ?", (sku,)
                ).fetchone()
                if existing:
                    item["stt"] = existing["stt"]
                else:
                    max_stt = conn.execute("SELECT COALESCE(MAX(stt), 0) FROM products").fetchone()[0]
                    item["stt"] = int(max_stt) + 1
        self.upsert_products([{**item, "sku": sku}])
        return self.get_product_by_sku(sku) or item

    def delete_product(self, sku: str) -> bool:
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM products WHERE UPPER(sku) = UPPER(?)", (sku.strip(),))
            return cur.rowcount > 0

    def get_all_products(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM products ORDER BY stt ASC, sku ASC").fetchall()
        result: list[dict[str, Any]] = []
        for r in rows:
            item = dict(r)
            item["target_users"] = json.loads(item.pop("target_users_json") or "[]")
            item["synonyms"] = json.loads(item.pop("synonyms_json") or "[]")
            result.append(item)
        return result

    def get_product_by_sku(self, sku: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            r = conn.execute(
                "SELECT * FROM products WHERE UPPER(sku) = UPPER(?)", (sku,)
            ).fetchone()
        if not r:
            return None
        item = dict(r)
        item["target_users"] = json.loads(item.pop("target_users_json") or "[]")
        item["synonyms"] = json.loads(item.pop("synonyms_json") or "[]")
        return item

    # =========================================================================
    # KNOWLEDGE QA (CRUD + CSV IMPORT/EXPORT)
    # =========================================================================
    def upsert_qa(self, item: dict[str, Any]) -> dict[str, Any]:
        qid = str(item.get("id") or "").strip().upper()
        if not qid:
            with self._connect() as conn:
                count = conn.execute("SELECT COUNT(*) FROM knowledge_qa").fetchone()[0]
            qid = f"Q{count + 1:02d}"
        is_trap_raw = item.get("is_trap", False)
        is_trap = 1 if str(is_trap_raw).strip().lower() in {"1", "true", "yes", "co", "có"} else 0
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO knowledge_qa (
                    id, category, question, exact_keywords, expanded_keywords,
                    related_tags, answer, is_trap, expected_behavior
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    qid,
                    str(item.get("category") or "khac").strip(),
                    str(item["question"]).strip(),
                    str(item.get("exact_keywords") or "").strip(),
                    str(item.get("expanded_keywords") or "").strip(),
                    str(item.get("related_tags") or "").strip(),
                    str(item["answer"]).strip(),
                    is_trap,
                    str(item.get("expected_behavior") or "").strip(),
                ),
            )
            row = conn.execute("SELECT * FROM knowledge_qa WHERE id = ?", (qid,)).fetchone()
        out = dict(row)
        out["is_trap"] = bool(out["is_trap"])
        return out

    def delete_qa(self, qid: str) -> bool:
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM knowledge_qa WHERE UPPER(id) = UPPER(?)", (qid.strip(),))
            return cur.rowcount > 0

    def import_qa_csv(self, csv_text: str, replace: bool = True) -> dict[str, Any]:
        """Nhập bộ câu hỏi từ CSV Google Sheet (Diệu/Lâm/Huy thao tác 1 click)."""
        cleaned = csv_text.lstrip("\ufeff")
        reader = csv.DictReader(io.StringIO(cleaned))
        required = {"id", "category", "question", "answer"}
        if not reader.fieldnames or not required.issubset(set(reader.fieldnames)):
            raise ValueError(
                "File CSV thiếu cột bắt buộc: id, category, question, answer"
            )

        rows_to_insert: list[tuple[Any, ...]] = []
        for row in reader:
            qid = (row.get("id") or "").strip()
            question = (row.get("question") or "").strip()
            answer = (row.get("answer") or "").strip()
            if not qid or not question or not answer:
                continue
            is_trap_raw = str(row.get("is_trap", "false")).strip().lower()
            is_trap = 1 if is_trap_raw in {"1", "true", "yes", "co", "có"} else 0
            rows_to_insert.append(
                (
                    qid,
                    (row.get("category") or "khac").strip(),
                    question,
                    (row.get("exact_keywords") or "").strip(),
                    (row.get("expanded_keywords") or "").strip(),
                    (row.get("related_tags") or "").strip(),
                    answer,
                    is_trap,
                    (row.get("expected_behavior") or "").strip(),
                )
            )

        if not rows_to_insert:
            raise ValueError("File CSV không có dòng dữ liệu hợp lệ nào.")

        with self._connect() as conn:
            if replace:
                conn.execute("DELETE FROM knowledge_qa")
            conn.executemany(
                """
                INSERT OR REPLACE INTO knowledge_qa (
                    id, category, question, exact_keywords, expanded_keywords,
                    related_tags, answer, is_trap, expected_behavior
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                rows_to_insert,
            )

        return {"imported": len(rows_to_insert), "replace": replace}

    def get_all_qa(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM knowledge_qa ORDER BY id ASC").fetchall()
        out = []
        for r in rows:
            item = dict(r)
            item["is_trap"] = bool(item["is_trap"])
            out.append(item)
        return out

    def export_qa_csv(self) -> str:
        items = self.get_all_qa()
        buf = io.StringIO()
        fieldnames = [
            "id",
            "category",
            "question",
            "exact_keywords",
            "expanded_keywords",
            "related_tags",
            "answer",
            "is_trap",
            "expected_behavior",
        ]
        writer = csv.DictWriter(buf, fieldnames=fieldnames)
        writer.writeheader()
        for item in items:
            row = dict(item)
            row["is_trap"] = "true" if row["is_trap"] else "false"
            writer.writerow(row)
        return buf.getvalue()

    # =========================================================================
    # SESSIONS & PERSISTENT CHAT HISTORY (FACEBOOK FANPAGE / WEB API)
    # =========================================================================
    def get_session(self, user_id: str) -> dict[str, Any]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM sessions WHERE user_id = ?", (user_id,)
            ).fetchone()
        if not row:
            return {
                "user_id": user_id,
                "history": [],
                "order_state": {},
                "last_products": [],
                "compact_state": {},
            }
        return {
            "user_id": user_id,
            "history": json.loads(row["history_json"] or "[]"),
            "order_state": json.loads(row["order_state_json"] or "{}"),
            "last_products": json.loads(row["last_products_json"] or "[]"),
            "compact_state": json.loads(row["compact_state_json"] or "{}"),
        }

    def save_session(
        self,
        user_id: str,
        history: list[dict[str, str]],
        order_state: dict[str, Any],
        last_products: list[str] | None = None,
        compact_state: dict[str, Any] | None = None,
    ) -> None:
        # Khi người dùng tắt Auto-Compact (threshold=0) vẫn chặn trần cứng 20 tin tránh phình vô hạn
        trimmed = history[-20:]
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO sessions (
                    user_id, history_json, order_state_json, last_products_json,
                    compact_state_json, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    user_id,
                    json.dumps(trimmed, ensure_ascii=False),
                    json.dumps(order_state, ensure_ascii=False),
                    json.dumps(last_products or [], ensure_ascii=False),
                    json.dumps(compact_state or {}, ensure_ascii=False),
                    now_iso(),
                ),
            )

    def reset_session(self, user_id: str) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM sessions WHERE user_id = ?", (user_id,))

    def append_chat_message(
        self,
        user_id: str,
        channel: str,
        role: str,
        message: str,
        intent: str = "",
        matched_level: str = "",
        mode_used: str = "",
        latency_ms: int = 0,
    ) -> int:
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO chat_messages (
                    created_at, user_id, channel, role, message,
                    intent, matched_level, mode_used, latency_ms
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    now_iso(),
                    user_id,
                    channel or "messenger",
                    role,
                    message,
                    intent,
                    matched_level,
                    mode_used,
                    int(latency_ms or 0),
                ),
            )
            return int(cur.lastrowid)

    def list_conversations(self, channel: str = "", limit: int = 100) -> list[dict[str, Any]]:
        """Liệt kê các khách hàng đã nhắn tin (mới nhất lên đầu)."""
        where = ""
        params: list[Any] = []
        if channel and channel != "all":
            where = "WHERE channel = ?"
            params.append(channel)
        params.append(limit)
        sql = f"""
            SELECT
                g.user_id,
                m.channel,
                g.message_count,
                g.last_msg_id,
                m.created_at AS last_at,
                m.message AS last_message,
                m.intent AS last_intent
            FROM (
                SELECT
                    user_id,
                    COUNT(*) AS message_count,
                    MAX(id) AS last_msg_id
                FROM chat_messages
                {where}
                GROUP BY user_id
            ) g
            JOIN chat_messages m ON m.id = g.last_msg_id
            ORDER BY g.last_msg_id DESC
            LIMIT ?
        """
        with self._connect() as conn:
            rows = conn.execute(sql, tuple(params)).fetchall()
        return [dict(r) for r in rows]

    def get_conversation_messages(self, user_id: str, limit: int = 200) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM chat_messages
                WHERE user_id = ?
                ORDER BY id ASC
                LIMIT ?
                """,
                (user_id, limit),
            ).fetchall()
        return [dict(r) for r in rows]

    def delete_conversation(self, user_id: str) -> int:
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM chat_messages WHERE user_id = ?", (user_id,))
            conn.execute("DELETE FROM sessions WHERE user_id = ?", (user_id,))
            return cur.rowcount

    # =========================================================================
    # ORDERS & SUPPORT TICKETS & EVAL RUNS
    # =========================================================================
    def create_order(self, order: dict[str, Any]) -> dict[str, Any]:
        created_at = now_iso()
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO orders (
                    created_at, user_id, customer_name, phone, address,
                    product_sku, product_name, quantity, unit_price, total_price,
                    status, sheet_synced
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    created_at,
                    order.get("user_id", ""),
                    order["customer_name"],
                    order["phone"],
                    order["address"],
                    order["product_sku"],
                    order["product_name"],
                    int(order["quantity"]),
                    int(order["unit_price"]),
                    int(order["total_price"]),
                    order.get("status", "Mới"),
                    1 if order.get("sheet_synced") else 0,
                ),
            )
            order_id = cur.lastrowid
        return {**order, "id": order_id, "created_at": created_at, "status": order.get("status", "Mới")}

    def list_orders(self, limit: int = 100) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM orders ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
        return [dict(r) for r in rows]

    def update_order_status(self, order_id: int, status: str) -> bool:
        with self._connect() as conn:
            cur = conn.execute(
                "UPDATE orders SET status = ? WHERE id = ?", (status.strip(), order_id)
            )
            return cur.rowcount > 0

    def delete_order(self, order_id: int) -> bool:
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM orders WHERE id = ?", (order_id,))
            return cur.rowcount > 0

    def mark_order_synced(self, order_id: int) -> None:
        with self._connect() as conn:
            conn.execute("UPDATE orders SET sheet_synced = 1 WHERE id = ?", (order_id,))

    def create_support_ticket(self, ticket: dict[str, Any]) -> dict[str, Any]:
        created_at = now_iso()
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO support_tickets (
                    created_at, user_id, reason, original_message, phone, status, sheet_synced
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    created_at,
                    ticket.get("user_id", ""),
                    ticket["reason"],
                    ticket["original_message"],
                    ticket.get("phone", ""),
                    ticket.get("status", "Chờ xử lý"),
                    1 if ticket.get("sheet_synced") else 0,
                ),
            )
            ticket_id = cur.lastrowid
        return {**ticket, "id": ticket_id, "created_at": created_at, "status": ticket.get("status", "Chờ xử lý")}

    def list_support_tickets(self, limit: int = 100) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM support_tickets ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
        return [dict(r) for r in rows]

    def update_ticket_status(self, ticket_id: int, status: str) -> bool:
        with self._connect() as conn:
            cur = conn.execute(
                "UPDATE support_tickets SET status = ? WHERE id = ?", (status.strip(), ticket_id)
            )
            return cur.rowcount > 0

    def mark_ticket_synced(self, ticket_id: int) -> None:
        with self._connect() as conn:
            conn.execute("UPDATE support_tickets SET sheet_synced = 1 WHERE id = ?", (ticket_id,))

    def save_eval_run(self, summary: dict[str, Any]) -> int:
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO eval_runs (
                    created_at, total, passed, failed, dangerous, pass_rate, details_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    now_iso(),
                    summary["total"],
                    summary["passed"],
                    summary["failed"],
                    summary["dangerous"],
                    summary["pass_rate"],
                    json.dumps(summary["details"], ensure_ascii=False),
                ),
            )
            return int(cur.lastrowid)
