"""Tầng SQLite nội bộ cho 43 SKU, Kho QA, Bộ nhớ hội thoại, Đơn hàng & Cần hỗ trợ."""

from __future__ import annotations

import csv
import io
import json
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any

from app.config import DATA_DIR, settings


def now_iso() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


class Database:
    """Quản lý SQLite nội bộ, tự động seed dữ liệu 43 SKU & 35 QA."""

    def __init__(self, db_path: Path | None = None) -> None:
        self.db_path = db_path or settings.db_path
        self.init_schema()
        self.seed_defaults_if_empty()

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
                    updated_at TEXT
                );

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

    def seed_defaults_if_empty(self) -> None:
        with self._connect() as conn:
            prod_count = conn.execute("SELECT COUNT(*) FROM products").fetchone()[0]
            qa_count = conn.execute("SELECT COUNT(*) FROM knowledge_qa").fetchone()[0]

        if prod_count == 0:
            products_file = DATA_DIR / "products_43sku.json"
            if products_file.exists():
                items = json.loads(products_file.read_text(encoding="utf-8"))
                self.upsert_products(items)

        if qa_count == 0:
            qa_file = DATA_DIR / "qa_knowledge.csv"
            if qa_file.exists():
                self.import_qa_csv(qa_file.read_text(encoding="utf-8-sig"), replace=True)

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
                        p["sku"],
                        int(p.get("stt", 0)),
                        p.get("barcode", ""),
                        p["name"],
                        p.get("brand", ""),
                        p.get("category", ""),
                        p.get("pack_spec", ""),
                        int(p.get("case_price", 0)),
                        int(p["retail_price"]),
                        int(p.get("retail_price_no_vat", 0)),
                        json.dumps(p.get("target_users", []), ensure_ascii=False),
                        json.dumps(p.get("synonyms", []), ensure_ascii=False),
                        p.get("buy_url", "https://sieuthidt.com"),
                        p.get("notes", ""),
                    ),
                )
        return len(items)

    def get_all_products(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM products ORDER BY stt ASC").fetchall()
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

    def get_session(self, user_id: str) -> dict[str, Any]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM sessions WHERE user_id = ?", (user_id,)
            ).fetchone()
        if not row:
            return {"user_id": user_id, "history": [], "order_state": {}, "last_products": []}
        return {
            "user_id": user_id,
            "history": json.loads(row["history_json"] or "[]"),
            "order_state": json.loads(row["order_state_json"] or "{}"),
            "last_products": json.loads(row["last_products_json"] or "[]"),
        }

    def save_session(
        self,
        user_id: str,
        history: list[dict[str, str]],
        order_state: dict[str, Any],
        last_products: list[str] | None = None,
    ) -> None:
        trimmed = history[-10:]  # Giữ tối đa 5 lượt (10 tin user/assistant)
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO sessions (
                    user_id, history_json, order_state_json, last_products_json, updated_at
                ) VALUES (?, ?, ?, ?, ?)
                """,
                (
                    user_id,
                    json.dumps(trimmed, ensure_ascii=False),
                    json.dumps(order_state, ensure_ascii=False),
                    json.dumps(last_products or [], ensure_ascii=False),
                    now_iso(),
                ),
            )

    def reset_session(self, user_id: str) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM sessions WHERE user_id = ?", (user_id,))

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
