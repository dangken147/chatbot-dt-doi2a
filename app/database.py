"""Tầng SQLite nội bộ cho 43 SKU, Kho QA, Lịch sử chat, Bộ nhớ hội thoại, Đơn hàng & Cần hỗ trợ."""

from __future__ import annotations

import csv
import io
import json
import re
import sqlite3
import unicodedata
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any

from app.config import notify_agent_data_changed, settings
from app.pricing import normalize_sales_channel


def now_iso() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _normalize_sku(sku: str) -> str:
    return re.sub(r"\s*-\s*", "-", str(sku or "").strip().upper())


PRODUCT_CSV_FIELDNAMES = [
    "sku",
    "stt",
    "barcode",
    "name",
    "brand",
    "category",
    "retail_price",
    "retail_price_no_vat",
    "target_users",
    "synonyms",
    "buy_url",
    "notes",
    "sales_channel",
]

QA_CSV_FIELDNAMES = [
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

QA_CSV_HEADER_ALIASES: dict[str, set[str]] = {
    "id": {"id", "ma", "ma_qa", "ma_q_a", "ma_cau_hoi", "code"},
    "category": {"category", "cum", "chu_de", "nhom", "nhom_cau_hoi"},
    "question": {"question", "cau_hoi", "cau_hoi_mau", "noi_dung_cau_hoi"},
    "answer": {"answer", "cau_tra_loi", "cau_tra_loi_mau", "cau_tra_loi_chuan", "dap_an", "tra_loi"},
    "exact_keywords": {"exact_keywords", "tu_khoa_cap_1", "tu_khoa_chinh_xac", "c1"},
    "expanded_keywords": {"expanded_keywords", "tu_khoa_cap_2", "tu_khoa_mo_rong", "c2"},
    "related_tags": {"related_tags", "tu_khoa_cap_3", "tu_khoa_lien_quan", "c3", "tags"},
    "is_trap": {"is_trap", "cau_bay", "bay", "la_cau_bay"},
    "expected_behavior": {"expected_behavior", "ky_vong", "ky_vong_auto_eval", "quy_tac_xu_ly"},
}

BUG_CATEGORIES: dict[str, str] = {
    "pronoun": "Sai xưng hô",
    "product_price": "Sai SP / Giá",
    "order_flow": "Lỗi đặt đơn",
    "misunderstood": "Chưa hiểu ý / Fallback",
    "upsell_promo": "Ưu đãi / Upsell",
    "other": "Khác",
}
BUG_STATUSES: dict[str, str] = {
    "open": "Mới",
    "in_progress": "Đang sửa",
    "resolved": "Đã sửa",
    "dismissed": "Bỏ qua",
}


def _normalize_csv_header(name: str) -> str:
    s = str(name or "").replace("\ufeff", "").strip().replace("đ", "d").replace("Đ", "D")
    s = unicodedata.normalize("NFD", s)
    s = "".join(ch for ch in s if unicodedata.category(ch) != "Mn")
    return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")


def _csv_safe_cell(val: Any) -> Any:
    """Chống Spreadsheet Formula Injection khi mở file CSV bằng Excel (=, +, -, @)."""
    if not isinstance(val, str) or not val:
        return val
    if val[0] in {"=", "+", "-", "@"} and not re.fullmatch(r"-\d+(?:[.,]\d+)?", val):
        return "'" + val
    return val


def _slim_image_cards(cards: list[dict[str, Any]] | None) -> list[dict[str, str]]:
    """Lọc gọn tối đa 3 thẻ sản phẩm có ảnh hợp lệ để lưu bền vững trong chat_messages."""
    slim: list[dict[str, str]] = []
    for card in cards or []:
        if not isinstance(card, dict):
            continue
        image_url = str(card.get("image_url") or "").strip()
        if not image_url or not image_url.startswith("/product-images/"):
            continue
        price_txt = str(card.get("price_formatted") or card.get("price_display") or "").strip()
        slim.append(
            {
                "sku": str(card.get("sku") or "").strip(),
                "name": str(card.get("name") or "").strip(),
                "price_formatted": price_txt,
                "image_url": image_url,
            }
        )
        if len(slim) >= 3:
            break
    return slim


_TRACE_MAX_BYTES = 4096
_TRACE_PHONE_RE = re.compile(
    r"(?<!\d)(?:\(\s*\+?84\s*\)|\+?84|0)(?:[\s.-]?\d){8,10}(?!\d)"
)
_TRACE_PUBLIC_HOTLINES = {"0833831183", "0833416868"}


def _normalize_vn_phone_digits(raw: str) -> str:
    digits = re.sub(r"\D+", "", raw or "")
    if digits.startswith("840") and len(digits) == 12:
        return "0" + digits[3:]
    if digits.startswith("84") and len(digits) in (11, 12):
        return "0" + digits[2:]
    return digits


def _contains_customer_phone(text: str) -> bool:
    """Phát hiện SĐT khách Việt Nam (0xxx / +84 / 84 / 10-11 số, trừ hotline công khai)."""
    for match in _TRACE_PHONE_RE.finditer(text or ""):
        norm_d = _normalize_vn_phone_digits(match.group(0))
        if (
            len(norm_d) in (10, 11)
            and norm_d.startswith("0")
            and norm_d not in _TRACE_PUBLIC_HOTLINES
        ):
            return True
    return False


def _mask_trace_phone_str(text: str) -> str:
    def _sub(match: re.Match[str]) -> str:
        norm_d = _normalize_vn_phone_digits(match.group(0))
        if norm_d in _TRACE_PUBLIC_HOTLINES:
            return match.group(0)
        if len(norm_d) in (10, 11) and norm_d.startswith("0"):
            return f"{norm_d[:3]}****{norm_d[-3:]}"
        return match.group(0)

    return _TRACE_PHONE_RE.sub(_sub, text)


def _mask_trace_phones(obj: Any) -> Any:
    """Che SĐT khách (0xxx / +84 / 10-11 số -> 090****456) đệ quy trong trace trước khi lưu SQLite/export."""
    if isinstance(obj, str):
        return _mask_trace_phone_str(obj)
    if isinstance(obj, list):
        return [_mask_trace_phones(v) for v in obj]
    if isinstance(obj, dict):
        out: dict[str, Any] = {}
        for k, v in obj.items():
            ks = str(k)
            if isinstance(v, str) and any(tok in ks.lower() for tok in ("phone", "sdt", "tel")):
                norm_d = _normalize_vn_phone_digits(v)
                if (
                    len(norm_d) in (10, 11)
                    and norm_d.startswith("0")
                    and norm_d not in _TRACE_PUBLIC_HOTLINES
                ):
                    out[ks] = f"{norm_d[:3]}****{norm_d[-3:]}"
                    continue
            out[ks] = _mask_trace_phones(v)
        return out
    return obj


def _cap_trace_strings(obj: Any, max_str_len: int) -> Any:
    if isinstance(obj, str):
        return obj if len(obj) <= max_str_len else (obj[: max(0, max_str_len - 1)] + "…")
    if isinstance(obj, list):
        return [_cap_trace_strings(v, max_str_len) for v in obj]
    if isinstance(obj, dict):
        return {str(k): _cap_trace_strings(v, max_str_len) for k, v in obj.items()}
    return obj


def _slim_trace(trace: dict[str, Any] | None) -> dict[str, Any]:
    """Chuẩn hóa, che SĐT và giới hạn trace_json <= 4096 byte UTF-8 hợp lệ."""
    if not isinstance(trace, dict) or not trace:
        return {}
    cleaned = _mask_trace_phones(trace)
    if not isinstance(cleaned, dict):
        return {}
    if isinstance(cleaned.get("attempts"), list):
        cleaned["attempts"] = cleaned["attempts"][:8]
    if isinstance(cleaned.get("tools"), list):
        cleaned["tools"] = cleaned["tools"][:8]

    def _byte_len(payload: dict[str, Any]) -> int:
        return len(json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))

    cand = _cap_trace_strings(cleaned, 240)
    if _byte_len(cand) <= _TRACE_MAX_BYTES:
        return cand
    cand = _cap_trace_strings(cleaned, 80)
    if _byte_len(cand) <= _TRACE_MAX_BYTES:
        return cand
    if isinstance(cand.get("tools"), list):
        cand["tools"] = [
            {k: t[k] for k in ("name", "ok", "summary") if isinstance(t, dict) and k in t}
            for t in cand["tools"][:6]
            if isinstance(t, dict)
        ]
    if isinstance(cand.get("attempts"), list):
        cand["attempts"] = cand["attempts"][:4]
    if _byte_len(cand) <= _TRACE_MAX_BYTES:
        return cand
    return {
        "model_used": str(cand.get("model_used") or "")[:64],
        "rounds": int(cand.get("rounds") or 0),
        "cache_hit": bool(cand.get("cache_hit")),
        "verifier": cand.get("verifier") if isinstance(cand.get("verifier"), dict) else {},
        "truncated": True,
    }


def _parse_trace_json(raw_trace: Any) -> dict[str, Any]:
    if not raw_trace:
        return {}
    try:
        parsed = json.loads(raw_trace) if isinstance(raw_trace, str) else raw_trace
        return parsed if isinstance(parsed, dict) else {}
    except (ValueError, TypeError):
        return {}


def _format_trace_summary_line(trace: dict[str, Any] | None) -> str:
    if not isinstance(trace, dict) or not trace:
        return ""
    parts: list[str] = []
    if trace.get("model_used"):
        parts.append(f"model={trace['model_used']}")
    if trace.get("cache_hit"):
        parts.append("cache=HIT")
    attempts = trace.get("attempts") or []
    if isinstance(attempts, list) and attempts:
        att_bits = []
        for a in attempts[:6]:
            if not isinstance(a, dict):
                continue
            status = "ok" if a.get("ok") else (a.get("error") or "err")
            tag = f"{a.get('model') or '?'}({status},{int(a.get('ms') or 0)}ms"
            if a.get("probe"):
                tag += ",probe"
            tag += ")"
            att_bits.append(tag)
        if att_bits:
            parts.append("attempts=" + " -> ".join(att_bits))
    tools = trace.get("tools") or []
    if isinstance(tools, list) and tools:
        tool_bits = []
        for t in tools[:6]:
            if not isinstance(t, dict):
                continue
            ok_txt = "ok" if t.get("ok", True) else "err"
            tool_bits.append(f"{t.get('name') or '?'}({ok_txt})")
        if tool_bits:
            parts.append("tools=" + ",".join(tool_bits))
    ver = trace.get("verifier")
    if isinstance(ver, dict) and ver:
        v_txt = "ok" if ver.get("ok") else (ver.get("reason") or "fail")
        if ver.get("repaired"):
            v_txt += "->repaired"
        elif ver.get("fallback"):
            v_txt += "->fallback"
        parts.append(f"verifier={v_txt}")
    return " · ".join(parts)


def _hydrate_chat_message(row: sqlite3.Row) -> dict[str, Any]:
    item = dict(row)
    raw_cards = item.pop("cards_json", None)
    cards: list[dict[str, str]] = []
    if raw_cards:
        try:
            parsed = json.loads(raw_cards)
            if isinstance(parsed, list):
                cards = _slim_image_cards(parsed)
        except (ValueError, TypeError):
            cards = []
    item["cards"] = cards
    raw_trace = item.pop("trace_json", None)
    item["trace"] = _parse_trace_json(raw_trace)
    return item


class Database:
    """Quản lý SQLite nội bộ — khởi tạo vỏ rỗng để đội tự nạp dữ liệu."""

    def __init__(self, db_path: Path | None = None) -> None:
        self.db_path = db_path or settings.db_path
        self.init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=5.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA busy_timeout = 5000")
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    def init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute("PRAGMA journal_mode = WAL")
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS products (
                    sku TEXT PRIMARY KEY,
                    stt INTEGER,
                    barcode TEXT,
                    name TEXT NOT NULL,
                    brand TEXT,
                    category TEXT,
                    retail_price INTEGER NOT NULL,
                    retail_price_no_vat INTEGER DEFAULT 0,
                    target_users_json TEXT DEFAULT '[]',
                    synonyms_json TEXT DEFAULT '[]',
                    buy_url TEXT,
                    notes TEXT,
                    sales_channel TEXT NOT NULL DEFAULT 'online'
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

                CREATE TABLE IF NOT EXISTS qa_embeddings (
                    qa_id TEXT PRIMARY KEY,
                    content_hash TEXT NOT NULL,
                    vector_json TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS sessions (
                    user_id TEXT PRIMARY KEY,
                    history_json TEXT DEFAULT '[]',
                    order_state_json TEXT DEFAULT '{}',
                    last_products_json TEXT DEFAULT '[]',
                    compact_state_json TEXT DEFAULT '{}',
                    customer_pronoun TEXT DEFAULT '',
                    customer_region TEXT DEFAULT '',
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
                    latency_ms INTEGER DEFAULT 0,
                    cards_json TEXT NOT NULL DEFAULT '[]',
                    trace_json TEXT NOT NULL DEFAULT '{}'
                );

                CREATE TABLE IF NOT EXISTS conversation_control (
                    user_id TEXT PRIMARY KEY,
                    mode TEXT NOT NULL DEFAULT 'bot',
                    updated_at TEXT NOT NULL,
                    source TEXT NOT NULL DEFAULT 'manual'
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

                CREATE TABLE IF NOT EXISTS chat_bug_reports (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    source TEXT NOT NULL DEFAULT 'conversation',
                    user_id TEXT NOT NULL DEFAULT '',
                    channel TEXT NOT NULL DEFAULT 'web',
                    message_id INTEGER,
                    category TEXT NOT NULL DEFAULT 'other',
                    status TEXT NOT NULL DEFAULT 'open',
                    reporter TEXT NOT NULL DEFAULT '',
                    user_message TEXT NOT NULL DEFAULT '',
                    bot_reply TEXT NOT NULL DEFAULT '',
                    expected_reply TEXT NOT NULL DEFAULT '',
                    resolution_note TEXT NOT NULL DEFAULT '',
                    transcript_json TEXT NOT NULL DEFAULT '[]',
                    session_snapshot_json TEXT NOT NULL DEFAULT '{}'
                );

                CREATE INDEX IF NOT EXISTS idx_chat_bug_reports_status_id
                ON chat_bug_reports (status, id DESC);

                CREATE INDEX IF NOT EXISTS idx_chat_bug_reports_msg_id
                ON chat_bug_reports (message_id);

                CREATE INDEX IF NOT EXISTS idx_chat_bug_reports_user_msg
                ON chat_bug_reports (user_id, message_id);

                CREATE INDEX IF NOT EXISTS idx_orders_unsynced
                ON orders (sheet_synced, id);

                CREATE INDEX IF NOT EXISTS idx_support_tickets_unsynced
                ON support_tickets (sheet_synced, id);

                CREATE INDEX IF NOT EXISTS idx_support_tickets_user_id
                ON support_tickets (user_id, id DESC);

                CREATE INDEX IF NOT EXISTS idx_chat_messages_channel_user_id
                ON chat_messages (channel, user_id, id);
                """
            )
            try:
                conn.execute(
                    """
                    CREATE UNIQUE INDEX IF NOT EXISTS idx_chat_bug_reports_msg_id_uniq
                    ON chat_bug_reports (message_id)
                    WHERE message_id IS NOT NULL
                    """
                )
            except sqlite3.IntegrityError:
                pass
            # Tự động migrate an toàn nếu DB cũ chưa có cột mới
            cols = {
                r["name"] for r in conn.execute("PRAGMA table_info(sessions)").fetchall()
            }
            if "compact_state_json" not in cols:
                conn.execute(
                    "ALTER TABLE sessions ADD COLUMN compact_state_json TEXT DEFAULT '{}'"
                )
            if "customer_pronoun" not in cols:
                conn.execute(
                    "ALTER TABLE sessions ADD COLUMN customer_pronoun TEXT DEFAULT ''"
                )
            if "customer_region" not in cols:
                conn.execute(
                    "ALTER TABLE sessions ADD COLUMN customer_region TEXT DEFAULT ''"
                )
            control_cols = {
                r["name"] for r in conn.execute("PRAGMA table_info(conversation_control)").fetchall()
            }
            if "source" not in control_cols:
                # Human modes saved by older builds were also set automatically after handoff.
                # Treat them as legacy and let the bot resume until an operator explicitly takes over.
                conn.execute(
                    "ALTER TABLE conversation_control ADD COLUMN source TEXT NOT NULL DEFAULT 'legacy'"
                )
            prod_cols = {
                r["name"] for r in conn.execute("PRAGMA table_info(products)").fetchall()
            }
            if "pack_spec" in prod_cols or "case_price" in prod_cols:
                try:
                    for col in ("pack_spec", "case_price"):
                        if col in prod_cols:
                            conn.execute(f"ALTER TABLE products DROP COLUMN {col}")
                except sqlite3.OperationalError:
                    conn.executescript(
                        """
                        CREATE TABLE products_new (
                            sku TEXT PRIMARY KEY,
                            stt INTEGER,
                            barcode TEXT,
                            name TEXT NOT NULL,
                            brand TEXT,
                            category TEXT,
                            retail_price INTEGER NOT NULL,
                            retail_price_no_vat INTEGER DEFAULT 0,
                            target_users_json TEXT DEFAULT '[]',
                            synonyms_json TEXT DEFAULT '[]',
                            buy_url TEXT,
                            notes TEXT
                        );
                        INSERT INTO products_new (
                            sku, stt, barcode, name, brand, category,
                            retail_price, retail_price_no_vat,
                            target_users_json, synonyms_json, buy_url, notes
                        )
                        SELECT sku, stt, barcode, name, brand, category,
                               retail_price, retail_price_no_vat,
                               target_users_json, synonyms_json, buy_url, notes
                        FROM products;
                        DROP TABLE products;
                        ALTER TABLE products_new RENAME TO products;
                        """
                    )
            prod_cols_after = {
                r["name"] for r in conn.execute("PRAGMA table_info(products)").fetchall()
            }
            if "sales_channel" not in prod_cols_after:
                conn.execute(
                    "ALTER TABLE products ADD COLUMN sales_channel TEXT NOT NULL DEFAULT 'online'"
                )
            chat_msg_cols = {
                r["name"] for r in conn.execute("PRAGMA table_info(chat_messages)").fetchall()
            }
            if "cards_json" not in chat_msg_cols:
                conn.execute(
                    "ALTER TABLE chat_messages ADD COLUMN cards_json TEXT NOT NULL DEFAULT '[]'"
                )
            if "trace_json" not in chat_msg_cols:
                conn.execute(
                    "ALTER TABLE chat_messages ADD COLUMN trace_json TEXT NOT NULL DEFAULT '{}'"
                )

    def seed_from_json_if_empty(
        self,
        products_path: Path,
        qa_path: Path,
    ) -> dict[str, int]:
        """Nạp 1 lần danh mục SKU và Q&A sạch từ JSON chỉ khi bảng tương ứng đang rỗng (0 dòng)."""
        seeded_products = 0
        seeded_qa = 0
        if self.count_products() == 0 and products_path.is_file():
            raw_prods = json.loads(products_path.read_text(encoding="utf-8"))
            if isinstance(raw_prods, list) and raw_prods:
                seeded_products = self.upsert_products(raw_prods)
        if self.count_qa() == 0 and qa_path.is_file():
            raw_qas = json.loads(qa_path.read_text(encoding="utf-8"))
            if isinstance(raw_qas, list) and raw_qas:
                for item in raw_qas:
                    if isinstance(item, dict) and item.get("question") and item.get("answer"):
                        self.upsert_qa(item)
                        seeded_qa += 1
        return {"products": seeded_products, "qa": seeded_qa}

    # =========================================================================
    # PRODUCTS (SKU CRUD)
    # =========================================================================
    def upsert_products(self, items: list[dict[str, Any]]) -> int:
        with self._connect() as conn:
            for p in items:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO products (
                        sku, stt, barcode, name, brand, category,
                        retail_price, retail_price_no_vat,
                        target_users_json, synonyms_json, buy_url, notes, sales_channel
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        _normalize_sku(p["sku"]),
                        int(p.get("stt", 0)),
                        str(p.get("barcode", "")).strip(),
                        str(p["name"]).strip(),
                        str(p.get("brand", "")).strip(),
                        str(p.get("category", "")).strip(),
                        int(p["retail_price"]),
                        int(p.get("retail_price_no_vat", 0) or 0),
                        json.dumps(p.get("target_users", []), ensure_ascii=False),
                        json.dumps(p.get("synonyms", []), ensure_ascii=False),
                        str(p.get("buy_url", "https://sieuthidt.com")).strip(),
                        str(p.get("notes", "")).strip(),
                        normalize_sales_channel(p.get("sales_channel")),
                    ),
                )
        notify_agent_data_changed()
        return len(items)

    def upsert_product(self, item: dict[str, Any]) -> dict[str, Any]:
        sku = _normalize_sku(item["sku"])
        payload = {**item, "sku": sku}
        if not payload.get("stt"):
            with self._connect() as conn:
                existing = conn.execute(
                    "SELECT stt FROM products WHERE sku = ?", (sku,)
                ).fetchone()
                if existing:
                    payload["stt"] = existing["stt"]
                else:
                    max_stt = conn.execute("SELECT COALESCE(MAX(stt), 0) FROM products").fetchone()[0]
                    payload["stt"] = int(max_stt) + 1
        self.upsert_products([payload])
        return self.get_product_by_sku(sku) or payload

    def delete_product(self, sku: str) -> bool:
        norm_sku = _normalize_sku(sku)
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM products WHERE UPPER(sku) = UPPER(?)", (norm_sku,))
            deleted = cur.rowcount > 0
        if deleted:
            notify_agent_data_changed()
        return deleted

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

    def export_products_csv(self) -> str:
        """Xuất toàn bộ kho SKU theo thứ tự hiển thị; danh sách được giữ nguyên dưới dạng JSON UTF-8."""
        buf = io.StringIO(newline="")
        writer = csv.DictWriter(buf, fieldnames=PRODUCT_CSV_FIELDNAMES, extrasaction="ignore")
        writer.writeheader()
        for product in self.get_all_products():
            row = {key: _csv_safe_cell(product.get(key, "")) for key in PRODUCT_CSV_FIELDNAMES}
            row["target_users"] = _csv_safe_cell(
                json.dumps(
                    product.get("target_users") or [], ensure_ascii=False, separators=(",", ":")
                )
            )
            row["synonyms"] = _csv_safe_cell(
                json.dumps(
                    product.get("synonyms") or [], ensure_ascii=False, separators=(",", ":")
                )
            )
            writer.writerow(row)
        return buf.getvalue()

    def get_product_by_sku(self, sku: str) -> dict[str, Any] | None:
        norm_sku = _normalize_sku(sku)
        with self._connect() as conn:
            r = conn.execute(
                "SELECT * FROM products WHERE UPPER(sku) = UPPER(?)", (norm_sku,)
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
        is_trap_raw = item.get("is_trap", False)
        is_trap = 1 if str(is_trap_raw).strip().lower() in {"1", "true", "yes", "co", "có"} else 0
        with self._connect() as conn:
            if not qid:
                conn.execute("BEGIN IMMEDIATE")
                rows = conn.execute("SELECT id FROM knowledge_qa").fetchall()
                max_num = max(
                    (
                        int(r[0][1:])
                        for r in rows
                        if r[0] and r[0].upper().startswith("Q") and r[0][1:].isdigit()
                    ),
                    default=0,
                )
                qid = f"Q{max_num + 1:02d}"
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
        notify_agent_data_changed()
        return out

    def delete_qa(self, qid: str) -> bool:
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM knowledge_qa WHERE UPPER(id) = UPPER(?)", (qid.strip(),))
            conn.execute("DELETE FROM qa_embeddings WHERE UPPER(qa_id) = UPPER(?)", (qid.strip(),))
            deleted = cur.rowcount > 0
        if deleted:
            notify_agent_data_changed()
        return deleted

    def import_qa_csv(self, csv_text: str, replace: bool = False) -> dict[str, Any]:
        """Nhập bộ câu hỏi từ CSV Google Sheet/Excel (mặc định Gộp an toàn, hỗ trợ cột tiếng Việt)."""
        cleaned = csv_text.lstrip("\ufeff")
        first_line = next((ln for ln in cleaned.splitlines() if ln.strip()), "")
        delimiter = ";" if first_line.count(";") > first_line.count(",") else ","
        reader = csv.DictReader(io.StringIO(cleaned), delimiter=delimiter)
        if not reader.fieldnames:
            raise ValueError("File CSV trống hoặc không có dòng tiêu đề.")

        col_map: dict[str, str] = {}
        for raw_col in reader.fieldnames:
            norm = _normalize_csv_header(raw_col)
            for canonical, aliases in QA_CSV_HEADER_ALIASES.items():
                if norm in aliases and canonical not in col_map:
                    col_map[canonical] = raw_col
                    break

        required = {"id", "question", "answer"}
        missing = sorted(required - set(col_map))
        if missing:
            raise ValueError(
                "File CSV thiếu cột bắt buộc: "
                + ", ".join(missing)
                + " (hỗ trợ cả tiếng Việt: Mã, Câu hỏi mẫu, Câu trả lời mẫu)."
            )

        parsed_rows: list[dict[str, Any]] = []
        skipped = 0
        has_trap_col = "is_trap" in col_map
        for row in reader:
            question = (row.get(col_map["question"]) or "").strip()
            answer = (row.get(col_map["answer"]) or "").strip()
            if not question or not answer:
                skipped += 1
                continue
            qid = (row.get(col_map["id"]) or "").strip().upper()
            category = (
                (row.get(col_map["category"]) or "").strip() if "category" in col_map else ""
            ) or "khac"
            if has_trap_col:
                is_trap_raw = str(row.get(col_map["is_trap"]) or "").strip().lower()
                is_trap = 1 if is_trap_raw in {"1", "true", "yes", "co", "có"} else 0
            else:
                cat_norm = _normalize_csv_header(category)
                is_trap = 1 if ("cau_bay" in cat_norm or "bẫy" in category.lower()) else 0

            parsed_rows.append(
                {
                    "id": qid,
                    "category": category,
                    "question": question,
                    "exact_keywords": (
                        (row.get(col_map["exact_keywords"]) or "").strip()
                        if "exact_keywords" in col_map
                        else ""
                    ),
                    "expanded_keywords": (
                        (row.get(col_map["expanded_keywords"]) or "").strip()
                        if "expanded_keywords" in col_map
                        else ""
                    ),
                    "related_tags": (
                        (row.get(col_map["related_tags"]) or "").strip()
                        if "related_tags" in col_map
                        else ""
                    ),
                    "answer": answer,
                    "is_trap": is_trap,
                    "expected_behavior": (
                        (row.get(col_map["expected_behavior"]) or "").strip()
                        if "expected_behavior" in col_map
                        else ""
                    ),
                }
            )

        if not parsed_rows:
            raise ValueError("File CSV không có dòng dữ liệu hợp lệ nào.")

        with self._connect() as conn:
            existing_rows = conn.execute("SELECT id FROM knowledge_qa").fetchall()
            existing_ids = {r[0].upper() for r in existing_rows if r[0]}
            known_ids = set(existing_ids) if not replace else set()
            for r in parsed_rows:
                if r["id"]:
                    known_ids.add(r["id"])
            max_q_num = max(
                (int(k[1:]) for k in known_ids if k.startswith("Q") and k[1:].isdigit()),
                default=0,
            )

            deduped: dict[str, tuple[Any, ...]] = {}
            for r in parsed_rows:
                qid = r["id"]
                if not qid:
                    max_q_num += 1
                    qid = f"Q{max_q_num:02d}"
                deduped[qid] = (
                    qid,
                    r["category"],
                    r["question"],
                    r["exact_keywords"],
                    r["expanded_keywords"],
                    r["related_tags"],
                    r["answer"],
                    r["is_trap"],
                    r["expected_behavior"],
                )

            final_rows = list(deduped.values())
            if replace:
                deleted_old = len(existing_ids)
                inserted = len(final_rows)
                updated = 0
                conn.execute("DELETE FROM knowledge_qa")
                try:
                    conn.execute("DELETE FROM qa_embeddings")
                except sqlite3.OperationalError:
                    pass
            else:
                deleted_old = 0
                updated = sum(1 for row_tuple in final_rows if row_tuple[0] in existing_ids)
                inserted = len(final_rows) - updated

            conn.executemany(
                """
                INSERT OR REPLACE INTO knowledge_qa (
                    id, category, question, exact_keywords, expanded_keywords,
                    related_tags, answer, is_trap, expected_behavior
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                final_rows,
            )

        notify_agent_data_changed()
        return {
            "imported": len(final_rows),
            "inserted": inserted,
            "updated": updated,
            "deleted_old": deleted_old,
            "skipped": skipped,
            "replace": replace,
        }

    def get_all_qa(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM knowledge_qa ORDER BY id ASC").fetchall()
        out = []
        for r in rows:
            item = dict(r)
            item["is_trap"] = bool(item["is_trap"])
            out.append(item)
        return out

    def get_qa_by_id(self, qid: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            r = conn.execute(
                "SELECT * FROM knowledge_qa WHERE UPPER(id) = UPPER(?)", (qid.strip(),)
            ).fetchone()
        if not r:
            return None
        item = dict(r)
        item["is_trap"] = bool(item["is_trap"])
        return item

    def export_qa_template_csv(self) -> str:
        buf = io.StringIO()
        writer = csv.DictWriter(buf, fieldnames=QA_CSV_FIELDNAMES)
        writer.writeheader()
        return buf.getvalue()

    def export_qa_csv(self) -> str:
        items = self.get_all_qa()
        buf = io.StringIO()
        writer = csv.DictWriter(buf, fieldnames=QA_CSV_FIELDNAMES)
        writer.writeheader()
        for item in items:
            row = {k: _csv_safe_cell(v) for k, v in item.items()}
            row["is_trap"] = "true" if item.get("is_trap") else "false"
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
                "customer_pronoun": "",
                "customer_region": "",
            }

        def _safe_json(raw: Any, expected: type, default: Any) -> Any:
            try:
                val = json.loads(raw) if raw else default
                return val if isinstance(val, expected) else default
            except (ValueError, TypeError):
                return default

        return {
            "user_id": user_id,
            "history": _safe_json(row["history_json"], list, []),
            "order_state": _safe_json(row["order_state_json"], dict, {}),
            "last_products": _safe_json(row["last_products_json"], list, []),
            "compact_state": _safe_json(row["compact_state_json"], dict, {}),
            "customer_pronoun": (row["customer_pronoun"] or "").strip(),
            "customer_region": (row["customer_region"] or "").strip(),
        }

    def save_session(
        self,
        user_id: str,
        history: list[dict[str, str]],
        order_state: dict[str, Any],
        last_products: list[str] | None = None,
        compact_state: dict[str, Any] | None = None,
        customer_pronoun: str = "",
        customer_region: str = "",
    ) -> None:
        # COMPACT_AFTER_MESSAGES tối đa là 100, nên trần 120 tin tránh mất tin trước khi
        # kịp nén, đồng thời vẫn chặn phình vô hạn khi người dùng tắt Auto-Compact (threshold=0).
        trimmed = history[-120:]
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO sessions (
                    user_id, history_json, order_state_json, last_products_json,
                    compact_state_json, customer_pronoun, customer_region, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    user_id,
                    json.dumps(trimmed, ensure_ascii=False),
                    json.dumps(order_state, ensure_ascii=False),
                    json.dumps(last_products or [], ensure_ascii=False),
                    json.dumps(compact_state or {}, ensure_ascii=False),
                    (customer_pronoun or "").strip(),
                    (customer_region or "").strip(),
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
        cards: list[dict[str, Any]] | None = None,
        trace: dict[str, Any] | None = None,
    ) -> int:
        slim_cards_json = json.dumps(_slim_image_cards(cards), ensure_ascii=False)
        slim_trace_json = json.dumps(
            _slim_trace(trace), ensure_ascii=False, separators=(",", ":")
        )
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO chat_messages (
                    created_at, user_id, channel, role, message,
                    intent, matched_level, mode_used, latency_ms, cards_json, trace_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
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
                    slim_cards_json,
                    slim_trace_json,
                ),
            )
            return int(cur.lastrowid)

    def get_conversation_mode(self, user_id: str) -> str:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT mode, source FROM conversation_control WHERE user_id = ?", (user_id,)
            ).fetchone()
        if not row:
            return "bot"
        mode = str(row["mode"] or "bot")
        if mode == "human" and str(row["source"] or "legacy") != "manual":
            return "bot"
        return mode

    def set_conversation_mode(self, user_id: str, mode: str, source: str = "manual") -> None:
        if mode not in {"bot", "human", "awaiting_phone"}:
            raise ValueError("mode phải là bot, awaiting_phone hoặc human")
        if source not in {"manual", "bot", "legacy"}:
            raise ValueError("source không hợp lệ")
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO conversation_control (user_id, mode, updated_at, source)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(user_id) DO UPDATE SET mode = excluded.mode, updated_at = excluded.updated_at, source = excluded.source
                """,
                (user_id, mode, now_iso(), source),
            )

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
                m.intent AS last_intent,
                COALESCE(s.customer_pronoun, '') AS customer_pronoun,
                COALESCE(s.customer_region, '') AS customer_region,
                COALESCE(s.order_state_json, '{{}}') AS order_state_json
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
            LEFT JOIN sessions s ON s.user_id = g.user_id
            ORDER BY g.last_msg_id DESC
            LIMIT ?
        """
        with self._connect() as conn:
            rows = conn.execute(sql, tuple(params)).fetchall()
        items: list[dict[str, Any]] = []
        for r in rows:
            item = dict(r)
            raw_order = item.pop("order_state_json", "{}") or "{}"
            try:
                order_state = json.loads(raw_order)
            except ValueError:
                order_state = {}
            if not isinstance(order_state, dict):
                order_state = {}
            item["customer_name"] = str(order_state.get("customer_name") or "").strip()
            item["order_active"] = bool(order_state.get("active"))
            item["order_step"] = str(order_state.get("step") or "").strip() if item["order_active"] else ""
            items.append(item)
        return items

    def get_conversation_messages(self, user_id: str, limit: int = 200) -> list[dict[str, Any]]:
        """Lấy tối đa `limit` tin nhắn MỚI NHẤT của khách theo thứ tự tăng dần id (không ẩn tin >200)."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM (
                    SELECT * FROM chat_messages
                    WHERE user_id = ?
                    ORDER BY id DESC
                    LIMIT ?
                )
                ORDER BY id ASC
                """,
                (user_id, limit),
            ).fetchall()
        return [_hydrate_chat_message(r) for r in rows]

    def count_conversation_messages(self, user_id: str) -> int:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT COUNT(*) AS cnt FROM chat_messages WHERE user_id = ?",
                (user_id,),
            ).fetchone()
        return int(row["cnt"] if row else 0)

    def get_conversation_messages_after(
        self, user_id: str, after_id: int, limit: int = 200
    ) -> list[dict[str, Any]]:
        """Tin nhắn mới hơn `after_id` của 1 khách (con trỏ = chat_messages.id), tăng dần."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM chat_messages
                WHERE user_id = ? AND id > ?
                ORDER BY id ASC
                LIMIT ?
                """,
                (user_id, int(after_id), limit),
            ).fetchall()
        return [_hydrate_chat_message(r) for r in rows]

    def get_last_message_id(self, user_id: str) -> int:
        """ID tin nhắn lớn nhất của khách (0 nếu chưa có tin nào)."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT COALESCE(MAX(id), 0) AS last_id FROM chat_messages WHERE user_id = ?",
                (user_id,),
            ).fetchone()
        return int(row["last_id"] if row else 0)

    def get_conversation_updates_bundle(
        self, user_id: str, after_id: int, limit: int = 200
    ) -> dict[str, Any]:
        """Gom 6 truy vấn của endpoint poll /updates vào duy nhất 1 kết nối SQLite."""
        with self._connect() as conn:
            msg_rows = conn.execute(
                """
                SELECT * FROM chat_messages
                WHERE user_id = ? AND id > ?
                ORDER BY id ASC
                LIMIT ?
                """,
                (user_id, int(after_id), limit),
            ).fetchall()
            agg_row = conn.execute(
                "SELECT COUNT(*) AS cnt, COALESCE(MAX(id), 0) AS max_id FROM chat_messages WHERE user_id = ?",
                (user_id,),
            ).fetchone()
            sess_row = conn.execute(
                "SELECT * FROM sessions WHERE user_id = ?", (user_id,)
            ).fetchone()
            mode_row = conn.execute(
                "SELECT mode, source FROM conversation_control WHERE user_id = ?",
                (user_id,),
            ).fetchone()
            rep_rows = conn.execute(
                """
                SELECT message_id, id FROM chat_bug_reports
                WHERE user_id = ? AND message_id IS NOT NULL
                """,
                (user_id,),
            ).fetchall()

        messages = [_hydrate_chat_message(r) for r in msg_rows]
        total = int(agg_row["cnt"] if agg_row else 0)
        last_id = (
            int(messages[-1]["id"])
            if messages
            else (0 if total == 0 else int(agg_row["max_id"] if agg_row else 0))
        )
        if not sess_row:
            session = {
                "user_id": user_id,
                "history": [],
                "order_state": {},
                "last_products": [],
                "compact_state": {},
                "customer_pronoun": "",
                "customer_region": "",
            }
        else:
            def _safe_json(raw: Any, expected_type: type, default: Any) -> Any:
                try:
                    val = json.loads(raw or "")
                    return val if isinstance(val, expected_type) else default
                except Exception:
                    return default

            session = {
                "user_id": user_id,
                "history": _safe_json(sess_row["history_json"], list, []),
                "order_state": _safe_json(sess_row["order_state_json"], dict, {}),
                "last_products": _safe_json(sess_row["last_products_json"], list, []),
                "compact_state": _safe_json(sess_row["compact_state_json"], dict, {}),
                "customer_pronoun": (sess_row["customer_pronoun"] or "").strip(),
                "customer_region": (sess_row["customer_region"] or "").strip(),
            }
        if not mode_row:
            conv_mode = "bot"
        else:
            m = str(mode_row["mode"] or "bot")
            conv_mode = "bot" if (m == "human" and str(mode_row["source"] or "legacy") != "manual") else m
        reported_map = {int(r["message_id"]): int(r["id"]) for r in rep_rows}
        return {
            "messages": messages,
            "total": total,
            "last_id": last_id,
            "session": session,
            "conversation_mode": conv_mode,
            "reported_messages": reported_map,
        }

    def update_session_profile(
        self,
        user_id: str,
        customer_pronoun: str | None = None,
        customer_region: str | None = None,
    ) -> dict[str, Any]:
        """Cho phép Quản trị viên chỉnh tay xưng hô / vùng giọng của khách hàng (cập nhật nguyên tử, không ghi đè history/order_state)."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT customer_pronoun, customer_region, compact_state_json FROM sessions WHERE user_id = ?",
                (user_id,),
            ).fetchone()
            if row:
                pronoun = (
                    (row["customer_pronoun"] or "").strip()
                    if customer_pronoun is None
                    else customer_pronoun.strip().lower()
                )
                region = (
                    (row["customer_region"] or "").strip()
                    if customer_region is None
                    else customer_region.strip().lower()
                )
                try:
                    c_state = json.loads(row["compact_state_json"] or "{}")
                    if not isinstance(c_state, dict):
                        c_state = {}
                except (ValueError, TypeError):
                    c_state = {}
                if customer_pronoun is not None:
                    c_state["_admin_pronoun_locked"] = True
                if customer_region is not None:
                    c_state["_admin_region_locked"] = True
                conn.execute(
                    """
                    UPDATE sessions
                    SET customer_pronoun = ?, customer_region = ?, compact_state_json = ?, updated_at = ?
                    WHERE user_id = ?
                    """,
                    (pronoun, region, json.dumps(c_state, ensure_ascii=False), now_iso(), user_id),
                )
            else:
                pronoun = "" if customer_pronoun is None else customer_pronoun.strip().lower()
                region = "" if customer_region is None else customer_region.strip().lower()
                c_state: dict[str, Any] = {}
                if customer_pronoun is not None:
                    c_state["_admin_pronoun_locked"] = True
                if customer_region is not None:
                    c_state["_admin_region_locked"] = True
                conn.execute(
                    """
                    INSERT INTO sessions (
                        user_id, history_json, order_state_json, last_products_json,
                        compact_state_json, customer_pronoun, customer_region, updated_at
                    ) VALUES (?, '[]', '{}', '[]', ?, ?, ?, ?)
                    """,
                    (user_id, json.dumps(c_state, ensure_ascii=False), pronoun, region, now_iso()),
                )
        return {
            "user_id": user_id,
            "customer_pronoun": pronoun or "anh/chị",
            "customer_region": region or "neutral",
        }

    def delete_conversation(self, user_id: str) -> int:
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM chat_messages WHERE user_id = ?", (user_id,))
            conn.execute("DELETE FROM sessions WHERE user_id = ?", (user_id,))
            conn.execute("DELETE FROM conversation_control WHERE user_id = ?", (user_id,))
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

    def count_products(self) -> int:
        with self._connect() as conn:
            return int(conn.execute("SELECT COUNT(*) FROM products").fetchone()[0])

    def count_qa(self) -> int:
        with self._connect() as conn:
            return int(conn.execute("SELECT COUNT(*) FROM knowledge_qa").fetchone()[0])

    def count_conversations(self) -> int:
        with self._connect() as conn:
            return int(conn.execute("SELECT COUNT(DISTINCT user_id) FROM chat_messages").fetchone()[0])

    def count_orders(self) -> int:
        with self._connect() as conn:
            return int(conn.execute("SELECT COUNT(*) FROM orders").fetchone()[0])

    def count_unsynced_orders(self) -> int:
        with self._connect() as conn:
            return int(conn.execute("SELECT COUNT(*) FROM orders WHERE sheet_synced = 0").fetchone()[0])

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

    def mark_orders_synced(self, order_ids: list[int]) -> None:
        clean_ids = [int(i) for i in order_ids if i is not None]
        if not clean_ids:
            return
        with self._connect() as conn:
            conn.executemany(
                "UPDATE orders SET sheet_synced = 1 WHERE id = ?",
                [(i,) for i in clean_ids],
            )

    def list_unsynced_orders(self, limit: int = 200) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM orders WHERE sheet_synced = 0 ORDER BY id ASC LIMIT ?",
                (limit,),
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

    def count_support_tickets(self) -> int:
        with self._connect() as conn:
            return int(conn.execute("SELECT COUNT(*) FROM support_tickets").fetchone()[0])

    def count_unsynced_tickets(self) -> int:
        with self._connect() as conn:
            return int(conn.execute("SELECT COUNT(*) FROM support_tickets WHERE sheet_synced = 0").fetchone()[0])

    def get_support_ticket(self, ticket_id: int) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM support_tickets WHERE id = ?", (int(ticket_id),)
            ).fetchone()
        return dict(row) if row else None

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

    def delete_support_ticket(self, ticket_id: int) -> bool:
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM support_tickets WHERE id = ?", (ticket_id,))
            return cur.rowcount > 0

    def update_latest_support_ticket_phone(self, user_id: str, phone: str) -> int | None:
        """Cập nhật SĐT vào phiếu hỗ trợ gần nhất của khách (khi khách bổ sung SĐT ở lượt sau handoff)."""
        clean_phone = (phone or "").strip()
        if not clean_phone:
            return None
        with self._connect() as conn:
            row = conn.execute(
                "SELECT id FROM support_tickets WHERE user_id = ? ORDER BY id DESC LIMIT 1",
                (user_id,),
            ).fetchone()
            if not row:
                return None
            tid = int(row["id"])
            conn.execute(
                "UPDATE support_tickets SET phone = ?, sheet_synced = 0 WHERE id = ?",
                (clean_phone, tid),
            )
            return tid

    def mark_ticket_synced(self, ticket_id: int) -> None:
        with self._connect() as conn:
            conn.execute("UPDATE support_tickets SET sheet_synced = 1 WHERE id = ?", (ticket_id,))

    def mark_tickets_synced(self, ticket_ids: list[int]) -> None:
        clean_ids = [int(i) for i in ticket_ids if i is not None]
        if not clean_ids:
            return
        with self._connect() as conn:
            conn.executemany(
                "UPDATE support_tickets SET sheet_synced = 1 WHERE id = ?",
                [(i,) for i in clean_ids],
            )

    def list_unsynced_tickets(self, limit: int = 200) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM support_tickets WHERE sheet_synced = 0 ORDER BY id ASC LIMIT ?",
                (limit,),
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

    # =========================================================================
    # CHAT BUG REPORTS (Case lỗi hội thoại)
    # =========================================================================
    @staticmethod
    def _hydrate_bug_row(row: sqlite3.Row | dict[str, Any]) -> dict[str, Any]:
        item = dict(row)
        try:
            transcript = json.loads(item.pop("transcript_json", "[]") or "[]")
        except ValueError:
            transcript = []
        item["transcript"] = transcript if isinstance(transcript, list) else []
        try:
            snapshot = json.loads(item.pop("session_snapshot_json", "{}") or "{}")
        except ValueError:
            snapshot = {}
        item["session_snapshot"] = snapshot if isinstance(snapshot, dict) else {}
        return item

    def get_message_context(
        self, message_id: int, context_limit: int = 12
    ) -> dict[str, Any] | None:
        """Chụp tối đa `context_limit` tin gần nhất tới `message_id` + trạng thái phiên hiện tại."""
        with self._connect() as conn:
            target = conn.execute(
                "SELECT * FROM chat_messages WHERE id = ?", (message_id,)
            ).fetchone()
            if not target:
                return None
            rows = conn.execute(
                """
                SELECT * FROM chat_messages
                WHERE user_id = ? AND id <= ?
                ORDER BY id DESC
                LIMIT ?
                """,
                (target["user_id"], message_id, max(1, int(context_limit))),
            ).fetchall()
        rows = list(reversed(rows))
        transcript = [
            {
                "id": int(r["id"]),
                "role": r["role"],
                "message": r["message"],
                "created_at": r["created_at"],
            }
            for r in rows
        ]
        user_message = ""
        for r in rows:
            if int(r["id"]) == int(message_id):
                break
            if r["role"] == "user":
                user_message = r["message"]
        session = self.get_session(target["user_id"])
        order_state = session.get("order_state") or {}
        return {
            "message_id": int(message_id),
            "user_id": target["user_id"],
            "channel": target["channel"],
            "user_message": user_message,
            "bot_reply": target["message"] if target["role"] == "assistant" else "",
            "transcript": transcript,
            "session_snapshot": {
                "captured_at": now_iso(),
                "customer_pronoun": session.get("customer_pronoun") or "anh/chị",
                "customer_region": session.get("customer_region") or "neutral",
                "order_state": order_state,
                "last_products": session.get("last_products") or [],
                "target_meta": {
                    "intent": target["intent"] or "",
                    "matched_level": target["matched_level"] or "",
                    "mode_used": target["mode_used"] or "",
                    "latency_ms": int(target["latency_ms"] or 0),
                    "created_at": target["created_at"],
                    "trace": _parse_trace_json(
                        target["trace_json"] if "trace_json" in target.keys() else None
                    ),
                },
            },
        }

    def find_bug_report_by_message_id(self, message_id: int) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM chat_bug_reports WHERE message_id = ? ORDER BY id DESC LIMIT 1",
                (message_id,),
            ).fetchone()
        return self._hydrate_bug_row(row) if row else None

    def get_reported_message_map(self, user_id: str) -> dict[int, int]:
        """message_id -> bug_id để bubble hiển thị 'Đã ghi #id' thay vì 'Báo lỗi'."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT message_id, id FROM chat_bug_reports
                WHERE user_id = ? AND message_id IS NOT NULL
                """,
                (user_id,),
            ).fetchall()
        return {int(r["message_id"]): int(r["id"]) for r in rows}

    def create_bug_report(self, data: dict[str, Any]) -> dict[str, Any]:
        created_at = now_iso()
        transcript = data.get("transcript") or []
        snapshot = data.get("session_snapshot") or {}
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO chat_bug_reports (
                    created_at, updated_at, source, user_id, channel, message_id,
                    category, status, reporter, user_message, bot_reply,
                    expected_reply, resolution_note, transcript_json, session_snapshot_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    created_at,
                    created_at,
                    str(data.get("source") or "conversation"),
                    str(data.get("user_id") or ""),
                    str(data.get("channel") or "web"),
                    data.get("message_id"),
                    str(data.get("category") or "other"),
                    str(data.get("status") or "open"),
                    str(data.get("reporter") or ""),
                    str(data.get("user_message") or ""),
                    str(data.get("bot_reply") or ""),
                    str(data.get("expected_reply") or ""),
                    str(data.get("resolution_note") or ""),
                    json.dumps(transcript, ensure_ascii=False),
                    json.dumps(snapshot, ensure_ascii=False),
                ),
            )
            bug_id = int(cur.lastrowid)
        return self.get_bug_report(bug_id) or {}

    def get_bug_report(self, bug_id: int) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM chat_bug_reports WHERE id = ?", (bug_id,)
            ).fetchone()
        return self._hydrate_bug_row(row) if row else None

    def list_bug_reports(
        self,
        *,
        status: str = "all",
        category: str = "all",
        query: str = "",
        ids: list[int] | None = None,
        limit: int = 200,
    ) -> list[dict[str, Any]]:
        where: list[str] = []
        params: list[Any] = []
        if status and status != "all":
            where.append("status = ?")
            params.append(status)
        if category and category != "all":
            where.append("category = ?")
            params.append(category)
        if ids:
            where.append(f"id IN ({','.join('?' for _ in ids)})")
            params.extend(int(i) for i in ids)
        sql = "SELECT * FROM chat_bug_reports"
        if where:
            sql += " WHERE " + " AND ".join(where)
        sql += " ORDER BY id DESC LIMIT ?"
        params.append(max(1, int(limit)))
        with self._connect() as conn:
            rows = conn.execute(sql, tuple(params)).fetchall()
        items = [self._hydrate_bug_row(r) for r in rows]
        q = (query or "").strip().lower()
        if q:
            items = [
                it
                for it in items
                if q
                in " ".join(
                    [
                        f"#{it.get('id')}",
                        str(it.get("user_id") or ""),
                        str(it.get("user_message") or ""),
                        str(it.get("bot_reply") or ""),
                        str(it.get("expected_reply") or ""),
                        str(it.get("resolution_note") or ""),
                        str(it.get("reporter") or ""),
                    ]
                ).lower()
            ]
        return items

    def count_open_bug_reports(self) -> int:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT COUNT(*) AS n FROM chat_bug_reports WHERE status IN ('open', 'in_progress')"
            ).fetchone()
        return int(row["n"] if row else 0)

    def update_bug_report(
        self,
        bug_id: int,
        *,
        status: str | None = None,
        category: str | None = None,
        expected_reply: str | None = None,
        resolution_note: str | None = None,
    ) -> dict[str, Any] | None:
        sets: list[str] = []
        params: list[Any] = []
        if status is not None:
            sets.append("status = ?")
            params.append(status)
        if category is not None:
            sets.append("category = ?")
            params.append(category)
        if expected_reply is not None:
            sets.append("expected_reply = ?")
            params.append(expected_reply)
        if resolution_note is not None:
            sets.append("resolution_note = ?")
            params.append(resolution_note)
        if not sets:
            return self.get_bug_report(bug_id)
        sets.append("updated_at = ?")
        params.append(now_iso())
        params.append(bug_id)
        with self._connect() as conn:
            cur = conn.execute(
                f"UPDATE chat_bug_reports SET {', '.join(sets)} WHERE id = ?",
                tuple(params),
            )
            if cur.rowcount == 0:
                return None
        return self.get_bug_report(bug_id)

    def delete_bug_report(self, bug_id: int) -> bool:
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM chat_bug_reports WHERE id = ?", (bug_id,))
            return cur.rowcount > 0

    def export_bug_reports_csv(self, items: list[dict[str, Any]]) -> str:
        buf = io.StringIO()
        buf.write("\ufeff")
        writer = csv.writer(buf)
        writer.writerow(
            [_csv_safe_cell(h) for h in (
                "ID",
                "Thời gian",
                "Trạng thái",
                "Loại lỗi",
                "Nguồn",
                "Kênh",
                "User ID",
                "Người ghi",
                "Câu khách",
                "Bot trả lời",
                "Mong muốn",
                "Ghi chú xử lý",
            )]
        )
        for it in items:
            writer.writerow(
                [
                    _csv_safe_cell(it.get("id")),
                    _csv_safe_cell(it.get("created_at")),
                    _csv_safe_cell(BUG_STATUSES.get(str(it.get("status")), it.get("status"))),
                    _csv_safe_cell(BUG_CATEGORIES.get(str(it.get("category")), it.get("category"))),
                    _csv_safe_cell(it.get("source")),
                    _csv_safe_cell(it.get("channel")),
                    _csv_safe_cell(it.get("user_id")),
                    _csv_safe_cell(it.get("reporter")),
                    _csv_safe_cell(it.get("user_message")),
                    _csv_safe_cell(it.get("bot_reply")),
                    _csv_safe_cell(it.get("expected_reply")),
                    _csv_safe_cell(it.get("resolution_note")),
                ]
            )
        return buf.getvalue()

    def format_bug_reports_markdown(self, items: list[dict[str, Any]]) -> str:
        blocks: list[str] = ["# Danh sách case lỗi Chatbot", ""]
        for it in items:
            snap = it.get("session_snapshot") or {}
            meta = snap.get("target_meta") or {}
            cat = BUG_CATEGORIES.get(str(it.get("category")), it.get("category") or "")
            st = BUG_STATUSES.get(str(it.get("status")), it.get("status") or "")
            blocks.append(f"## Case #{it.get('id')} [{cat}] ({st})")
            blocks.append(
                f"- Kênh: {it.get('channel') or ''} · User: {it.get('user_id') or ''}"
                f" · {it.get('created_at') or ''} · Người ghi: {it.get('reporter') or '—'}"
            )
            blocks.append(
                f"- Intent: {meta.get('intent') or '—'} · Mode: {meta.get('mode_used') or '—'}"
                f" · Xưng hô: {snap.get('customer_pronoun') or 'anh/chị'}"
                f" · Vùng: {snap.get('customer_region') or 'neutral'}"
                f" · Bước đơn: {(snap.get('order_state') or {}).get('step') or '—'}"
            )
            trace_line = _format_trace_summary_line(meta.get("trace"))
            if trace_line:
                blocks.append(f"- Trace: {trace_line}")
            blocks.extend(["", "**Hội thoại:**"])
            for turn in it.get("transcript") or []:
                role = "Khách" if turn.get("role") == "user" else "Bot"
                blocks.append(f"- {role}: {turn.get('message') or ''}")
            if it.get("expected_reply"):
                blocks.extend(["", f"**Mong muốn:** {it['expected_reply']}"])
            if it.get("resolution_note"):
                blocks.extend(["", f"**Ghi chú xử lý:** {it['resolution_note']}"])
            blocks.append("")
        return "\n".join(blocks).strip() + "\n"
