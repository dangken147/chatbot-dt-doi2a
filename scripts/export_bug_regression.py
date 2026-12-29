"""Export bug cases from chat_bug_reports into offline golden JSON snippets or pytest stubs (read-only)."""

from __future__ import annotations

import argparse
import contextlib
import json
import sqlite3
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

DEFAULT_DB = ROOT / "dt_chatbot.db"


def load_bug_cases(
    db_path: Path,
    *,
    status: str = "open",
    ids: list[int] | None = None,
) -> list[dict[str, Any]]:
    """Read matching bug reports from SQLite without mutating the database."""
    conn = sqlite3.connect(f"file:{Path(db_path).resolve().as_posix()}?mode=ro", uri=True, timeout=3.0)
    conn.row_factory = sqlite3.Row
    with contextlib.closing(conn):
        sql = (
            "SELECT id, created_at, category, status, reporter, user_message, "
            "bot_reply, expected_reply, transcript_json FROM chat_bug_reports"
        )
        clauses: list[str] = []
        params: list[Any] = []
        if ids:
            clauses.append(f"id IN ({','.join('?' for _ in ids)})")
            params.extend(ids)
        elif status and status != "all":
            clauses.append("status = ?")
            params.append(status)
        if clauses:
            sql += " WHERE " + " AND ".join(clauses)
        sql += " ORDER BY id ASC"
        rows = conn.execute(sql, params).fetchall()

    out: list[dict[str, Any]] = []
    for r in rows:
        item = dict(r)
        try:
            item["transcript"] = json.loads(item.get("transcript_json") or "[]")
        except Exception:
            item["transcript"] = []
        out.append(item)
    return out


def _is_product_bug(case: dict[str, Any]) -> bool:
    cat = str(case.get("category") or "").lower()
    if cat in {"product_price", "promo_upsell"}:
        return True
    msg = str(case.get("user_message") or "").lower()
    return any(k in msg for k in ("mẫu", "mau ", "sản phẩm", "san pham", "yến", "rong nho", "thạch", "baby joy"))


def export_bug_cases(cases: list[dict[str, Any]], *, fmt: str = "pytest-stub") -> str:
    """Format bug cases as either 'golden-snippet' JSON or offline 'pytest-stub' Python code."""
    if fmt == "golden-snippet":
        qa_cases: list[dict[str, Any]] = []
        product_cases: list[dict[str, Any]] = []
        for c in cases:
            cid = int(c["id"])
            query = str(c.get("user_message") or "").strip()
            exp_note = str(c.get("expected_reply") or "").strip()
            note = f"Bug #{cid} ({c.get('category')}): {exp_note}" if exp_note else f"Bug #{cid} ({c.get('category')})"
            if _is_product_bug(c):
                product_cases.append(
                    {
                        "id": f"BUG_{cid:02d}",
                        "bucket": "synonym_semantic",
                        "args": {"query": query},
                        "expected_any_skus": ["TODO_FILL_SKU"],
                        "forbidden_top3_skus": [],
                        "expect_empty": False,
                        "notes": note,
                    }
                )
            else:
                qa_cases.append(
                    {
                        "id": f"BUG_{cid:02d}",
                        "bucket": "synonym_semantic",
                        "query": query,
                        "topic": "",
                        "expected_qa_ids": [],
                        "expected_sources": ["TODO_FILL_SOURCE"],
                        "expect_empty_rag": False,
                        "expect_empty_lookup": False,
                        "notes": note,
                    }
                )
        return json.dumps({"qa_cases": qa_cases, "product_cases": product_cases}, ensure_ascii=False, indent=2)

    if fmt == "pytest-stub":
        lines: list[str] = [
            '"""Auto-generated offline regression stubs from chat_bug_reports (fill assertions before committing)."""',
            "",
            "from __future__ import annotations",
            "",
            "import pytest",
            "",
        ]
        for c in cases:
            cid = int(c["id"])
            cat = str(c.get("category") or "other")
            user_msg = str(c.get("user_message") or "").strip()
            bot_reply = str(c.get("bot_reply") or "").strip().replace("\n", " ")[:160]
            expected = str(c.get("expected_reply") or "").strip() or "TODO: describe golden expected reply"
            user_turns = [
                str(t.get("message") or t.get("content") or "").strip()
                for t in (c.get("transcript") or [])
                if isinstance(t, dict) and t.get("role") == "user"
            ]
            if not user_turns and user_msg:
                user_turns = [user_msg]

            lines.extend(
                [
                    f"def test_regression_bug_case_{cid}():",
                    f'    """Bug #{cid} [{cat}] — Expected: {expected}"""',
                    f"    # Failing bot reply: {bot_reply}",
                    f"    turns = {user_turns!r}",
                    f"    trigger_message = {user_msg!r}",
                    "    assert turns and trigger_message",
                    f"    pytest.fail('TODO: wire offline AgentToolExecutor/AgentCore assertion for Bug #{cid}')",
                    "",
                ]
            )
        return "\n".join(lines)

    raise ValueError(f"Unsupported format: {fmt}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Export chat_bug_reports into offline regression stubs.")
    parser.add_argument("--db", type=Path, default=DEFAULT_DB, help="Path to SQLite DB (read-only).")
    parser.add_argument("--status", type=str, default="open", choices=("open", "resolved", "all"))
    parser.add_argument("--ids", type=str, default="", help="Comma-separated bug IDs (e.g. 44,45,46).")
    parser.add_argument("--format", dest="fmt", type=str, default="pytest-stub", choices=("pytest-stub", "golden-snippet"))
    parser.add_argument("--out", type=Path, default=None, help="Optional output file path.")
    args = parser.parse_args()

    if not args.db.exists():
        print(f"ERROR: DB not found at {args.db}", file=sys.stderr)
        return 2

    id_list = [int(x.strip()) for x in args.ids.split(",") if x.strip().isdigit()] if args.ids else None
    cases = load_bug_cases(args.db, status=args.status, ids=id_list)
    if not cases:
        print("No matching bug cases found.")
        return 0

    rendered = export_bug_cases(cases, fmt=args.fmt)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(rendered, encoding="utf-8")
        print(f"Exported {len(cases)} bug case(s) ({args.fmt}) -> {args.out}")
    else:
        print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
