"""Read-only Harness telemetry & trace analytics over dt_chatbot.db (0 API cost)."""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import sqlite3
import sys
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

DEFAULT_DB = ROOT / "dt_chatbot.db"


def _connect_readonly(db_path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(f"file:{Path(db_path).resolve().as_posix()}?mode=ro", uri=True, timeout=3.0)
    conn.row_factory = sqlite3.Row
    return conn


def _percentile(sorted_vals: list[int], pct: float) -> int:
    if not sorted_vals:
        return 0
    idx = max(0, min(len(sorted_vals) - 1, math.ceil(len(sorted_vals) * pct) - 1))
    return int(sorted_vals[idx])


def _safe_json(raw: Any) -> dict[str, Any]:
    if not raw:
        return {}
    if isinstance(raw, dict):
        return raw
    try:
        parsed = json.loads(str(raw))
        return parsed if isinstance(parsed, dict) else {}
    except Exception:
        return {}


def analyze_database(
    db_path: Path,
    *,
    agent_only: bool = False,
    since: str = "",
) -> dict[str, Any]:
    """Aggregate runtime latency, provider failover, verifier, tool empty-hits, and bug backlog."""
    with contextlib.closing(_connect_readonly(db_path)) as conn:
        sql = (
            "SELECT id, created_at, user_id, channel, intent, mode_used, latency_ms, trace_json "
            "FROM chat_messages WHERE role != 'user'"
        )
        params: list[Any] = []
        if since:
            sql += " AND created_at >= ?"
            params.append(since)
        if agent_only:
            sql += " AND (mode_used LIKE 'agent%' OR (trace_json IS NOT NULL AND trace_json NOT IN ('', '{}')))"
        sql += " ORDER BY id ASC"
        rows = conn.execute(sql, params).fetchall()

        bug_rows = conn.execute(
            "SELECT id, category, status, user_message, expected_reply FROM chat_bug_reports ORDER BY id ASC"
        ).fetchall()

    mode_counts: Counter[str] = Counter()
    intent_counts: Counter[str] = Counter()
    latencies: list[int] = []
    traced_turns = 0
    cache_hits = 0
    circuit_open_turns = 0
    failover_turns = 0

    verifier_ok = 0
    verifier_repaired = 0
    verifier_fallback = 0
    verifier_reasons: Counter[str] = Counter()

    providers: dict[str, dict[str, Any]] = {}
    tools: dict[str, dict[str, Any]] = {}
    empty_tool_hotspots: list[dict[str, Any]] = []

    for r in rows:
        mode = str(r["mode_used"] or "unknown")
        intent = str(r["intent"] or "unknown")
        mode_counts[mode] += 1
        intent_counts[intent] += 1

        lat = int(r["latency_ms"] or 0)
        if lat > 0:
            latencies.append(lat)

        tr = _safe_json(r["trace_json"])
        if not tr:
            if "circuit_open" in mode:
                circuit_open_turns += 1
            continue

        traced_turns += 1
        if tr.get("cache_hit") or mode == "agent_cache":
            cache_hits += 1

        v = tr.get("verifier") if isinstance(tr.get("verifier"), dict) else {}
        v_reason = str(v.get("reason") or "")
        if v.get("ok"):
            verifier_ok += 1
        if v.get("repaired"):
            verifier_repaired += 1
        if v.get("fallback"):
            verifier_fallback += 1
        if v_reason and v_reason != "ok":
            verifier_reasons[v_reason] += 1
        if "circuit_open" in mode or v_reason == "circuit_open":
            circuit_open_turns += 1

        attempts = tr.get("attempts") if isinstance(tr.get("attempts"), list) else []
        turn_had_failover = False
        for att in attempts:
            if not isinstance(att, dict):
                continue
            host = str(att.get("host") or att.get("model") or "unknown")
            p_rec = providers.setdefault(
                host,
                {"attempts": 0, "ok": 0, "failed": 0, "failover_attempts": 0, "latencies": [], "errors": Counter()},
            )
            p_rec["attempts"] += 1
            if att.get("ok"):
                p_rec["ok"] += 1
            else:
                p_rec["failed"] += 1
                err_key = str(att.get("error") or "unknown_error")[:48]
                p_rec["errors"][err_key] += 1
            if att.get("fallback"):
                p_rec["failover_attempts"] += 1
                turn_had_failover = True
            att_ms = int(att.get("ms") or 0)
            if att_ms > 0:
                p_rec["latencies"].append(att_ms)
        if turn_had_failover or mode == "agent_fallback_model":
            failover_turns += 1

        tool_calls = tr.get("tools") if isinstance(tr.get("tools"), list) else []
        for tc in tool_calls:
            if not isinstance(tc, dict):
                continue
            tname = str(tc.get("name") or "unknown")
            t_rec = tools.setdefault(tname, {"calls": 0, "ok": 0, "errors": 0, "empty_hits": 0})
            t_rec["calls"] += 1
            if tc.get("ok", True):
                t_rec["ok"] += 1
            else:
                t_rec["errors"] += 1
            summ = tc.get("summary") if isinstance(tc.get("summary"), dict) else {}
            if "count" in summ and int(summ["count"]) == 0:
                t_rec["empty_hits"] += 1
                empty_tool_hotspots.append(
                    {
                        "message_id": r["id"],
                        "created_at": r["created_at"],
                        "tool": tname,
                        "args": tc.get("args") or {},
                    }
                )

    lat_sorted = sorted(latencies)
    provider_summary: dict[str, Any] = {}
    for host, rec in providers.items():
        lats = sorted(rec["latencies"])
        provider_summary[host] = {
            "attempts": rec["attempts"],
            "ok": rec["ok"],
            "failed": rec["failed"],
            "success_rate": round(rec["ok"] / rec["attempts"], 4) if rec["attempts"] else 0.0,
            "failover_attempts": rec["failover_attempts"],
            "p50_ms": _percentile(lats, 0.50),
            "p95_ms": _percentile(lats, 0.95),
            "errors": dict(rec["errors"]),
        }

    open_bugs = [dict(b) for b in bug_rows if str(b["status"] or "") != "resolved"]
    bug_by_cat = Counter(str(b["category"] or "unknown") for b in bug_rows)

    denom = traced_turns or len(rows) or 1
    return {
        "db_path": str(db_path),
        "filters": {"agent_only": agent_only, "since": since or None},
        "assistant_turns": len(rows),
        "traced_turns": traced_turns,
        "latency_ms": {
            "count": len(lat_sorted),
            "p50": _percentile(lat_sorted, 0.50),
            "p95": _percentile(lat_sorted, 0.95),
            "max": lat_sorted[-1] if lat_sorted else 0,
        },
        "mode_counts": dict(mode_counts.most_common()),
        "top_intents": dict(intent_counts.most_common(8)),
        "cache_hits": cache_hits,
        "cache_hit_rate": round(cache_hits / denom, 4) if traced_turns else 0.0,
        "failover_turns": failover_turns,
        "circuit_open_turns": circuit_open_turns,
        "verifier": {
            "ok": verifier_ok,
            "repaired": verifier_repaired,
            "fallback": verifier_fallback,
            "repair_rate": round(verifier_repaired / traced_turns, 4) if traced_turns else 0.0,
            "fallback_rate": round(verifier_fallback / traced_turns, 4) if traced_turns else 0.0,
            "reasons": dict(verifier_reasons.most_common()),
        },
        "providers": provider_summary,
        "tools": tools,
        "empty_tool_hotspots": empty_tool_hotspots[:20],
        "bug_reports": {
            "total": len(bug_rows),
            "open": len(open_bugs),
            "resolved": len(bug_rows) - len(open_bugs),
            "by_category": dict(bug_by_cat),
            "open_cases": [
                {
                    "id": b["id"],
                    "category": b["category"],
                    "user_message": str(b["user_message"] or "")[:100],
                    "expected_reply": str(b["expected_reply"] or "")[:100],
                }
                for b in open_bugs
            ],
        },
    }


def print_report(rep: dict[str, Any]) -> None:
    print(f"=== Harness Trace Analytics ({rep['assistant_turns']} assistant turns · {rep['traced_turns']} traced) ===")
    lat = rep["latency_ms"]
    print(f"Latency (n={lat['count']}): p50={lat['p50']}ms | p95={lat['p95']}ms | max={lat['max']}ms")
    print(
        f"Cache hits: {rep['cache_hits']} ({rep['cache_hit_rate']*100:.1f}%) | "
        f"Failover turns: {rep['failover_turns']} | Circuit open: {rep['circuit_open_turns']}"
    )
    v = rep["verifier"]
    print(
        f"Verifier: ok={v['ok']} | repaired={v['repaired']} ({v['repair_rate']*100:.1f}%) | "
        f"fallback={v['fallback']} ({v['fallback_rate']*100:.1f}%) | reasons={v['reasons']}"
    )

    if rep["mode_counts"]:
        print("\nMode distribution:")
        for m, c in list(rep["mode_counts"].items())[:10]:
            print(f"  {m:<28} {c:>4}")

    if rep["providers"]:
        print("\nProvider health:")
        for host, p in rep["providers"].items():
            print(
                f"  {host:<22} attempts={p['attempts']} ok={p['ok']} ({p['success_rate']*100:.1f}%) "
                f"p50={p['p50_ms']}ms p95={p['p95_ms']}ms errors={p['errors']}"
            )

    if rep["tools"]:
        print("\nTool usage:")
        for tname, t in rep["tools"].items():
            rate = (t["empty_hits"] / t["calls"] * 100.0) if t["calls"] else 0.0
            print(f"  {tname:<22} calls={t['calls']} ok={t['ok']} empty={t['empty_hits']} ({rate:.1f}%)")

    if rep["empty_tool_hotspots"]:
        print("\nEmpty tool hotspots:")
        for h in rep["empty_tool_hotspots"]:
            print(f"  msg#{h['message_id']} {h['tool']} args={h['args']}")

    bugs = rep["bug_reports"]
    print(f"\nBug reports: total={bugs['total']} | open={bugs['open']} | resolved={bugs['resolved']}")
    for oc in bugs["open_cases"]:
        print(f"  [OPEN #{oc['id']}] ({oc['category']}) U={oc['user_message']!r} | EXP={oc['expected_reply']!r}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Read-only Harness trace and bug backlog analytics.")
    parser.add_argument("--db", type=Path, default=DEFAULT_DB, help="Path to SQLite DB (read-only).")
    parser.add_argument("--agent-only", action="store_true", help="Filter to AgentCore / traced turns only.")
    parser.add_argument("--since", type=str, default="", help="ISO timestamp/date prefix filter (e.g. 2026-12-26).")
    parser.add_argument("--json", dest="json_out", type=Path, default=None, help="Write JSON summary to file.")
    args = parser.parse_args()

    if not args.db.exists():
        print(f"ERROR: DB not found at {args.db}", file=sys.stderr)
        return 2

    rep = analyze_database(args.db, agent_only=args.agent_only, since=args.since)
    print_report(rep)
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\nSaved JSON report -> {args.json_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
