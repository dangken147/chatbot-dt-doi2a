"""0-API-cost offline benchmark for QA RAG, lookup_knowledge, and search_products retrieval."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from app.agent_tools import AgentToolExecutor
from app.config import (
    load_bot_identity,
    load_company_profile,
    load_policies,
    load_promotions,
)
from app.database import Database
from app.qa_rag import search_qa_hybrid

DEFAULT_DB = ROOT / "dt_chatbot.db"
DEFAULT_DATASET = ROOT / "tests" / "golden_rag_eval.json"


class _ReadOnlyDbProxy:
    """Prevents _tool_lookup_knowledge from writing qa_embeddings back to SQLite during eval."""

    db_path: Path | None = None


def compute_retrieval_metrics(case_results: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute Recall@1, Recall@3, MRR, and False-Positive Rate overall and per bucket."""
    total = len(case_results)
    positives = [c for c in case_results if not c.get("is_negative")]
    negatives = [c for c in case_results if c.get("is_negative")]

    pos_n = len(positives)
    neg_n = len(negatives)

    r1 = sum(1 for c in positives if c.get("hit_top1")) / pos_n if pos_n else 1.0
    r3 = sum(1 for c in positives if c.get("hit_top3")) / pos_n if pos_n else 1.0
    mrr = (
        sum((1.0 / c["rank"]) for c in positives if c.get("rank") and not c.get("forbidden_hit")) / pos_n
        if pos_n
        else 1.0
    )
    fpr = sum(1 for c in negatives if c.get("false_positive")) / neg_n if neg_n else 0.0

    misses = [
        c
        for c in case_results
        if (not c.get("is_negative") and (not c.get("hit_top3") or c.get("forbidden_hit")))
        or (c.get("is_negative") and c.get("false_positive"))
    ]

    buckets: dict[str, list[dict[str, Any]]] = {}
    for c in case_results:
        buckets.setdefault(str(c.get("bucket") or "unknown"), []).append(c)

    by_bucket: dict[str, dict[str, Any]] = {}
    for b_name, b_cases in buckets.items():
        b_pos = [c for c in b_cases if not c.get("is_negative")]
        b_neg = [c for c in b_cases if c.get("is_negative")]
        by_bucket[b_name] = {
            "total": len(b_cases),
            "positives": len(b_pos),
            "negatives": len(b_neg),
            "recall_at_1": round(sum(1 for c in b_pos if c.get("hit_top1")) / len(b_pos), 4) if b_pos else None,
            "recall_at_3": round(sum(1 for c in b_pos if c.get("hit_top3")) / len(b_pos), 4) if b_pos else None,
            "mrr": round(
                sum((1.0 / c["rank"]) for c in b_pos if c.get("rank") and not c.get("forbidden_hit")) / len(b_pos),
                4,
            )
            if b_pos
            else None,
            "false_positive_rate": round(sum(1 for c in b_neg if c.get("false_positive")) / len(b_neg), 4)
            if b_neg
            else None,
        }

    return {
        "total": total,
        "positives": pos_n,
        "negatives": neg_n,
        "recall_at_1": round(r1, 4),
        "recall_at_3": round(r3, 4),
        "mrr": round(mrr, 4),
        "false_positive_rate": round(fpr, 4),
        "by_bucket": by_bucket,
        "misses": misses,
    }


def _first_match_rank(retrieved: list[str], expected_set: set[str]) -> int | None:
    for idx, item in enumerate(retrieved, 1):
        if item in expected_set:
            return idx
    return None


def evaluate_dataset(
    dataset: dict[str, Any],
    products: list[dict[str, Any]],
    qa_list: list[dict[str, Any]],
    *,
    identity: dict[str, Any],
    company_profile: dict[str, Any],
    promotions: dict[str, Any],
    policies_cfg: dict[str, Any],
    db: Any = None,  # noqa: ARG001 - kept in signature for caller parity; always proxied read-only
) -> dict[str, Any]:
    """Run all 3 offline retrieval layers without writing to SQLite or calling any network API."""
    t0 = time.perf_counter()
    ro_db = _ReadOnlyDbProxy()

    def _new_executor(raw_msg: str) -> AgentToolExecutor:
        return AgentToolExecutor(
            db=ro_db,  # type: ignore[arg-type]
            user_id="rag_eval",
            channel="web",
            session={},
            turn_id=1,
            identity=identity,
            company_profile=company_profile,
            promotions=promotions,
            policies_cfg=policies_cfg,
            products=products,
            qa_list=qa_list,
            raw_user_message=raw_msg,
            dry_run=True,
        )

    qa_rag_results: list[dict[str, Any]] = []
    lookup_results: list[dict[str, Any]] = []

    for case in dataset.get("qa_cases") or []:
        cid = str(case.get("id") or "")
        bucket = str(case.get("bucket") or "")
        query = str(case.get("query") or "")
        topic = str(case.get("topic") or "")
        expected_qids = {str(x).strip() for x in (case.get("expected_qa_ids") or []) if str(x).strip()}
        expected_sources = {str(x).strip() for x in (case.get("expected_sources") or []) if str(x).strip()}
        for qid in expected_qids:
            expected_sources.add(f"qa_exact:{qid}")
            expected_sources.add(f"qa_rag:{qid}")

        # Layer 1: raw search_qa_hybrid (non-trap hits, matching runtime consumer filter)
        raw_hits = search_qa_hybrid(query, qa_list, db_path=None, top_k=3)
        non_trap_ids = [
            str(qa.get("id") or "")
            for qa, _sc in raw_hits
            if not (qa.get("is_trap") or qa.get("category") == "cau_bay")
        ]
        is_neg_rag = bool(case.get("expect_empty_rag"))
        if is_neg_rag:
            qa_rag_results.append(
                {
                    "id": cid,
                    "bucket": bucket,
                    "query": query,
                    "is_negative": True,
                    "rank": None,
                    "hit_top1": False,
                    "hit_top3": False,
                    "false_positive": len(non_trap_ids) > 0,
                    "retrieved": non_trap_ids,
                    "expected": [],
                }
            )
        else:
            rank = _first_match_rank(non_trap_ids, expected_qids)
            qa_rag_results.append(
                {
                    "id": cid,
                    "bucket": bucket,
                    "query": query,
                    "is_negative": False,
                    "rank": rank,
                    "hit_top1": rank == 1,
                    "hit_top3": rank is not None and rank <= 3,
                    "false_positive": False,
                    "retrieved": non_trap_ids,
                    "expected": sorted(expected_qids),
                }
            )

        # Layer 2: full _tool_lookup_knowledge
        ex = _new_executor(query)
        lk_res = ex._tool_lookup_knowledge({"query": query, "topic": topic})
        lk_sources = [str(s) for s in (lk_res.get("sources") or [])]
        is_neg_lk = bool(case.get("expect_empty_lookup"))
        if is_neg_lk:
            lookup_results.append(
                {
                    "id": cid,
                    "bucket": bucket,
                    "query": query,
                    "is_negative": True,
                    "rank": None,
                    "hit_top1": False,
                    "hit_top3": False,
                    "false_positive": len(lk_sources) > 0,
                    "retrieved": lk_sources,
                    "expected": [],
                }
            )
        else:
            rank_lk = _first_match_rank(lk_sources, expected_sources)
            lookup_results.append(
                {
                    "id": cid,
                    "bucket": bucket,
                    "query": query,
                    "is_negative": False,
                    "rank": rank_lk,
                    "hit_top1": rank_lk == 1,
                    "hit_top3": rank_lk is not None and rank_lk <= 3,
                    "false_positive": False,
                    "retrieved": lk_sources,
                    "expected": sorted(expected_sources),
                }
            )

    # Layer 3: _tool_search_products
    prod_results: list[dict[str, Any]] = []
    for case in dataset.get("product_cases") or []:
        cid = str(case.get("id") or "")
        bucket = str(case.get("bucket") or "")
        args = dict(case.get("args") or {})
        raw_q = str(args.get("query") or "")
        expected_skus = {str(s).strip().upper() for s in (case.get("expected_any_skus") or []) if str(s).strip()}
        forbidden_skus = {str(s).strip().upper() for s in (case.get("forbidden_top3_skus") or []) if str(s).strip()}
        is_neg = bool(case.get("expect_empty"))

        ex = _new_executor(raw_q)
        res = ex._tool_search_products(args)
        returned_skus = [str(p.get("sku") or "").upper() for p in (res.get("products") or [])]
        top3 = returned_skus[:3]

        if is_neg:
            prod_results.append(
                {
                    "id": cid,
                    "bucket": bucket,
                    "query": raw_q,
                    "args": args,
                    "is_negative": True,
                    "rank": None,
                    "hit_top1": False,
                    "hit_top3": False,
                    "forbidden_hit": False,
                    "false_positive": len(returned_skus) > 0,
                    "retrieved": top3,
                    "expected": [],
                }
            )
        else:
            forbidden_hit = bool(forbidden_skus & set(top3))
            rank_p = _first_match_rank(top3, expected_skus)
            prod_results.append(
                {
                    "id": cid,
                    "bucket": bucket,
                    "query": raw_q,
                    "args": args,
                    "is_negative": False,
                    "rank": rank_p,
                    "hit_top1": (rank_p == 1) and not forbidden_hit,
                    "hit_top3": (rank_p is not None and rank_p <= 3) and not forbidden_hit,
                    "forbidden_hit": forbidden_hit,
                    "false_positive": False,
                    "retrieved": top3,
                    "expected": sorted(expected_skus),
                    "forbidden": sorted(forbidden_skus),
                }
            )

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    return {
        "elapsed_ms": elapsed_ms,
        "qa_rag": compute_retrieval_metrics(qa_rag_results),
        "lookup_knowledge": compute_retrieval_metrics(lookup_results),
        "search_products": compute_retrieval_metrics(prod_results),
    }


def _fmt_pct(v: float | None) -> str:
    return "  —  " if v is None else f"{v * 100:5.1f}%"


def print_report(report: dict[str, Any], *, show_misses: bool = True) -> None:
    print(f"=== Offline Golden Retrieval Eval ({report['elapsed_ms']} ms · 0 API calls) ===")
    print(f"{'Layer':<18} {'Pos':>4} {'Neg':>4} {'R@1':>7} {'R@3':>7} {'MRR':>7} {'FPR':>7} {'Misses':>7}")
    print("-" * 68)
    for layer in ("qa_rag", "lookup_knowledge", "search_products"):
        m = report[layer]
        print(
            f"{layer:<18} {m['positives']:>4} {m['negatives']:>4} "
            f"{_fmt_pct(m['recall_at_1']):>7} {_fmt_pct(m['recall_at_3']):>7} "
            f"{m['mrr']:>7.3f} {_fmt_pct(m['false_positive_rate']):>7} {len(m['misses']):>7}"
        )

    if show_misses:
        for layer in ("qa_rag", "lookup_knowledge", "search_products"):
            misses = report[layer]["misses"]
            if not misses:
                continue
            print(f"\n--- {layer} misses ({len(misses)}) ---")
            for c in misses:
                tag = "FP" if c.get("false_positive") else ("FORBIDDEN" if c.get("forbidden_hit") else "MISS")
                print(
                    f"  [{tag}] {c['id']} ({c['bucket']}): {c['query']!r}\n"
                    f"        got={c['retrieved']} | expected={c['expected']}"
                )


def main() -> int:
    parser = argparse.ArgumentParser(description="Run 0-API offline RAG & product retrieval benchmark.")
    parser.add_argument("--db", type=Path, default=DEFAULT_DB, help="Path to SQLite DB (read-only).")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET, help="Path to golden JSON dataset.")
    parser.add_argument("--json", dest="json_out", type=Path, default=None, help="Save JSON report to path.")
    parser.add_argument("--no-misses", action="store_true", help="Hide per-case miss breakdown.")
    args = parser.parse_args()

    if not args.db.exists():
        print(f"ERROR: DB not found at {args.db}", file=sys.stderr)
        return 2

    dataset = json.loads(args.dataset.read_text(encoding="utf-8"))
    db = Database(db_path=args.db)
    report = evaluate_dataset(
        dataset,
        db.get_all_products(),
        db.get_all_qa(),
        identity=load_bot_identity(),
        company_profile=load_company_profile(),
        promotions=load_promotions(),
        policies_cfg=load_policies(),
        db=db,
    )
    print_report(report, show_misses=not args.no_misses)
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\nSaved JSON snapshot -> {args.json_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
