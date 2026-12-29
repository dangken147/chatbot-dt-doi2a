"""Unit tests & read-only golden gate for offline RAG & Product Retrieval benchmark."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest

from app.config import (
    load_bot_identity,
    load_company_profile,
    load_policies,
    load_promotions,
)
from app.database import Database
from scripts.eval_rag_retrieval import compute_retrieval_metrics, evaluate_dataset

GOLDEN_PATH = Path(__file__).resolve().parent / "golden_rag_eval.json"
REAL_DB_PATH = Path(__file__).resolve().parent.parent / "dt_chatbot.db"
EXPECTED_BUCKETS = {"exact", "typo_teencode", "synonym_semantic", "negative_trap"}


def test_compute_retrieval_metrics_exact_math():
    cases = [
        {"id": "C1", "bucket": "exact", "is_negative": False, "rank": 1, "hit_top1": True, "hit_top3": True, "false_positive": False},
        {"id": "C2", "bucket": "synonym_semantic", "is_negative": False, "rank": 2, "hit_top1": False, "hit_top3": True, "false_positive": False},
        {"id": "C3", "bucket": "synonym_semantic", "is_negative": False, "rank": None, "hit_top1": False, "hit_top3": False, "false_positive": False},
        {"id": "C4", "bucket": "negative_trap", "is_negative": True, "rank": None, "hit_top1": False, "hit_top3": False, "false_positive": False},
        {"id": "C5", "bucket": "negative_trap", "is_negative": True, "rank": None, "hit_top1": False, "hit_top3": False, "false_positive": True},
    ]
    m = compute_retrieval_metrics(cases)
    assert m["total"] == 5
    assert m["positives"] == 3
    assert m["negatives"] == 2
    assert m["recall_at_1"] == pytest.approx(1 / 3, abs=1e-4)
    assert m["recall_at_3"] == pytest.approx(2 / 3, abs=1e-4)
    assert m["mrr"] == pytest.approx((1.0 + 0.5 + 0.0) / 3, abs=1e-4)
    assert m["false_positive_rate"] == pytest.approx(0.5, abs=1e-4)
    assert len(m["misses"]) == 2
    assert {x["id"] for x in m["misses"]} == {"C3", "C5"}
    assert set(m["by_bucket"].keys()) == {"exact", "synonym_semantic", "negative_trap"}


def test_golden_dataset_schema_and_buckets():
    data = json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))
    assert data["version"] == 1
    assert len(data["qa_cases"]) == 24
    assert len(data["product_cases"]) == 24
    assert {c["bucket"] for c in data["qa_cases"]} == EXPECTED_BUCKETS
    assert {c["bucket"] for c in data["product_cases"]} == EXPECTED_BUCKETS
    assert len({c["id"] for c in data["qa_cases"]}) == 24
    assert len({c["id"] for c in data["product_cases"]}) == 24


def test_evaluator_never_mutates_sqlite_db(tmp_path: Path):
    db_file = tmp_path / "readonly_check.db"
    db = Database(db_path=db_file)
    db.upsert_qa(
        {
            "id": "QA_STORE",
            "category": "cach_dung_bao_quan",
            "question": "Rong nho bảo quản được trong bao lâu?",
            "exact_keywords": "bao quan rong nho|hsd rong nho",
            "expanded_keywords": "han su dung rong nho",
            "related_tags": "bao_quan",
            "answer": "Bảo quản 6 tháng nhiệt độ phòng, 12 tháng ngăn mát.",
            "is_trap": False,
        }
    )
    db.upsert_product(
        {
            "sku": "DT-RT100",
            "name": "Okinawa - Rong nho tách nước (Gói zip 100g)",
            "brand": "Okinawa",
            "category": "Rong nho",
            "retail_price": 77000,
            "target_users": ["gia đình"],
            "synonyms": ["rong nho gói zip"],
            "notes": "",
            "sales_channel": "online",
        }
    )
    with sqlite3.connect(str(db_file)) as conn:
        conn.execute("DELETE FROM qa_embeddings")
        conn.commit()
        before_counts = {
            t: conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
            for t in ("qa_embeddings", "sessions", "orders", "support_tickets")
        }

    mini_ds = {
        "version": 1,
        "qa_cases": [
            {
                "id": "M_QA1",
                "bucket": "exact",
                "query": "rong nho bao quan duoc bao lau",
                "topic": "usage",
                "expected_qa_ids": ["QA_STORE"],
                "expected_sources": ["qa_exact:QA_STORE", "qa_rag:QA_STORE"],
                "expect_empty_rag": False,
                "expect_empty_lookup": False,
            }
        ],
        "product_cases": [
            {
                "id": "M_PR1",
                "bucket": "exact",
                "args": {"query": "rong nho goi zip 100g"},
                "expected_any_skus": ["DT-RT100"],
                "forbidden_top3_skus": [],
                "expect_empty": False,
            }
        ],
    }

    report = evaluate_dataset(
        mini_ds,
        db.get_all_products(),
        db.get_all_qa(),
        identity=load_bot_identity(),
        company_profile=load_company_profile(),
        promotions=load_promotions(),
        policies_cfg=load_policies(),
        db=db,
    )
    assert report["qa_rag"]["recall_at_1"] == 1.0
    assert report["search_products"]["recall_at_1"] == 1.0

    with sqlite3.connect(str(db_file)) as conn:
        after_counts = {
            t: conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
            for t in ("qa_embeddings", "sessions", "orders", "support_tickets")
        }
    assert after_counts == before_counts


@pytest.mark.skipif(not REAL_DB_PATH.exists(), reason="Local dt_chatbot.db not present")
def test_live_db_golden_retrieval_floors():
    """Read-only regression gate over real 43-SKU / 126-QA catalog enforcing measured retrieval floors."""
    before_stat = REAL_DB_PATH.stat()
    dataset = json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))
    db = Database(db_path=REAL_DB_PATH)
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
    after_stat = REAL_DB_PATH.stat()
    assert after_stat.st_mtime_ns == before_stat.st_mtime_ns
    assert after_stat.st_size == before_stat.st_size

    assert report["qa_rag"]["recall_at_3"] >= 0.90
    assert report["qa_rag"]["false_positive_rate"] <= 0.05
    assert report["lookup_knowledge"]["recall_at_3"] >= 0.95
    assert report["lookup_knowledge"]["false_positive_rate"] <= 0.05
    assert report["search_products"]["recall_at_3"] >= 0.95
    assert report["search_products"]["false_positive_rate"] <= 0.05

