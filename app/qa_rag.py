"""Hybrid RAG cho kho Q&A: BM25 (từ + bigram) kết hợp Dense Char N-gram Vector (256d) lưu cache trong SQLite."""

from __future__ import annotations

import contextlib
import hashlib
import json
import math
import re
import sqlite3
import unicodedata
from collections import Counter, OrderedDict
from pathlib import Path
from typing import Any

from app.pricing import normalize_text

_VEC_DIM = 256
_EMBED_VERSION = "v2"
_MEM_VEC_CACHE: OrderedDict[tuple[str, str], list[float]] = OrderedDict()
_MEM_VEC_CACHE_MAX = 512
_RAG_INDEX_CACHE: OrderedDict[tuple[str, str], dict[str, Any]] = OrderedDict()
_RAG_INDEX_CACHE_MAX = 16

_RAG_STOPWORDS = {
    "a", "an", "anh", "ban", "ben", "bn", "bnh", "buon", "cac", "cai", "chi",
    "cho", "co", "cua", "da", "dc", "di", "do", "duoc", "e", "em", "gi", "ha",
    "hay", "ho", "hoi", "hom", "k", "kh", "khg", "khong", "ko", "la", "lam",
    "luon", "ma", "may", "minh", "mot", "muon", "nao", "nay", "ne", "nha",
    "nhe", "nhi", "nhieu", "nhung", "noi", "o", "oi", "sao", "shop", "the",
    "thi", "tieng", "toi", "troi", "tui", "tu", "v", "va", "vay", "ve", "voi",
    "xem",
}

# Tách từ đồng âm mất dấu dễ gây false-positive (quá != quà, mưa != mua, trong != trồng)
_HOMOGRAPH_DROP_EXACT = {"quá", "mưa"}
_FARM_PREFIX_WORDS = {"nuôi", "vùng", "khu", "nuoi", "vung", "khu"}

_RAG_PHRASE_SYNONYMS: tuple[tuple[str, str, bool], ...] = (
    # (phrase, expansion, replace_original)
    ("hoa toc", "giao hang van chuyen nhanh", True),
    ("giao nhanh", "giao hang van chuyen", False),
    ("ship nhanh", "giao hang van chuyen", False),
    ("tu lanh", "bao quan lanh", False),
    ("ngan mat", "bao quan lanh tu lanh", False),
    ("nhap si", "mua si dai ly", False),
    ("in logo", "gia cong oem", False),
)

_RAG_TOKEN_SYNONYMS: dict[str, str] = {
    "hsd": "han su dung bao quan",
    "ng": "nguoi",
    "sp": "san pham",
}


def _prepare_rag_norm(text: str) -> str:
    """Làm sạch từ đồng âm gây nhiễu trước khi bỏ dấu và mở rộng từ đồng nghĩa miền DT Food."""
    nfc = unicodedata.normalize("NFC", str(text or "")).lower()
    raw_words = re.findall(r"[a-zà-ỹ0-9]+", nfc)
    kept: list[str] = []
    for idx, w in enumerate(raw_words):
        if w in _HOMOGRAPH_DROP_EXACT:
            continue
        if w == "trong" and (idx == 0 or raw_words[idx - 1] not in _FARM_PREFIX_WORDS):
            continue
        kept.append(w)
    norm = normalize_text(" ".join(kept))
    if not norm:
        return ""
    extras: list[str] = []
    for phrase, exp, replace_orig in _RAG_PHRASE_SYNONYMS:
        if re.search(rf"(?<![a-z0-9]){re.escape(phrase)}(?![a-z0-9])", norm):
            if replace_orig:
                norm = re.sub(rf"(?<![a-z0-9]){re.escape(phrase)}(?![a-z0-9])", exp, norm)
            else:
                extras.append(exp)
    expanded_words: list[str] = []
    for w in norm.split():
        syn = _RAG_TOKEN_SYNONYMS.get(w)
        if syn:
            expanded_words.extend(syn.split())
        else:
            expanded_words.append(w)
    if extras:
        expanded_words.extend(" ".join(extras).split())
    return " ".join(expanded_words).strip()


def _content_tokens(text: str) -> list[str]:
    norm = _prepare_rag_norm(text)
    if not norm:
        return []
    words = [w for w in norm.split() if len(w) >= 2 and w not in _RAG_STOPWORDS]
    bigrams = [f"{words[i]}_{words[i + 1]}" for i in range(len(words) - 1)]
    return words + bigrams


def _embed_dense_subword(text: str) -> list[float]:
    """Tạo vector 256 chiều đã chuẩn hóa L2 từ word unigram + char 3..5-gram (0 dependency, chịu lỗi chính tả)."""
    norm = _prepare_rag_norm(text)
    vec = [0.0] * _VEC_DIM
    if not norm:
        return vec

    features: list[tuple[str, float]] = []
    words = [w for w in norm.split() if w not in _RAG_STOPWORDS]
    for w in words:
        if len(w) >= 2:
            features.append((f"w:{w}", 2.0))
    padded = f" {' '.join(words)} "
    for n in (3, 4, 5):
        if len(padded) >= n:
            for i in range(len(padded) - n + 1):
                gram = padded[i : i + n]
                if gram.strip():
                    features.append((f"c{n}:{gram}", 1.0))

    for feat, weight in features:
        digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=4).digest()
        val = int.from_bytes(digest, "little")
        idx = val % _VEC_DIM
        sign = 1.0 if ((val >> 8) & 1) else -1.0
        vec[idx] += sign * weight

    norm_sq = sum(x * x for x in vec)
    if norm_sq > 0:
        inv = 1.0 / math.sqrt(norm_sq)
        vec = [round(x * inv, 5) for x in vec]
    return vec


def _cosine(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def _qa_doc_text(qa: dict[str, Any]) -> str:
    parts = [
        str(qa.get("question") or ""),
        str(qa.get("exact_keywords") or "").replace("|", " "),
        str(qa.get("expanded_keywords") or "").replace("|", " "),
        str(qa.get("related_tags") or "").replace("|", " ").replace("_", " "),
        str(qa.get("answer") or "")[:180],
    ]
    return " ".join(p for p in parts if p).strip()


def _qa_hash(doc_text: str) -> str:
    return hashlib.sha256(f"{_EMBED_VERSION}:{doc_text}".encode("utf-8")).hexdigest()[:24]


_PRODUCT_GENERIC_WORDS = {
    "yen", "sao", "chung", "rong", "nho", "tach", "nuoc", "thach", "thanh",
    "mem", "baby", "joy", "khanest", "dtnest", "okinawa", "dt", "food", "group",
    "hop", "hu", "goi", "loc", "thung", "san", "pham", "hang", "loai", "mau",
}


def _load_or_sync_vectors(
    qa_list: list[dict[str, Any]],
    db_path: Path | None = None,
) -> dict[str, list[float]]:
    """Đọc vector từ SQLite qa_embeddings khi truyền db_path (chỉ tính lại khi content_hash đổi)."""
    path = db_path
    docs: dict[str, tuple[str, str]] = {}
    for qa in qa_list:
        qid = str(qa.get("id") or "").strip()
        if not qid:
            continue
        doc = _qa_doc_text(qa)
        docs[qid] = (doc, _qa_hash(doc))

    vectors: dict[str, list[float]] = {}
    if path and Path(path).exists():
        try:
            with contextlib.closing(sqlite3.connect(str(path), timeout=3.0)) as conn, conn:
                conn.execute("PRAGMA busy_timeout = 3000")
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS qa_embeddings (
                        qa_id TEXT PRIMARY KEY,
                        content_hash TEXT NOT NULL,
                        vector_json TEXT NOT NULL
                    )
                    """
                )
                rows = conn.execute(
                    "SELECT qa_id, content_hash, vector_json FROM qa_embeddings"
                ).fetchall()
                existing = {r[0]: (r[1], r[2]) for r in rows}
                to_upsert: list[tuple[str, str, str]] = []
                for qid, (doc, chash) in docs.items():
                    hit = existing.get(qid)
                    if hit and hit[0] == chash:
                        vectors[qid] = json.loads(hit[1])
                    else:
                        vec = _embed_dense_subword(doc)
                        vectors[qid] = vec
                        to_upsert.append((qid, chash, json.dumps(vec, separators=(",", ":"))))
                stale_ids = [qid for qid in existing if qid not in docs]
                if to_upsert:
                    conn.executemany(
                        "INSERT OR REPLACE INTO qa_embeddings (qa_id, content_hash, vector_json) VALUES (?, ?, ?)",
                        to_upsert,
                    )
                if stale_ids:
                    conn.executemany(
                        "DELETE FROM qa_embeddings WHERE qa_id = ?",
                        [(qid,) for qid in stale_ids],
                    )
                return vectors
        except Exception:
            pass

    for qid, (doc, chash) in docs.items():
        key = (qid, chash)
        vec = _MEM_VEC_CACHE.get(key)
        if vec is None:
            vec = _embed_dense_subword(doc)
            _MEM_VEC_CACHE[key] = vec
            if len(_MEM_VEC_CACHE) > _MEM_VEC_CACHE_MAX:
                _MEM_VEC_CACHE.popitem(last=False)
        else:
            _MEM_VEC_CACHE.move_to_end(key)
        vectors[qid] = vec
    return vectors


def _get_or_build_rag_index(
    qa_list: list[dict[str, Any]],
    db_path: Path | None,
) -> dict[str, Any]:
    """Cache chỉ mục BM25 + vector đã giải nén theo (db_path, corpus_sig) để tránh reload SQLite mỗi lượt."""
    sig_parts: list[str] = []
    doc_texts: list[str] = []
    for qa in qa_list:
        qid = str(qa.get("id") or "").strip()
        dtxt = _qa_doc_text(qa)
        doc_texts.append(dtxt)
        sig_parts.append(f"{qid}:{_qa_hash(dtxt)}")
    corpus_sig = hashlib.sha256("|".join(sig_parts).encode("utf-8")).hexdigest()[:24]
    cache_key = (str(db_path) if db_path else "", corpus_sig)
    cached = _RAG_INDEX_CACHE.get(cache_key)
    if cached is not None:
        _RAG_INDEX_CACHE.move_to_end(cache_key)
        return cached

    doc_tokens_list: list[list[str]] = []
    doc_tfs: list[Counter[str]] = []
    doc_non_prod_sets: list[set[str]] = []
    df: Counter[str] = Counter()
    for dtxt in doc_texts:
        toks = _content_tokens(dtxt)
        doc_tokens_list.append(toks)
        doc_tfs.append(Counter(toks))
        doc_non_prod_sets.append(
            {w for w in toks if "_" not in w and w not in _PRODUCT_GENERIC_WORDS}
        )
        for t in set(toks):
            df[t] += 1

    n_docs = len(qa_list)
    avgdl = sum(len(t) for t in doc_tokens_list) / max(n_docs, 1)
    vectors = _load_or_sync_vectors(qa_list, db_path=db_path)
    doc_vecs = [vectors.get(str(qa.get("id") or "").strip(), []) for qa in qa_list]
    entry = {
        "doc_tokens_list": doc_tokens_list,
        "doc_tfs": doc_tfs,
        "doc_non_prod_sets": doc_non_prod_sets,
        "df": df,
        "avgdl": avgdl,
        "doc_vecs": doc_vecs,
    }
    _RAG_INDEX_CACHE[cache_key] = entry
    if len(_RAG_INDEX_CACHE) > _RAG_INDEX_CACHE_MAX:
        _RAG_INDEX_CACHE.popitem(last=False)
    return entry


def search_qa_hybrid(
    query: str,
    qa_list: list[dict[str, Any]],
    *,
    db_path: Path | None = None,
    top_k: int = 3,
) -> list[tuple[dict[str, Any], float]]:
    """Tìm Q&A bằng BM25 + Cosine Subword Vector (RRF) kèm ngưỡng chặn false-positive."""
    q_tokens = _content_tokens(query)
    if len(q_tokens) < 2 or not qa_list:
        return []

    idx_data = _get_or_build_rag_index(qa_list, db_path=db_path)
    doc_tokens_list: list[list[str]] = idx_data["doc_tokens_list"]
    doc_tfs: list[Counter[str]] = idx_data["doc_tfs"]
    doc_non_prod_sets: list[set[str]] = idx_data["doc_non_prod_sets"]
    df: Counter[str] = idx_data["df"]
    avgdl: float = idx_data["avgdl"]
    doc_vecs: list[list[float]] = idx_data["doc_vecs"]

    n_docs = len(qa_list)
    k1, b = 1.5, 0.75

    bm25_scores: list[float] = []
    for toks, tf in zip(doc_tokens_list, doc_tfs):
        dl = len(toks) or 1
        sc = 0.0
        for qt in q_tokens:
            f = tf.get(qt, 0)
            if f <= 0:
                continue
            idf = math.log(1.0 + (n_docs - df[qt] + 0.5) / (df[qt] + 0.5))
            sc += idf * (f * (k1 + 1.0)) / (f + k1 * (1.0 - b + b * dl / max(avgdl, 1.0)))
        bm25_scores.append(sc)

    q_vec = _embed_dense_subword(query)
    cos_scores = [_cosine(q_vec, v) for v in doc_vecs]

    bm25_rank = {idx: r for r, idx in enumerate(sorted(range(n_docs), key=lambda i: bm25_scores[i], reverse=True), 1)}
    cos_rank = {idx: r for r, idx in enumerate(sorted(range(n_docs), key=lambda i: cos_scores[i], reverse=True), 1)}

    q_non_prod = {w for w in q_tokens if "_" not in w and w not in _PRODUCT_GENERIC_WORDS}
    bm_min_hi = 1.1 if n_docs <= 10 else 2.2
    bm_min_lo = 0.7 if n_docs <= 10 else 1.2
    results: list[tuple[dict[str, Any], float]] = []
    for idx, qa in enumerate(qa_list):
        bm = bm25_scores[idx]
        cs = cos_scores[idx]
        shared_domain = q_non_prod & doc_non_prod_sets[idx]
        if len(shared_domain) < 2 and not (len(shared_domain) == 1 and cs >= 0.44):
            continue
        is_trap = bool(qa.get("is_trap") or qa.get("category") == "cau_bay")
        if is_trap:
            if not (bm >= max(2.0, bm_min_hi * 1.6) and cs >= 0.46):
                continue
        else:
            if not ((bm >= bm_min_hi and cs >= 0.30) or (bm >= bm_min_lo and cs >= 0.44)):
                continue
        rrf = (1.0 / (20.0 + bm25_rank[idx])) + (1.0 / (20.0 + cos_rank[idx]))
        final_score = round(rrf * 1000.0 + bm * 4.0 + cs * 30.0, 2)
        results.append((qa, final_score))

    results.sort(key=lambda x: x[1], reverse=True)
    return results[:top_k]
