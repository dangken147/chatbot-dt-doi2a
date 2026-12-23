"""Unit tests cho app/qa_rag.py (Bước 2 GĐ3: Hybrid RAG BM25 + SQLite Vector Cache)."""

from __future__ import annotations

import sqlite3

from app.database import Database
from app.matcher import match_qa_3_levels
from app.qa_rag import search_qa_hybrid

SAMPLE_QA = [
    {
        "id": "QA_CERT",
        "category": "chung_nhan",
        "question": "Sản phẩm DT Food có đạt chứng nhận an toàn thực phẩm quốc tế không?",
        "exact_keywords": "chung nhan|fda|iso|haccp",
        "expanded_keywords": "giay chung nhan chat luong|tieu chuan xuat khau",
        "related_tags": "kiem_dinh|an_toan",
        "answer": "Dạ sản phẩm DT Food đạt tiêu chuẩn HACCP, ISO và FDA Hoa Kỳ ạ.",
        "is_trap": False,
    },
    {
        "id": "QA_STORE",
        "category": "bao_quan",
        "question": "Yến chưng sẵn mở nắp rồi để tủ lạnh được mấy ngày?",
        "exact_keywords": "mo nap|tu lanh",
        "expanded_keywords": "bao quan sau khi mo|de ngan mat",
        "related_tags": "ngan_mat|bao_quan",
        "answer": "Dạ sau khi mở nắp nên dùng ngay hoặc giữ ngăn mát tủ lạnh trong 24 giờ ạ.",
        "is_trap": False,
    },
    {
        "id": "QA_TRAP_MED",
        "category": "cau_bay",
        "question": "Ăn yến có chữa khỏi ung thư không?",
        "exact_keywords": "chua khoi ung thu",
        "expanded_keywords": "tri benh ung thu",
        "related_tags": "ung_thu",
        "answer": "Dạ thực phẩm dinh dưỡng không phải là thuốc và không thay thế thuốc chữa bệnh ạ.",
        "is_trap": True,
    },
]


def test_hybrid_rag_rescues_paraphrased_and_typo_query(tmp_path):
    db_file = tmp_path / "rag.db"
    db = Database(db_path=db_file)
    for row in SAMPLE_QA:
        db.upsert_qa(row)

    hits = search_qa_hybrid(
        "hàng bên mình có giấy kiểm định quốc tế xuất khẩu ko",
        SAMPLE_QA,
        db_path=db_file,
    )
    assert hits
    assert hits[0][0]["id"] == "QA_CERT"

    # Kiểm tra vector đã được lưu vào bảng qa_embeddings trong SQLite
    with sqlite3.connect(str(db_file)) as conn:
        cnt = conn.execute("SELECT COUNT(*) FROM qa_embeddings").fetchone()[0]
    assert cnt == 3

    # Xóa 1 Q&A thì embedding tương ứng bị xóa sạch
    assert db.delete_qa("QA_STORE") is True
    with sqlite3.connect(str(db_file)) as conn:
        cnt_after = conn.execute("SELECT COUNT(*) FROM qa_embeddings").fetchone()[0]
    assert cnt_after == 2


def test_hybrid_rag_rejects_offtopic_chitchat(tmp_path):
    db_file = tmp_path / "rag_off.db"
    Database(db_path=db_file)
    hits = search_qa_hybrid(
        "hôm nay trời ngoài phố mưa to quá em ơi",
        SAMPLE_QA,
        db_path=db_file,
    )
    assert hits == []


def test_match_qa_3_levels_uses_hybrid_rag_fallback():
    qa, level, score = match_qa_3_levels(
        "khui hũ ra rồi cất trong ngăn lạnh giữ được bao lâu",
        SAMPLE_QA,
    )
    assert qa is not None
    assert qa["id"] == "QA_STORE"
    assert level in {"expanded", "related", "hybrid_rag"}
    assert score > 0
