"""Unit tests cho app/qa_rag.py (Bước 2 GĐ3: Hybrid RAG BM25 + SQLite Vector Cache)."""

from __future__ import annotations

import sqlite3

from app.database import Database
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


def test_hybrid_rag_blocks_accent_homograph_false_positives():
    """Homographs 'trong' (preposition) vs 'trồng' and 'quá' vs 'quà' must not trigger unrelated Q&As."""
    homograph_qa = [
        {
            "id": "DT14",
            "category": "thong_tin_cong_ty",
            "question": "Vùng nuôi trồng rong nho của DT Group nằm ở đâu?",
            "exact_keywords": "vùng nuôi rong nho ở đâu|vùng trồng rong nho",
            "expanded_keywords": "rong nho trồng ở đâu|khu nuôi trồng rong nho",
            "related_tags": "vung_trong",
            "answer": "Tại Ninh Hòa, tỉnh Khánh Hòa.",
            "is_trap": False,
        },
        {
            "id": "DT50",
            "category": "cach_dung_bao_quan",
            "question": "DT Nest có hộp quà biếu tặng dịp lễ Tết không?",
            "exact_keywords": "hộp quà biếu tết|quà tặng lễ tết",
            "expanded_keywords": "hộp quà tặng sang trọng",
            "related_tags": "qua_tang",
            "answer": "Có, các dòng yến sào DT Nest phù hợp làm quà biếu tặng dịp lễ Tết.",
            "is_trap": False,
        },
    ]
    assert search_qa_hybrid("giao hỏa tốc trong ngày được không", homograph_qa, db_path=None) == []
    assert search_qa_hybrid("hôm nay trời mưa buồn quá em ơi", homograph_qa, db_path=None) == []
    # Legitimate accented queries still match cleanly
    gift_hits = search_qa_hybrid("bên mình có hộp quà biếu tết không", homograph_qa, db_path=None)
    assert gift_hits and gift_hits[0][0]["id"] == "DT50"
    farm_hits = search_qa_hybrid("vùng nuôi trồng rong nho ở đâu", homograph_qa, db_path=None)
    assert farm_hits and farm_hits[0][0]["id"] == "DT14"


def test_hybrid_rag_resolves_domain_synonyms():
    """Domain abbreviations/synonyms ('hsd', 'tủ lạnh', 'ngăn mát') hit the right Q&A at rank #1."""
    syn_qa = [
        {
            "id": "DT30",
            "category": "cach_dung_bao_quan",
            "question": "Rong nho tách nước Okinawa bảo quản được trong bao lâu?",
            "exact_keywords": "bảo quản rong nho trong bao lâu|hạn dùng rong nho bao lâu",
            "expanded_keywords": "thời gian bảo quản rong nho",
            "related_tags": "bao_quan",
            "answer": "Bảo quản được 6 tháng ở nhiệt độ phòng và 12 tháng ngăn mát.",
            "is_trap": False,
        },
        {
            "id": "DT43",
            "category": "cach_dung_bao_quan",
            "question": "Yến sào DT Nest có tiện lợi để sử dụng ngay không?",
            "exact_keywords": "yến chưng sẵn mở nắp dùng ngay",
            "expanded_keywords": "yến hũ mở nắp uống được luôn không",
            "related_tags": "tien_loi",
            "answer": "Có, đóng gói tiệt trùng mở nắp dùng ngay.",
            "is_trap": False,
        },
        {
            "id": "DT49",
            "category": "cach_dung_bao_quan",
            "question": "Yến chưng DT Nest có cần bảo quản lạnh trước khi mở nắp không?",
            "exact_keywords": "yến chưng có cần bảo quản lạnh không",
            "expanded_keywords": "bảo quản lạnh yến chưng sẵn",
            "related_tags": "bao_quan_lanh",
            "answer": "Không bắt buộc, bảo quản nơi khô ráo thoáng mát, ngon hơn khi uống lạnh.",
            "is_trap": False,
        },
    ]
    hsd_hits = search_qa_hybrid("hsd rong nho bnh lau", syn_qa, db_path=None)
    assert hsd_hits and hsd_hits[0][0]["id"] == "DT30"
    cold_hits = search_qa_hybrid("mở nắp để tủ lạnh được mấy tiếng", syn_qa, db_path=None)
    assert cold_hits and cold_hits[0][0]["id"] == "DT49"


def test_lookup_knowledge_routes_express_shipping_and_cert_without_trap_leak(tmp_path):
    """'giao hỏa tốc trong ngày' routes to policy:van_chuyen (no DT14); cert query returns company_cert."""
    from app.agent_tools import AgentToolExecutor
    from app.config import load_bot_identity, load_company_profile, load_policies, load_promotions

    db = Database(db_path=tmp_path / "lk.db")
    qa_list = [
        {
            "id": "DT14",
            "category": "thong_tin_cong_ty",
            "question": "Vùng nuôi trồng rong nho của DT Group nằm ở đâu?",
            "exact_keywords": "vùng nuôi rong nho ở đâu",
            "expanded_keywords": "vùng trồng rong nho",
            "related_tags": "vung_trong",
            "answer": "Tại Ninh Hòa, tỉnh Khánh Hòa.",
            "is_trap": False,
        },
        {
            "id": "NL37",
            "category": "cau_bay",
            "question": "Có chứng nhận FDA ISO giả không?",
            "exact_keywords": "chung nhan fda iso",
            "expanded_keywords": "giay chung nhan fda",
            "related_tags": "chung_nhan",
            "answer": "Trap",
            "is_trap": True,
        },
    ]
    ex = AgentToolExecutor(
        db=db,
        user_id="u1",
        channel="web",
        session={},
        turn_id=1,
        identity=load_bot_identity(),
        company_profile=load_company_profile(),
        promotions=load_promotions(),
        policies_cfg=load_policies(),
        products=[],
        qa_list=qa_list,
        dry_run=True,
    )
    res_ship = ex._tool_lookup_knowledge({"query": "giao hỏa tốc trong ngày được không", "topic": ""})
    sources_ship = res_ship.get("sources") or []
    assert "policy:van_chuyen" in sources_ship
    assert "qa_rag:DT14" not in sources_ship

    res_cert = ex._tool_lookup_knowledge({"query": "sp ben e co giay chung nhan fda iso ko", "topic": ""})
    assert "company_cert" in (res_cert.get("sources") or [])
    assert not any("NL37" in s for s in (res_cert.get("sources") or []))

