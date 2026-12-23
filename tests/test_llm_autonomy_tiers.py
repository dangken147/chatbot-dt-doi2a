"""Tests cho kế hoạch Mở Khóa LLM 3 Mức Độ (Case #40, chat_reply safety, compare_products)."""

from __future__ import annotations

import asyncio
import json

from app import tool_router
from app.config import settings
from app.database import Database
from app.engine import ChatEngine

PRODUCTS = [
    {
        "sku": "KN-YDP70",
        "name": "KhaNest - Yến chưng đường phèn 70ml",
        "brand": "KhaNest",
        "category": "Yến hũ",
        "retail_price": 41000,
        "target_users": ["gia đình"],
        "synonyms": ["yen duong phen"],
        "sales_channel": "online",
    },
    {
        "sku": "DT-RN100",
        "name": "Okinawa - Rong nho tách nước (Gói zip 100g)",
        "brand": "Okinawa",
        "category": "Rong nho",
        "retail_price": 77000,
        "target_users": ["gia đình", "người ăn kiêng"],
        "synonyms": ["rong nho tach nuoc"],
        "sales_channel": "online",
    },
    {
        "sku": "DT-TTRN",
        "name": "Thạch thanh rong nho (15 cây/Hộp)",
        "brand": "Okinawa",
        "category": "Thạch rong nho",
        "retail_price": 77000,
        "target_users": ["gia đình"],
        "synonyms": ["thach thanh rong nho"],
        "sales_channel": "online",
    },
]


def test_case40_decline_no_and_keep_ordinal_list_after_promo_inspect(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "llm_mode", "offline")
    db = Database(db_path=tmp_path / "case40.db")
    for p in PRODUCTS:
        db.upsert_product(p)
    eng = ChatEngine(db=db)

    r1 = asyncio.run(eng.chat("u_c40", "cho anh vài mẫu sản phẩm nổi bật nhé", dry_run=False))
    assert "KhaNest" in r1["reply"] and "Okinawa" in r1["reply"]

    r2 = asyncio.run(eng.chat("u_c40", "chương trình ưu đãi của mẫu 1 thì sao em", dry_run=False))
    assert r2["intent"] == "promo_policy"
    # Danh sách 3 mẫu vẫn phải được giữ nguyên, không bị thu hẹp xuống 1 mẫu
    assert len(db.get_session("u_c40").get("last_products") or []) >= 2

    r3 = asyncio.run(eng.chat("u_c40", "không", dry_run=False))
    assert r3["mode_used"] != "deterministic_fallback"
    assert "xem thêm" in r3["reply"].lower() or "không sao" in r3["reply"].lower()

    r4 = asyncio.run(eng.chat("u_c40", "cho anh thông tin chi tiết mẫu 2 nhé", dry_run=False))
    assert "Okinawa" in r4["reply"]
    assert "77.000đ" in r4["reply"]


def test_tool_router_chat_reply_allows_safe_and_blocks_hallucinated_price(monkeypatch):
    async def safe_chat(_msgs):
        return json.dumps(
            {"action": "chat_reply", "args": {"reply": "Dạ không sao ạ, anh cứ xem thêm thoải mái nhé!"}},
            ensure_ascii=False,
        )

    monkeypatch.setattr(tool_router, "_call_tool_router_llm", safe_chat)
    ok_res = asyncio.run(
        tool_router.route_with_llm_tools(
            "để anh suy nghĩ thêm chút nha",
            products=PRODUCTS,
            promotions={},
            qa_list=[],
            identity={"hotline": "0833 83 11 83"},
            history=[],
            last_products=["KN-YDP70"],
        )
    )
    assert ok_res is not None
    assert "xem thêm" in ok_res["reply"].lower()

    async def bad_price_chat(_msgs):
        return json.dumps(
            {"action": "chat_reply", "args": {"reply": "Dạ em giảm riêng cho anh còn 20.000đ và freeship nhé!"}},
            ensure_ascii=False,
        )

    monkeypatch.setattr(tool_router, "_call_tool_router_llm", bad_price_chat)
    bad_res = asyncio.run(
        tool_router.route_with_llm_tools(
            "bớt chút đi em",
            products=PRODUCTS,
            promotions={},
            qa_list=[],
            identity={"hotline": "0833 83 11 83"},
            history=[],
            last_products=["KN-YDP70"],
        )
    )
    assert bad_res is None


def test_tool_router_compare_products_deterministic(monkeypatch):
    async def cmp_llm(_msgs):
        return json.dumps(
            {"action": "compare_products", "args": {"skus": ["KN-YDP70", "DT-RN100"]}},
            ensure_ascii=False,
        )

    monkeypatch.setattr(tool_router, "_call_tool_router_llm", cmp_llm)
    res = asyncio.run(
        tool_router.route_with_llm_tools(
            "mẫu 1 với mẫu 2 khác nhau sao em",
            products=PRODUCTS,
            promotions={},
            qa_list=[],
            identity={"hotline": "0833 83 11 83"},
            history=[],
            last_products=["KN-YDP70", "DT-RN100"],
        )
    )
    assert res is not None
    assert "41.000đ" in res["reply"]
    assert "77.000đ" in res["reply"]
    assert "36.000đ" in res["reply"]


def test_s1_order_flow_audience_browse_opened_storage_and_qty_at_name_step(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "llm_mode", "offline")
    db = Database(db_path=tmp_path / "s1_flow.db")
    for p in PRODUCTS + [
        {
            "sku": "KN-YKT70",
            "name": "Khanest - Yến chưng dành cho trẻ em Taurine + Lysine",
            "brand": "KhaNest",
            "category": "Yến hũ",
            "retail_price": 42000,
            "target_users": ["trẻ em"],
            "synonyms": ["yen tre em"],
            "sales_channel": "online",
        }
    ]:
        db.upsert_product(p)
    eng = ChatEngine(db=db)

    asyncio.run(eng.chat("u_s1b", "lên đơn giúp anh", dry_run=False))
    r2 = asyncio.run(eng.chat("u_s1b", "cho anh xem vài mẫu cho trẻ em đi", dry_run=False))
    assert "trẻ em" in r2["reply"].lower()

    asyncio.run(eng.chat("u_s1b", "mẫu 1", dry_run=False))
    r4 = asyncio.run(eng.chat("u_s1b", "mở nắp rồi bỏ tủ lạnh để được mấy ngày em", dry_run=False))
    assert "24 giờ" in r4["reply"].lower() or "ngăn mát" in r4["reply"].lower()
    assert "cứ hỏi thoải mái" not in r4["reply"].lower()

    r6 = asyncio.run(eng.chat("u_s1b", "2 hũ nha", dry_run=False))
    assert "2 hũ" in r6["reply"].lower()
    assert "84.000đ" in r6["reply"]
    assert db.get_session("u_s1b")["order_state"]["quantity"] == 2


def test_s2_sugar_free_giftbox_ordinal_pick_breakage_side_q_and_clean_name(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "llm_mode", "offline")
    db = Database(db_path=tmp_path / "s2_flow.db")
    for p in PRODUCTS + [
        {
            "sku": "KN-HQDP6",
            "name": "KhaNest - Hộp quà yến chưng đường phèn (6 hũ)",
            "brand": "KhaNest",
            "category": "Hộp quà",
            "retail_price": 264000,
            "target_users": ["quà tặng"],
            "synonyms": ["hop qua yen chung duong phen"],
            "sales_channel": "online",
        },
        {
            "sku": "DT-HQKD6",
            "name": "DTNest - Hộp quà yến chưng không đường (6 hũ)",
            "brand": "DTNest",
            "category": "Hộp quà",
            "retail_price": 319000,
            "target_users": ["quà tặng", "người ăn kiêng"],
            "synonyms": ["hop qua yen chung khong duong"],
            "sales_channel": "online",
        },
    ]:
        db.upsert_product(p)
    eng = ChatEngine(db=db)

    r_ord = asyncio.run(eng.chat("u_s2b", "Vậy cho anh đặt 1 hộp quà yến chưng không đường nhé", dry_run=False))
    assert "319.000đ" in r_ord["reply"]
    assert "không đường" in r_ord["reply"].lower()

    r_brk = asyncio.run(eng.chat("u_s2b", "À khoan, nếu gửi xa lỡ bể hũ thủy tinh thì shop xử lý sao em?", dry_run=False))
    assert "cứ hỏi thoải mái" not in r_brk["reply"].lower()
    assert "vỡ" in r_brk["reply"].lower() or "bể" in r_brk["reply"].lower() or "hotline" in r_brk["reply"].lower()

    r_nm = asyncio.run(eng.chat("u_s2b", "Anh tên Lê Hoàng Nam nha", dry_run=False))
    assert db.get_session("u_s2b")["order_state"]["customer_name"] == "Lê Hoàng Nam"
    assert "Lê Hoàng Nam nha" not in r_nm["reply"]

    asyncio.run(eng.chat("u_s2a", "cho anh vài mẫu sản phẩm nổi bật nhé", dry_run=False))
    r_m1 = asyncio.run(eng.chat("u_s2a", "ok đặt giùm anh mẫu 1 nhé", dry_run=False))
    assert "chưa tự chọn thay" not in r_m1["reply"].lower()
    assert "họ tên" in r_m1["reply"].lower()


def test_case41_taste_opinion_not_hijacked_by_qa_and_keeps_list(tmp_path, monkeypatch):
    """Case #41: 'okay mẫu 3 ăn có ngon không em' không bị SP13/Hybrid RAG cướp và giữ nguyên last_products."""
    monkeypatch.setattr(settings, "llm_mode", "offline")
    db = Database(db_path=tmp_path / "case41.db")
    kids_prods = [
        {
            "sku": "KN-YKT70",
            "name": "Khanest - Yến chưng dành cho trẻ em Taurine + Lysine",
            "brand": "KhaNest",
            "category": "Yến hũ",
            "retail_price": 42000,
            "target_users": ["trẻ em"],
            "synonyms": ["yen tre em"],
            "sales_channel": "online",
        },
        {
            "sku": "DT-YK70",
            "name": "DTNest - Yến chưng dành cho trẻ em 70ml",
            "brand": "DTNest",
            "category": "Yến hũ",
            "retail_price": 51000,
            "target_users": ["trẻ em"],
            "synonyms": ["yen tre em dtnest"],
            "sales_channel": "online",
        },
        {
            "sku": "BJVD",
            "name": "Baby Joy - Nước trái cây yến sào rong nho (vị dâu)",
            "brand": "Baby Joy",
            "category": "Nước trái cây",
            "retail_price": 330000,
            "target_users": ["trẻ em"],
            "synonyms": ["baby joy vi dau", "nuoc trai cay yen sao"],
            "sales_channel": "online",
        },
    ]
    for p in kids_prods:
        db.upsert_product(p)
    # Gài đúng dòng SP13 giá cũ 300.000đ để chứng minh Q&A/Hybrid RAG không cướp lượt hỏi cảm nhận/vị
    db.upsert_qa(
        {
            "id": "SP13",
            "category": "cach_dung_bao_quan",
            "question": "Baby Joy vị dâu (BJVD) là sản phẩm gì và một hộp có mấy chai/hũ?",
            "exact_keywords": "một hộp có mấy chai|bjvd là sản phẩm gì|một hộp mấy chai",
            "expanded_keywords": "Baby Joy dâu đóng mấy chai một hộp|hộp Baby Joy có mấy chai",
            "related_tags": "quy_cach_baby_joy|so_chai_mot_hop",
            "answer": "Dạ Baby Joy - Nước trái cây yến sào rong nho (vị dâu) (Mã BJVD) giá 300.000đ/hộp (10 Hộp/Thùng).",
            "is_trap": 0,
        }
    )
    eng = ChatEngine(db=db)

    r1 = asyncio.run(eng.chat("u_c41", "cho anh vài mẫu sản phẩm cho bé nhé", dry_run=False))
    assert "Baby Joy" in r1["reply"]
    sess1 = db.get_session("u_c41")
    list_before = list(sess1["last_products"])
    assert len(list_before) == 3

    r2 = asyncio.run(eng.chat("u_c41", "okay mẫu 3 ăn có ngon không em", dry_run=False))
    assert r2["intent"] == "product_price_recommend"
    assert "330.000đ" in r2["reply"]
    assert "300.000đ" not in r2["reply"]
    assert "10 Hộp/Thùng" not in r2["reply"]
    assert "BJVD" not in r2["reply"]
    assert "nước trái cây" in r2["reply"].lower() or "dễ dùng" in r2["reply"].lower()
    # Danh sách last_products phải giữ nguyên 3 mẫu để khách chọn tiếp
    assert db.get_session("u_c41")["last_products"] == list_before

    # Câu hỏi cảm nhận/vị trực tiếp theo tên sản phẩm cũng không bị SP13 cướp
    r3 = asyncio.run(eng.chat("u_c41_direct", "Baby Joy vị dâu uống có ngon không em", dry_run=False))
    assert r3["intent"] == "product_price_recommend"
    assert "330.000đ" in r3["reply"]
    assert "300.000đ" not in r3["reply"]


def test_case42_casual_greetings_not_matched_as_product(tmp_path, monkeypatch):
    """Case #42: 'hú em' (bỏ dấu thành 'hu em') và lời chào ngắn ('em ơi', 'ê em') không được khớp nhầm sản phẩm 6 hũ."""
    monkeypatch.setattr(settings, "llm_mode", "offline")
    db = Database(db_path=tmp_path / "case42.db")
    db.upsert_product(
        {
            "sku": "DT-YK70L6",
            "name": "DTNest - Lốc yến chưng dành cho trẻ em (6 hũ)",
            "brand": "DTNest",
            "category": "Lốc 6 hũ",
            "retail_price": 304000,
            "target_users": ["trẻ em"],
            "synonyms": ["loc yen tre em 6 hu"],
            "sales_channel": "online",
        }
    )
    eng = ChatEngine(db=db)
    for idx, msg in enumerate(["hú em", "hú", "em ơi", "ơi em", "ê em", "hú shop"]):
        r = asyncio.run(eng.chat(f"u_c42_{idx}", msg, dry_run=False))
        assert r["intent"] != "product_price_recommend", f"{msg!r} bị khớp nhầm sản phẩm: {r}"
        assert "304.000đ" not in r["reply"], f"{msg!r} phun giá 304.000đ: {r}"


def test_case43_handoff_not_hijacked_by_company_qa_hybrid_rag(tmp_path, monkeypatch):
    """Case #43: 'cho mình gặp nhân viên' phải trả lời chuyển nhân viên, không bị DT09 ('Hơn 200 nhân viên.') cướp qua hybrid_rag."""
    monkeypatch.setattr(settings, "llm_mode", "offline")
    db = Database(db_path=tmp_path / "case43.db")
    db.upsert_qa(
        {
            "id": "DT09",
            "category": "thong_tin_cong_ty",
            "question": "Công ty DT Group hiện có bao nhiêu nhân viên?",
            "exact_keywords": "bao nhiêu nhân viên|quy mô nhân sự",
            "expanded_keywords": "số lượng nhân viên công ty",
            "related_tags": "nhan_su_cong_ty",
            "answer": "Hơn 200 nhân viên.",
            "is_trap": 0,
        }
    )
    eng = ChatEngine(db=db)
    for idx, msg in enumerate(["cho mình gặp nhân viên", "muốn nói chuyện với người thật"]):
        r = asyncio.run(eng.chat(f"u_c43_{idx}", msg, dry_run=False))
        assert r["intent"] == "handoff"
        assert "200 nhân viên" not in r["reply"]
        assert "nhân viên" in r["reply"].lower() or "hotline" in r["reply"].lower()



