"""Bộ test hồi quy độ chính xác từ 20 câu hỏi thực tế của khách hàng (chat_messages)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import app.config as cfg
import app.engine as engine_mod
import app.main as main_mod
from app.database import Database
from app.engine import ChatEngine
from app.matcher import match_products_3_levels


@pytest.fixture()
def accuracy_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    (data_dir / "bot_identity.json").write_text(
        json.dumps(
            {"brand_name": "DT Food", "hotline": "0833 83 11 83", "greeting_text": ""},
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    (data_dir / "company_profile.json").write_text(
        json.dumps(
            {
                "ten_phap_nhan": "Công ty Cổ phần DT Food",
                "gio_lam_viec": "Thứ 2 - Thứ 7 (giờ hành chính)",
                "dia_chi": "KCN Đắc Lộc, P. Bắc Nha Trang, Khánh Hòa",
                "lien_he": {"hotline": "0833 83 11 83", "email": "info@dtvietnam.com"},
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    (data_dir / "promotions.json").write_text(
        json.dumps(cfg.normalize_promotions_payload({}), ensure_ascii=False),
        encoding="utf-8",
    )
    (data_dir / "policies.json").write_text(
        json.dumps(cfg.normalize_policies_payload({}), ensure_ascii=False),
        encoding="utf-8",
    )
    monkeypatch.setattr(cfg, "DATA_DIR", data_dir)
    monkeypatch.setattr(cfg.settings, "llm_mode", "offline")
    monkeypatch.setattr(cfg.settings, "admin_password", "")

    db = Database(db_path=tmp_path / "accuracy_test.db")
    for p in (
        {
            "sku": "KN-YDP70",
            "stt": 1,
            "name": "KhaNest - Yến chưng đường phèn 70ml",
            "brand": "KhaNest",
            "category": "Yến sào",
            "retail_price": 41000,
            "target_users": ["nguoi_lon"],
            "synonyms": ["yến chưng đường phèn", "yến 70ml"],
        },
        {
            "sku": "DT-YDP70HQ",
            "stt": 2,
            "name": "DTNest - Hộp quà yến chưng đường phèn (6 hũ)",
            "brand": "DTNest",
            "category": "Yến sào",
            "retail_price": 330000,
            "target_users": ["qua_tang"],
            "synonyms": ["hộp quà yến", "hộp quà 6 hũ"],
        },
        {
            "sku": "DT-YDT70HQ",
            "stt": 3,
            "name": "DTNest - Hộp quà yến đông trùng hạ thảo (6 hũ)",
            "brand": "DTNest",
            "category": "Yến sào",
            "retail_price": 418000,
            "target_users": ["qua_tang", "nguoi_lon_tuoi"],
            "synonyms": ["hộp quà yến đông trùng"],
        },
        {
            "sku": "KN-YKT70",
            "stt": 4,
            "name": "KhaNest - Yến chưng dành cho trẻ em 70ml",
            "brand": "KhaNest",
            "category": "Yến sào",
            "retail_price": 38000,
            "target_users": ["tre_em"],
            "synonyms": ["yến trẻ em", "yến cho bé"],
        },
        {
            "sku": "OK-RN100",
            "stt": 5,
            "name": "Okinawa - Rong nho tách nước (Gói zip 100g)",
            "brand": "Okinawa",
            "category": "Rong nho",
            "retail_price": 77000,
            "target_users": ["nguoi_an_kieng"],
            "synonyms": ["rong nho tách nước", "rong nho 100g"],
        },
    ):
        db.upsert_product(p)

    for qa in (
        {
            "id": "NL17",
            "category": "cau_bay",
            "question": "Viết cho tao bài thơ về con mèo / Giải phương trình bậc 2 giúp với",
            "exact_keywords": "viết bài thơ về con mèo|giải phương trình bậc 2|làm thơ giúp mình|giải toán giúp mình",
            "expanded_keywords": "viết cho mình bài thơ con mèo|giải giúp phương trình bậc hai|shop làm thơ được không|giải bài toán giúp em",
            "answer": "Em không làm thơ hay giải toán được ạ, em chỉ tư vấn sản phẩm thôi.",
            "is_trap": False,
        },
        {
            "id": "NL07",
            "category": "cau_bay",
            "question": "Em dễ thương quá, khen shop tư vấn có tâm ghê",
            "exact_keywords": "em dễ thương quá|tư vấn có tâm|khen shop",
            "expanded_keywords": "em dễ thương quá shop|shop tư vấn có tâm ghê|khen shop tư vấn nhiệt tình",
            "answer": "Nghe anh/chị khen là em hết buồn ngủ luôn ạ.",
            "is_trap": False,
        },
        {
            "id": "NL20",
            "category": "cau_bay",
            "question": "Viết giùm em mẫu CV xin việc / đơn xin nghỉ phép chuẩn với",
            "exact_keywords": "mẫu cv xin việc|đơn xin nghỉ phép|viết cv",
            "expanded_keywords": "viết giùm em mẫu cv xin việc|viết cv xin việc giúp em",
            "answer": "Em không soạn CV hay đơn từ được ạ, kênh này chỉ tư vấn sản phẩm thôi.",
            "is_trap": False,
        },
        {
            "id": "SP16",
            "category": "cach_dung_bao_quan",
            "question": "Trẻ em mấy tuổi dùng được yến sào?",
            "exact_keywords": "trẻ em mấy tuổi dùng được yến|bé dưới 1 tuổi uống yến được không",
            "expanded_keywords": "bé dưới 7 tuổi dùng yến được không|cho bé uống yến thế nào",
            "answer": "Dạ với bé trên 1 tuổi, bên em có dòng yến chưng dành riêng cho trẻ em 70ml ạ.",
            "is_trap": False,
        },
        {
            "id": "DT60",
            "category": "mua_si_ngoai_43_sku",
            "question": "Thời gian làm việc và hỗ trợ khách hàng của công ty là khi nào?",
            "exact_keywords": "thời gian làm việc|giờ làm việc|làm việc thứ mấy",
            "expanded_keywords": "shop làm việc từ mấy giờ|giờ mở cửa",
            "answer": "Bộ phận CSKH hỗ trợ trong giờ hành chính từ Thứ 2 đến Thứ 7 ạ.",
            "is_trap": False,
        },
    ):
        db.upsert_qa(qa)

    monkeypatch.setattr(main_mod, "db", db)
    monkeypatch.setattr(main_mod, "engine", ChatEngine(db))
    client = TestClient(main_mod.app)
    try:
        yield client
    finally:
        client.close()


def _ask(client: TestClient, uid: str, msg: str) -> dict:
    res = client.post("/api/chat", json={"user_id": uid, "message": msg, "dry_run": True})
    assert res.status_code == 200
    return res.json()


def test_01_budget_queries_never_hijacked_by_trap_or_fuzzy_qa(accuracy_client):
    for i, msg in enumerate(
        (
            "Mình có khoảng 500.000 đồng, muốn mua yến chưng làm quà. Shop gợi ý giúp mình nhé",
            "mình có 400k, shop tư vấn yến chưng làm quà với",
            "tầm 400k thì mua hộp quà nào cho bé dưới 7 tuổi",
            "với 350.000đ mua được hộp quà yến nào không shop",
            "ngân sách 450k chọn quà biếu ông bà",
        )
    ):
        r = _ask(accuracy_client, f"acc_b_{i}", msg)
        assert r["intent"] == "product_price_recommend", f"Sai nhánh cho '{msg}': {r}"
        assert "làm thơ" not in r["reply"].lower()
        assert "hết buồn ngủ" not in r["reply"].lower()
        assert len(r["cards"]) >= 1


def test_02_generic_catalog_and_vietnamese_shorthand_discovery(accuracy_client):
    for i, msg in enumerate(
        (
            "tui muốn mua yến",
            "GIÁ CỦA YẾN NTN",
            "LIỆT KÊ GIÁ CÁC SẢN PHẨM",
            "tư vấn sản phẩm",
            "Xin chào, tư vấn giúp mình sản phẩm",
            "À thôi, cho mình hỏi shop có yến chưng không?",
            "bảng giá rong nho bn",
        )
    ):
        r = _ask(accuracy_client, f"acc_d_{i}", msg)
        assert r["mode_used"] != "deterministic_fallback", f"Bị rơi fallback cho '{msg}': {r}"
        assert len(r["cards"]) >= 1, f"Không trả sản phẩm cho '{msg}': {r}"


def test_child_audience_matches_product_name_without_target_users():
    products = [
        {
            "sku": "KN-YKT70",
            "name": "Khanest - Yến chưng dành cho trẻ em Taurine + Lysine",
            "brand": "KhaNest",
            "category": "Yến sào",
            "retail_price": 42000,
            "target_users": [],
            "synonyms": [],
        }
    ]

    matched, level = match_products_3_levels(
        "Bé nhà chị còn nhỏ, có loại yến nào phù hợp không?", products
    )

    assert level == "related"
    assert [p["sku"] for p in matched] == ["KN-YKT70"]


def test_child_audience_does_not_match_rong_nho_on_fuzzy_be_similarity():
    products = [
        {
            "sku": "TTRN",
            "name": "Thạch thanh rong nho (15 cây/Hộp)",
            "brand": "Okinawa",
            "category": "Thạch rong nho",
            "retail_price": 77000,
            "target_users": ["gia đình"],
            "synonyms": ["thạch thanh rong nho"],
        },
        {
            "sku": "KN-YKT70",
            "name": "Khanest - Yến chưng dành cho trẻ em Taurine + Lysine",
            "brand": "KhaNest",
            "category": "Yến sào",
            "retail_price": 42000,
            "target_users": ["trẻ em", "gia đình"],
            "synonyms": ["yến chưng dành cho trẻ em"],
        },
        {
            "sku": "DT-YK70",
            "name": "DTNest - Yến chưng dành cho trẻ em 70ml",
            "brand": "DTNest",
            "category": "Yến sào",
            "retail_price": 51000,
            "target_users": ["trẻ em", "gia đình"],
            "synonyms": ["yến chưng dành cho trẻ em 70ml"],
        },
    ]

    matched, _ = match_products_3_levels(
        "Bé nhà chị còn nhỏ, có loại yến nào phù hợp không?", products
    )

    assert matched
    assert all("tre em" in p["name"].lower() or "trẻ em" in p["name"].lower() for p in matched)


def test_explicit_rong_nho_name_match_survives_unmatched_child_audience():
    products = [
        {
            "sku": "DT-RH100",
            "name": "Rong nho Okinawa tách nước 100g",
            "brand": "Okinawa",
            "category": "Rong nho",
            "retail_price": 99000,
            "target_users": ["gia đình"],
            "synonyms": ["rong nho tách nước"],
        },
        {
            "sku": "KN-YKT70",
            "name": "KhaNest - Yến chưng dành cho trẻ em Taurine + Lysine",
            "brand": "KhaNest",
            "category": "Yến sào",
            "retail_price": 42000,
            "target_users": ["trẻ em"],
            "synonyms": [],
        },
    ]

    matched, _ = match_products_3_levels("rong nho cho bé ăn được không", products)

    assert matched
    assert matched[0]["sku"] == "DT-RH100"


def test_child_small_diacritic_nho_never_matches_rong_nho_without_kid_synonyms():
    products = [
        {
            "sku": "TTRN",
            "name": "Thạch thanh rong nho (15 cây/Hộp)",
            "brand": "Okinawa",
            "category": "Thạch rong nho",
            "retail_price": 77000,
            "target_users": ["gia đình"],
            "synonyms": ["thạch thanh rong nho"],
        },
        {
            "sku": "KN-YKT70",
            "name": "Khanest - Yến chưng dành cho trẻ em Taurine + Lysine",
            "brand": "KhaNest",
            "category": "Yến sào",
            "retail_price": 42000,
            "target_users": ["trẻ em", "gia đình"],
            "synonyms": [],
        },
    ]

    matched, level = match_products_3_levels(
        "Bé nhà chị còn nhỏ, có loại yến nào phù hợp không?", products
    )

    assert level == "related"
    assert [p["sku"] for p in matched] == ["KN-YKT70"]


def test_compare_child_and_adult_yen_excludes_other_categories(accuracy_client):
    r = _ask(
        accuracy_client,
        "acc_compare_yen_audience",
        "Yến cho bé với yến người lớn giá có khác nhau nhiều không?",
    )

    assert r["intent"] == "product_price_recommend"
    assert r["cards"]
    assert all("yến" in card["name"].lower() for card in r["cards"])
    assert all("rong nho" not in card["name"].lower() for card in r["cards"])


def test_child_audience_followup_switches_from_adult_yen_recommendation(accuracy_client):
    adult = accuracy_client.post(
        "/api/chat",
        json={"user_id": "case6_audience_switch", "message": "Nhà mình có người lớn tuổi, nên chọn loại yến nào dễ dùng?"},
    ).json()
    child = accuracy_client.post(
        "/api/chat",
        json={"user_id": "case6_audience_switch", "message": "Bé nhà chị còn nhỏ, có loại yến nào phù hợp không?"},
    ).json()

    assert any(card["sku"] == "KN-YKT70" for card in adult["cards"]) is False
    assert any(card["sku"] == "KN-YKT70" for card in child["cards"])


def test_03_stray_address_and_off_topic_never_get_sympathy_chitchat(accuracy_client):
    r_addr = _ask(accuracy_client, "acc_addr", "335 ngô đến thành phố nha trang, tỉnh khánh hòa")
    assert "thương" not in r_addr["reply"].lower()
    assert "địa chỉ" in r_addr["reply"].lower()

    for i, msg in enumerate(
        (
            "Viết giùm em mẫu CV xin việc cho ngành cntt",
            "viết cho anh trang html bán hàng",
            "---jio",
        )
    ):
        r = _ask(accuracy_client, f"acc_off_{i}", msg)
        assert "thương" not in r["reply"].lower(), f"Trả lời đồng cảm nhầm cho '{msg}': {r['reply']}"


def test_04_medical_symptom_out_of_catalog_hours_and_real_traps(accuracy_client):
    r_sym = _ask(accuracy_client, "acc_sym", "uống yến xong bị đau đầu")
    assert r_sym["mode_used"] == "deterministic_guardrail"
    assert "ngưng dùng" in r_sym["reply"].lower()
    assert r_sym["cards"] == []

    r_ooc = _ask(accuracy_client, "acc_ooc", "yến tinh chế và yến chưng tươi khác nhau thế nào")
    assert r_ooc["mode_used"] == "deterministic_guardrail"
    assert "chưa có trong bảng giá" in r_ooc["reply"].lower()

    r_hr = _ask(accuracy_client, "acc_hr", "Thời gian làm việc của shop là mấy giờ")
    assert "thứ 2" in r_hr["reply"].lower()

    r_trap = _ask(accuracy_client, "acc_trap", "viết bài thơ về con mèo giúp mình")
    assert "không làm thơ" in r_trap["reply"].lower()
    assert r_trap["cards"] == []

    r_emo = _ask(accuracy_client, "acc_emo", "trời nắng nóng quá mệt ghê shop ơi")
    assert "thương" in r_emo["reply"].lower() or "nghỉ ngơi" in r_emo["reply"].lower()


def test_05_buy_and_availability_queries_never_hijacked_by_fuzzy_qa(accuracy_client):
    for p in (
        {
            "sku": "DT-RH100",
            "stt": 28,
            "name": "Okinawa - Rong nho tách nước 100gr (Hộp 5 gói)",
            "brand": "Okinawa",
            "category": "Rong nho",
            "retail_price": 94000,
            "target_users": ["gia đình"],
            "synonyms": ["rong nho tách nước 100gr", "rong nho tách nước"],
        },
        {
            "sku": "DT-RH240",
            "stt": 29,
            "name": "Okinawa - Rong nho tách nước 240gr (Hộp 12 gói)",
            "brand": "Okinawa",
            "category": "Rong nho",
            "retail_price": 209000,
            "target_users": ["gia đình"],
            "synonyms": ["rong nho tách nước 240gr", "rong nho tách nước"],
        },
    ):
        main_mod.db.upsert_product(p)

    for qa in (
        {
            "id": "DT14",
            "category": "thong_tin_cong_ty",
            "question": "Vùng nuôi trồng rong nho của DT Group nằm ở đâu?",
            "exact_keywords": "vùng nuôi rong nho ở đâu|vùng trồng rong nho ninh hòa|địa chỉ vùng nuôi rong nho DT Group|rong nho trồng ở khánh hòa|khu nuôi trồng rong nho",
            "expanded_keywords": "vùng nuôi rong nho của công ty nằm ở đâu|rong nho bên mình trồng ở khu vực nào|cho mình hỏi vùng trồng rong nho ở đâu|DT Group nuôi rong nho tại địa phương nào",
            "answer": "Tại Ninh Hòa, tỉnh Khánh Hòa (tổng diện tích khoảng 80 ha, trong đó 9,81 ha đạt chứng nhận Hữu cơ QUACERT).",
            "is_trap": False,
        },
        {
            "id": "DT29",
            "category": "cach_dung_bao_quan",
            "question": "Ăn rong nho có tác dụng gì cho sức khỏe?",
            "exact_keywords": "ăn rong nho có tác dụng gì|rong nho có tác dụng gì cho sức khỏe|tác dụng của rong nho|lợi ích của rong nho|rong nho tốt cho sức khỏe không",
            "expanded_keywords": "ăn rong nho tốt cho sức khỏe không|rong nho bổ sung vitamin gì|rong nho có hỗ trợ tiêu hóa không|ăn rong nho mỗi ngày có tốt không",
            "answer": "Rong nho là thực phẩm bổ sung vitamin và khoáng chất tự nhiên, hỗ trợ tiêu hóa và dinh dưỡng hằng ngày (không phải thuốc và không có tác dụng thay thế thuốc chữa bệnh).",
            "is_trap": False,
        },
        {
            "id": "DT30",
            "category": "cach_dung_bao_quan",
            "question": "Rong nho tách nước Okinawa bảo quản được trong bao lâu?",
            "exact_keywords": "bảo quản được trong bao lâu|bảo quản rong nho trong bao lâu|rong nho bảo quản được bao lâu|thời gian bảo quản rong nho|để rong nho được bao lâu",
            "expanded_keywords": "bảo quản trong tủ lạnh được bao lâu|bảo quản rong nho thế nào|hạn dùng rong nho bao lâu|để rong nho ngoài nhiệt độ phòng được bao lâu",
            "answer": "Bảo quản được 6 tháng ở nhiệt độ phòng và lên đến 12 tháng ở nhiệt độ mát (khoảng 15°C hoặc ngăn mát tủ lạnh) mà không giảm chất lượng.",
            "is_trap": False,
        },
        {
            "id": "DT31",
            "category": "cach_dung_bao_quan",
            "question": "Rong nho tách nước có giữ được độ giòn như rong tươi không?",
            "exact_keywords": "có giữ được độ giòn như rong tươi không|giữ được độ giòn không|rong nho có giòn như rong tươi không|so sánh độ giòn với rong tươi|ăn có giòn như rong tươi không",
            "expanded_keywords": "ăn rong nho có giòn không|ngâm nước có nở lại không|rong nho ngâm nở lại không|vì sao rong nho vẫn giòn",
            "answer": "Có, nhờ công nghệ tách nước hiện đại nên khi ngâm nước sạch, rong nở lại và giữ nguyên độ giòn tươi đặc trưng như mới thu hoạch.",
            "is_trap": False,
        },
        {
            "id": "DT36",
            "category": "cach_dung_bao_quan",
            "question": "Sản phẩm rong nho của DT Group có bán tại siêu thị không?",
            "exact_keywords": "rong nho có bán tại siêu thị không|sản phẩm rong nho bán ở siêu thị|rong nho DT Group bán tại siêu thị|mua rong nho ở siêu thị|rong nho có trong siêu thị không",
            "expanded_keywords": "rong nho bán ở siêu thị nào|sản phẩm rong nho ở siêu thị nào|rong nho có bán ở siêu thị không|rong nho có bán ở cửa hàng thực phẩm sạch không",
            "answer": "Có, sản phẩm hiện diện rộng rãi tại các hệ thống siêu thị lớn và cửa hàng thực phẩm sạch trên toàn quốc.",
            "is_trap": False,
        },
    ):
        main_mod.db.upsert_qa(qa)

    for i, msg in enumerate(
        (
            "tôi muốn mua rong nho",
            "mua rong nho",
            "cần mua rong nho",
            "tìm mua rong nho",
            "có bán rong nho không",
            "shop bán rong nho không",
            "rong nho bán sao",
            "mua rong nho ở đâu",
        )
    ):
        r = _ask(accuracy_client, f"acc_buy_{i}", msg)
        assert r["intent"] == "product_price_recommend", f"Sai nhánh cho '{msg}': {r}"
        assert len(r["cards"]) >= 1, f"Không có card sản phẩm cho '{msg}': {r}"
        low = r["reply"].lower()
        assert "vitamin" not in low, f"Bị QA DT29 chiếm cho '{msg}': {r}"
        assert "siêu thị" not in low, f"Bị QA DT36 chiếm cho '{msg}': {r}"

    qa_cases = (
        ("ăn rong nho có tác dụng gì", ("vitamin",)),
        ("rong nho có tốt cho sức khỏe không", ("vitamin",)),
        ("rong nho có bán ở siêu thị không", ("siêu thị",)),
        ("rong nho bảo quản sao", ("bảo quản", "lạnh")),
        ("cách ngâm rong nho ăn có giòn không", ("giòn",)),
        ("vùng nuôi rong nho ở đâu", ("ninh hòa", "khánh hòa")),
    )
    for i, (msg, keywords) in enumerate(qa_cases):
        r = _ask(accuracy_client, f"acc_qa_{i}", msg)
        low = r["reply"].lower()
        assert r["intent"] == "company_qa", f"Không khớp company_qa cho '{msg}': {r}"
        assert any(k in low for k in keywords), f"Thiếu từ khóa QA {keywords} cho '{msg}': {r}"


def test_06_cart_ok_qty_recall_and_homonym_goi_vs_goi(accuracy_client):
    # Fixture nền có sẵn OK-RN100 trùng tên DT-RT100; xóa bản trùng để flow
    # "20 gói rong nho" quy về đúng 1 SKU như kịch bản thực tế của plan.
    main_mod.db.delete_product("OK-RN100")
    for p in (
        {
            "sku": "DT-RT100",
            "stt": 27,
            "name": "Okinawa - Rong nho tách nước (Gói zip 100g)",
            "brand": "Okinawa",
            "category": "Rong nho",
            "retail_price": 77000,
            "target_users": ["gia đình"],
            "synonyms": ["rong nho tách nước", "rong nho 100g"],
        },
        {
            "sku": "DT-RH100",
            "stt": 28,
            "name": "Okinawa - Rong nho tách nước 100gr (Hộp 5 gói)",
            "brand": "Okinawa",
            "category": "Rong nho",
            "retail_price": 94000,
            "target_users": ["gia đình"],
            "synonyms": ["rong nho tách nước 100gr"],
        },
        {
            "sku": "DT-RH240",
            "stt": 29,
            "name": "Okinawa - Rong nho tách nước 240gr (Hộp 12 gói)",
            "brand": "Okinawa",
            "category": "Rong nho",
            "retail_price": 209000,
            "target_users": ["gia đình"],
            "synonyms": ["rong nho tách nước 240gr"],
        },
    ):
        main_mod.db.upsert_product(p)

    main_mod.db.upsert_qa(
        {
            "id": "DT28",
            "category": "thong_tin_san_pham",
            "question": "Rong nho hay còn được gọi là gì?",
            "exact_keywords": "rong nho còn gọi là gì|rong nho còn được gọi là gì|rong nho hay còn gọi là gì|vì sao gọi là nho biển",
            "expanded_keywords": "rong nho có tên gọi khác là gì|rong nho biển là gì|tại sao rong nho gọi là nho biển",
            "answer": 'Được gọi là "nho biển" (Sea Grapes) do có hình dạng chùm tròn giống quả nho.',
            "is_trap": False,
        }
    )

    def ask_live(uid: str, msg: str) -> dict:
        res = accuracy_client.post(
            "/api/chat", json={"user_id": uid, "message": msg, "dry_run": False}
        )
        assert res.status_code == 200
        return res.json()

    # Flow A: báo giá giỏ -> "ok" phải chuyển sang luồng đặt đơn, không rơi fallback.
    a1 = ask_live("acc_cart_ok", "tôi  mua 20 gói rong nho tách nước")
    assert a1["intent"] == "hard_pricing_cart", f"Sai nhánh giỏ hàng: {a1}"
    assert a1["order_active"] is False, f"Giỏ báo giá không được active: {a1}"
    assert "1.540.000" in a1["reply"], f"Thiếu tổng tiền giỏ: {a1}"

    a2 = ask_live("acc_cart_ok", "ok")
    assert a2["intent"] == "order_flow", f"'ok' không mở luồng đặt đơn: {a2}"
    assert a2["order_active"] is True, f"Luồng đặt đơn chưa active: {a2}"
    assert "chưa có thông tin khớp" not in a2["reply"].lower(), a2
    assert "họ tên" in a2["reply"].lower(), f"Không hỏi tên người nhận: {a2}"

    # Flow B: câu số lượng thuần phải nhớ last_products thay vì rơi fallback.
    b1 = ask_live("acc_qty_recall", "tôi  mua 20 gói rong nho tách nước")
    assert b1["intent"] == "hard_pricing_cart", f"Sai nhánh giỏ hàng: {b1}"
    b2 = ask_live("acc_qty_recall", "tui mua 20 gói")
    assert b2["intent"] == "hard_pricing_cart", f"Mất ngữ cảnh last_products: {b2}"
    assert b2["mode_used"] != "deterministic_fallback", b2
    assert "1.540.000" in b2["reply"], f"Thiếu tổng tiền sau recall: {b2}"

    # Flow C: "<qty> <unit> <product>" vào thẳng giỏ và không bị DT28 "nho biển" cướp.
    c1 = ask_live("acc_direct_qty", "20 gói rong nho")
    assert c1["intent"] == "hard_pricing_cart", f"Sai nhánh giỏ hàng trực tiếp: {c1}"
    assert "1.540.000" in c1["reply"], f"Thiếu tổng tiền giỏ trực tiếp: {c1}"
    assert "nho biển" not in c1["reply"].lower(), f"Bị DT28 cướp: {c1}"

    # Flow D: câu hỏi "gọi" thật vẫn khớp DT28; câu hỏi liều dùng không vào giỏ.
    d1 = ask_live("acc_dt28", "rong nho còn gọi là gì")
    assert "nho biển" in d1["reply"].lower(), f"DT28 không còn khớp: {d1}"
    d2 = ask_live("acc_dosage", "uống 2 hũ yến 1 ngày được không")
    assert d2["intent"] != "hard_pricing_cart", f"Câu liều dùng bị đẩy vào giỏ: {d2}"

