"""Bộ sinh kịch bản đột biến (Combinatorial Fault-Mutation Suite) phòng vệ 6 họ lỗi tương lai.

Suy từ sự cố thực tế:
  Bot: '- 500\u202fg  + 66.000đ' -> Khách: '- 500\u202fg  + 66.000đ là sao em nhỉ là gì vậy em' -> Bot fallback -> Khách: '?' -> Bot lặp fallback.
Mở rộng quét tự động trên 6 họ lỗi (F1–F6) để phát hiện sớm mọi tái phát trong tương lai.
"""

from __future__ import annotations

import asyncio

import httpx
import pytest

import app.config as cfg
from app.llm_client import build_upbase_question, generate_llm_reply, strip_markdown, verify_llm_output
from app.pricing import normalize_text
from tests.test_end_to_end import isolated_env  # noqa: F401


def _seed_mutation_catalog(db):
    """Nạp đại diện các dòng sản phẩm dễ đụng lỗi đơn vị, dấu '+', và nhiều quy cách."""
    db.upsert_products(
        [
            {
                "sku": "TTRN",
                "stt": 1,
                "name": "Thạch thanh rong nho (15 cây/Hộp)",
                "brand": "Okinawa",
                "category": "Thạch rong nho",
                "retail_price": 77000,
                "synonyms": ["thạch thanh rong nho 15 cây", "thạch thanh rong nho"],
            },
            {
                "sku": "TTRN500",
                "stt": 2,
                "name": "Thạch thanh rong nho 500gr",
                "brand": "Okinawa",
                "category": "Thạch rong nho",
                "retail_price": 66000,
                "synonyms": ["thạch thanh rong nho 500g", "thạch thanh rong nho"],
            },
            {
                "sku": "TTRN1000",
                "stt": 3,
                "name": "Thạch thanh rong nho 1000gr",
                "brand": "Okinawa",
                "category": "Thạch rong nho",
                "retail_price": 132000,
                "synonyms": ["thạch thanh rong nho 1kg", "thạch thanh rong nho"],
            },
            {
                "sku": "KN-YKT70",
                "stt": 4,
                "name": "Khanest - Yến chưng dành cho trẻ em Taurine + Lysine",
                "brand": "KhaNest",
                "category": "Yến sào",
                "retail_price": 42000,
                "synonyms": ["yến chưng trẻ em 70ml"],
            },
            {
                "sku": "DT-RH240",
                "stt": 5,
                "name": "Okinawa - Rong nho tách nước 240gr (Hộp 12 gói)",
                "brand": "Okinawa",
                "category": "Rong nho",
                "retail_price": 209000,
                "synonyms": ["rong nho 240g"],
            },
            {
                "sku": "DT-YT800",
                "stt": 6,
                "name": "DTNest - Yến tươi thố 800g",
                "brand": "DTNest",
                "category": "Yến sào",
                "retail_price": 1320000,
                "synonyms": ["yến tươi 800g"],
            },
        ]
    )


# ---------------------------------------------------------------------------
# F1: Họ lỗi LLM Format & Unicode Corruption
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "bad_candidate,expected_reason",
    [
        (
            "Dạ có 3 mẫu thạch thanh rong nho:\n- 15 cây/Hộp  + 77.000đ\n- 500\u202fg  + 66.000đ\n- 1000\u202fg  + 132.000đ",
            "bad_price_separator",
        ),
        (
            "Dạ các mẫu hiện có:\n- Thạch thanh rong nho 500gr + 66.000đ\n- Thạch thanh rong nho 1000gr + 132.000đ",
            "bad_price_separator",
        ),
        (
            "Dạ 3 mẫu thạch thanh rong nho ạ:\n- 15 cây/Hộp: 77.000đ\n- 500 g: 66.000đ\n- 1000 g: 132.000đ",
            "truncated_product_label",
        ),
        (
            "Dạ bên em có:\n- 70 ml: 42.000đ\n- 800 g: 1.320.000đ",
            "truncated_product_label",
        ),
    ],
)
def test_f1_llm_format_corruption_mutations_blocked(bad_candidate, expected_reason):
    allowed = (
        "Thạch thanh rong nho (15 cây/Hộp): 77.000đ | "
        "Thạch thanh rong nho 500gr: 66.000đ | "
        "Thạch thanh rong nho 1000gr: 132.000đ | "
        "Yến chưng trẻ em 70ml: 42.000đ | "
        "Yến tươi thố 800g: 1.320.000đ"
    )
    cleaned = strip_markdown(bad_candidate)
    assert "\u202f" not in cleaned and "\u00a0" not in cleaned and "\u200b" not in cleaned
    ok, reason = verify_llm_output(cleaned, allowed)
    assert ok is False, f"Verifier phải chặn format hỏng: {cleaned!r}"
    assert reason == expected_reason


def test_f1_valid_formats_and_plus_in_product_name_still_pass():
    allowed = (
        "Khanest - Yến chưng dành cho trẻ em Taurine + Lysine: 42.000đ\n"
        "Thạch thanh rong nho 500gr: 66.000đ\n"
        "Thạch thanh rong nho 1000gr: 132.000đ"
    )
    good_replies = [
        "Dạ em gửi anh các mẫu ạ:\n- Khanest - Yến chưng dành cho trẻ em Taurine + Lysine: 42.000đ\n- Thạch thanh rong nho 500gr: 66.000đ",
        "Dạ có 2 mẫu thạch thanh rong nho:\n- Thạch thanh rong nho 500gr: 66.000đ\n- Thạch thanh rong nho 1000gr: 132.000đ",
    ]
    for rep in good_replies:
        ok, reason = verify_llm_output(strip_markdown(rep), allowed)
        assert ok is True, f"Không được chặn nhầm output chuẩn: {reason}"

    # Unicode whitespace ẩn bị làm sạch thành dấu cách thường
    assert strip_markdown("500\u202fg\u00a0\u200b  +  66.000đ") == "500 g + 66.000đ"
    # Upbase prompt cũng không còn chỉ dẫn gây hiểu nhầm "(chi tiết kèm thụt '  + ')"
    q_up = build_upbase_question("thạch thanh", allowed, "Dạ 66.000đ")
    assert "không dùng '+'" in q_up and "chi tiết kèm thụt" not in q_up


# ---------------------------------------------------------------------------
# F2: Họ lỗi Chuẩn Hóa Đơn Vị & Ký Tự Ẩn
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "raw_variant,expected_token",
    [
        ("500 g", "500g"),
        ("500\u202fg", "500g"),
        ("500\u00a0gr", "500g"),
        ("1000 g", "1000g"),
        ("1 kg", "1000g"),
        ("1kg", "1000g"),
        ("70 ml", "70ml"),
        ("240 g", "240g"),
        ("800 g", "800g"),
    ],
)
def test_f2_unit_and_unicode_space_normalization_mutations(raw_variant, expected_token):
    assert expected_token in normalize_text(f"mẫu {raw_variant} giá bao nhiêu")


# ---------------------------------------------------------------------------
# F3 & F5: Họ lỗi Follow-up 4 Chiều & Copy-Paste Chứa Dấu '+'
# ---------------------------------------------------------------------------
def test_f3_f5_multi_turn_followup_4_dimensions_and_plus_copy_paste(isolated_env):
    client, db, eng = isolated_env
    _seed_mutation_catalog(db)
    client.put("/api/context/identity", json={"brand_name": "DT Food", "hotline": "0833 83 11 83"})
    client.put(
        "/api/promotions",
        json={
            "allow_stacking": False,
            "sku_promos": [
                {
                    "id": "thach_4_1",
                    "title": "Thạch thanh rong nho — Mua 4 tặng 1 cùng mã",
                    "enabled": True,
                    "skus": ["TTRN", "TTRN500", "TTRN1000"],
                    "buy_qty": 4,
                    "free_qty": 1,
                    "gift_type": "same_sku",
                }
            ],
        },
    )

    def _run_after_list(uid: str, followup_msg: str) -> dict:
        r1 = asyncio.run(eng.chat(uid, "Thạch thanh rong nho có mấy loại"))
        assert len(r1["cards"]) == 3
        return asyncio.run(eng.chat(uid, followup_msg))

    # 1. Tái hiện nguyên văn lỗi thật (copy-paste có \u202f + dấu '+' + 'là sao em nhỉ là gì vậy em')
    r_real = _run_after_list("u_f3_real", "- 500\u202fg  + 66.000đ là sao em nhỉ là gì vậy em")
    assert r_real["mode_used"] != "deterministic_fallback", r_real
    assert r_real["intent"] != "hard_pricing_cart", "Dấu '+' trong copy-paste giải thích không được nhảy sang tính giỏ"
    assert "500gr" in r_real["reply"] and "66.000đ" in r_real["reply"]
    assert "Mua 4 tặng 1" in r_real["reply"]

    # 2. Chiều 2: Gọi theo giá ('cái 132k là loại nào em')
    r_price = _run_after_list("u_f3_price", "cái 132k là loại nào em")
    assert r_price["mode_used"] != "deterministic_fallback"
    assert "1000gr" in r_price["reply"] and "132.000đ" in r_price["reply"]

    # 3. Chiều 3: Quy đổi '1 kg' -> khớp TTRN1000 (1000gr)
    r_kg = _run_after_list("u_f3_kg", "loại 1 kg giá sao em")
    assert r_kg["mode_used"] != "deterministic_fallback"
    assert "1000gr" in r_kg["reply"] and "132.000đ" in r_kg["reply"]

    # 4. Chiều 1: Gọi theo thứ tự (mẫu thứ 2 / cái đầu tiên / cái cuối)
    r_ord1 = _run_after_list("u_f3_o1", "cái đầu tiên giá sao em")
    assert "77.000đ" in r_ord1["reply"]

    r_ord2 = _run_after_list("u_f3_o2", "mẫu thứ 2 là gì vậy em")
    assert "500gr" in r_ord2["reply"] and "66.000đ" in r_ord2["reply"]

    r_ord_last = _run_after_list("u_f3_o3", "cái cuối là loại nào em")
    assert "1000gr" in r_ord_last["reply"] and "132.000đ" in r_ord_last["reply"]


# ---------------------------------------------------------------------------
# F4: Họ lỗi Bối Rối ('?', 'ủa') & Chống Vòng Lặp Fallback
# ---------------------------------------------------------------------------
def test_f4_confusion_signals_recover_context_and_break_fallback_loop(isolated_env):
    client, db, eng = isolated_env
    _seed_mutation_catalog(db)
    client.put("/api/context/identity", json={"brand_name": "DT Food", "hotline": "0833 83 11 83"})

    # Ca A: Đang có last_products, khách nhắn '?' / 'ủa' / 'không hiểu' -> giải thích rõ lại các mẫu vừa gửi
    for i, msg in enumerate(("?", "???", "ủa", "không hiểu")):
        uid = f"u_conf_{i}"
        asyncio.run(eng.chat(uid, "Thạch thanh rong nho có mấy loại"))
        r = asyncio.run(eng.chat(uid, msg))
        assert r["mode_used"] != "deterministic_fallback", f"Không được rơi fallback cho '{msg}' khi đã có last_products"
        assert "Thạch thanh rong nho 500gr" in r["reply"]
        assert "66.000đ" in r["reply"]

    # Ca B: Không có last_products, 2 lượt liên tiếp vô nghĩa / '?' -> không lặp nguyên văn câu cũ và KHÔNG spam ticket
    uid_loop = "u_no_loop"
    r1 = asyncio.run(eng.chat(uid_loop, "blabla không khớp gì hết"))
    r2 = asyncio.run(eng.chat(uid_loop, "?"))
    assert r1["mode_used"] == "deterministic_fallback"
    assert r2["mode_used"] == "deterministic_fallback"
    assert r1["reply"] != r2["reply"], "Lượt 2 phải đổi cách trả lời, cấm lặp nguyên văn câu fallback cũ"
    assert "xin lỗi" in r2["reply"].lower()
    assert db.list_support_tickets() == [], "Không được tự tạo ticket rác khi fallback lặp"


# ---------------------------------------------------------------------------
# F6: Tích Hợp End-to-End — Live LLM trả đúng chuỗi lỗi thật -> tự hồi phục về draft sạch
# ---------------------------------------------------------------------------
def test_f6_live_llm_bad_format_auto_recovers_to_clean_draft(isolated_env, monkeypatch):
    client, db, _ = isolated_env
    _seed_mutation_catalog(db)
    monkeypatch.setattr(cfg.settings, "llm_mode", "live")
    monkeypatch.setattr(cfg.settings, "llm_primary_provider", "openai")
    monkeypatch.setattr(cfg.settings, "llm_base_url", "http://mock-4b.local/v1")
    monkeypatch.setattr(cfg.settings, "llm_api_key", "mock-key")
    monkeypatch.setattr(cfg.settings, "llm_model", "mock-4b")
    monkeypatch.setattr(cfg.settings, "llm_fallback_enabled", False)

    corrupted_llm_reply = (
        "Dạ em xin giới thiệu ba mẫu thạch thanh rong nho hiện có ạ:\n\n"
        "- 15 cây/Hộp  + 77.000đ\n"
        "- 500\u202fg  + 66.000đ\n"
        "- 1000\u202fg  + 132.000đ\n\n"
        "Anh muốn mua mẫu nào ạ?"
    )

    async def fake_post(self, url, headers=None, json=None):
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": corrupted_llm_reply}}]},
            request=httpx.Request("POST", url),
        )

    monkeypatch.setattr(httpx.AsyncClient, "post", fake_post)

    res = client.post(
        "/api/chat",
        json={"user_id": "u_f6", "message": "Tư vấn giúp anh các loại thạch thanh rong nho"},
    ).json()
    assert res["mode_used"] == "verified_fallback", "Verifier phải chặn output LLM hỏng '+ 66.000đ' và cứu về draft chuẩn"
    assert "+ 66.000đ" not in res["reply"]
    assert "\u202f" not in res["reply"]
    assert "Thạch thanh rong nho 500gr: 66.000đ" in res["reply"]
    assert "Thạch thanh rong nho 1000gr: 132.000đ" in res["reply"]


def test_f7_gmail_mail_aliases_and_privacy_whose_email(isolated_env):
    client, _, eng = isolated_env
    client.put(
        "/api/context/company",
        json={
            "ten_phap_nhan": "Công ty Cổ phần DT Food",
            "lien_he": {"hotline": "0833 83 11 83", "email": "info@dtvietnam.com"},
        },
    )

    r_whose = asyncio.run(eng.chat("u_gm1", "em hiện đang có gmail của ai ?", dry_run=True))
    assert r_whose["intent"] == "company_profile"
    assert "info@dtvietnam.com" in r_whose["reply"]
    assert "cá nhân" in r_whose["reply"].lower()

    for q in ("cho xin gmail công ty", "mail liên hệ là gì", "thư điện tử của shop"):
        r = asyncio.run(eng.chat("u_gm2", q, dry_run=True))
        assert r["intent"] == "company_profile", f"Trượt câu '{q}': {r}"
        assert "info@dtvietnam.com" in r["reply"]


def test_f8_retry_last_user_question_replays_previous_turn(isolated_env):
    client, _, eng = isolated_env
    client.put(
        "/api/context/company",
        json={
            "ten_phap_nhan": "Công ty Cổ phần DT Food",
            "lien_he": {"hotline": "0833 83 11 83", "email": "info@dtvietnam.com"},
        },
    )

    r1 = asyncio.run(eng.chat("u_retry1", "em hiện đang có gmail của ai ?", dry_run=False))
    assert r1["intent"] == "company_profile"
    assert "info@dtvietnam.com" in r1["reply"]

    # Gửi tin bối rối xen giữa rồi mới nhắn 'trả lời lại nhé e' -> phải bỏ qua '?' và rep câu hỏi gốc.
    asyncio.run(eng.chat("u_retry1", "?", dry_run=False))
    r2 = asyncio.run(eng.chat("u_retry1", "trả lời lại nhé e", dry_run=False))
    assert r2["intent"] == "company_profile"
    assert "info@dtvietnam.com" in r2["reply"]

    # Gọi lần nữa liên tiếp vẫn không bị lặp chính 'trả lời lại nhé e'.
    r3 = asyncio.run(eng.chat("u_retry1", "xem lại câu trên giúp anh", dry_run=False))
    assert r3["intent"] == "company_profile"
    assert "info@dtvietnam.com" in r3["reply"]

    # Đảm bảo câu xem ảnh không bị nhận nhầm thành lệnh trả lời lại.
    r_img = asyncio.run(eng.chat("u_retry1", "cho anh xem lại ảnh", dry_run=False))
    assert r_img["intent"] != "company_profile"
