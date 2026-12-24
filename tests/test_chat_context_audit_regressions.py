"""Regression tests cho 6 cụm lỗ hổng ngữ cảnh chat AI (Vòng 1–2 Subagent Audit)."""

from __future__ import annotations

import asyncio
import base64
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

import app.config as cfg
import app.database as db_mod
import app.engine as eng_mod
import app.llm_client as llm_client
import app.main as main_mod
from app.guardrails import compact_session_history
from app.order_flow import has_contact_payload, _looks_like_name
from app.pronoun import apply_pronoun, detect_pronoun_from_text, detect_proxy_order_signal


@pytest.fixture()
def ctx_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    db_path = tmp_path / "audit_ctx.db"
    test_db = db_mod.Database(db_path)
    test_db.upsert_product(
        {
            "sku": "DT-YDP70",
            "name": "DTNest - Yến chưng đường phèn 70ml",
            "category": "Yến sào",
            "retail_price": 50000,
            "wholesale_price": 40000,
            "unit": "hũ",
            "pack_spec": "70ml",
            "target_users": "Mọi đối tượng, người lớn tuổi",
            "sales_channel": "online",
        }
    )
    test_db.upsert_product(
        {
            "sku": "DT-YKD70",
            "name": "DTNest - Yến chưng không đường 70ml",
            "category": "Yến sào",
            "retail_price": 50000,
            "wholesale_price": 40000,
            "unit": "hũ",
            "pack_spec": "70ml",
            "target_users": "Người già, người tiểu đường",
            "sales_channel": "online",
        }
    )
    test_db.upsert_product(
        {
            "sku": "RN-100G",
            "name": "Okinawa - Rong nho tách nước (Gói zip 100g)",
            "category": "Rong nho",
            "retail_price": 77000,
            "wholesale_price": 60000,
            "unit": "gói",
            "pack_spec": "100g",
            "target_users": "Mọi đối tượng",
            "sales_channel": "online",
        }
    )
    test_engine = eng_mod.ChatEngine(test_db)
    monkeypatch.setattr(main_mod, "db", test_db)
    monkeypatch.setattr(main_mod, "engine", test_engine)
    monkeypatch.setattr(cfg.settings, "llm_mode", "offline")
    monkeypatch.setattr(cfg.settings, "admin_password", "")
    monkeypatch.setattr(cfg.settings, "chat_api_key", "")
    llm_client.clear_llm_cache()
    client = TestClient(main_mod.app)
    return client, test_db, test_engine


# =========================================================================
# CLUSTER 1: Output Verifier, Injection Sanitization & L2 Cache Coherence
# =========================================================================
def test_c1_verifier_blocks_comma_million_negated_promo_and_khong_duong_medical():
    src = "DTNest - Yến chưng không đường 70ml | Giá lẻ: 50.000đ"
    # G1: Giá bịa hàng triệu phân tách dấu phẩy
    ok1, _ = llm_client.verify_llm_output("Dạ Yến chưng không đường 70ml giá 9,999,999đ ạ.", src)
    assert not ok1

    # G2: "không đường" không được vô hiệu hóa bộ lọc chữa bệnh / freeship
    ok2, _ = llm_client.verify_llm_output("Dạ yến không đường giúp chữa bệnh tiểu đường rất tốt ạ.", src)
    assert not ok2
    ok3, _ = llm_client.verify_llm_output("Dạ yến không đường được freeship toàn quốc ạ.", src)
    assert not ok3

    # G4/X3: Nguồn ghi "chưa áp dụng freeship" không được cho phép LLM bịa "được freeship"
    ship_src = "Chính sách vận chuyển: phí ship theo đơn vị vận chuyển (chưa áp dụng freeship toàn quốc mặc định)."
    ok4, _ = llm_client.verify_llm_output("Dạ đơn của anh được freeship toàn quốc ạ!", ship_src)
    assert not ok4

    # G3/X4: Ngân sách nén không được dùng làm giá bán bịa ngoài cụm "ngân sách ..."
    budget_src = "Đã nén 6 tin cũ | Ngân sách: 10.000đ"
    ok5, _ = llm_client.verify_llm_output(
        "Dạ với ngân sách 10.000đ, Yến chưng 70ml giá 10.000đ ạ.",
        src,
        budget_source=budget_src,
    )
    assert not ok5

    # G9: "12 gói" không được phép hợp thức hóa "12 tuổi"
    ok6, _ = llm_client.verify_llm_output(
        "Dạ sản phẩm dùng cho bé từ 12 tuổi ạ.",
        "Rong nho hộp 12 gói | Giá lẻ: 209.000đ",
    )
    assert not ok6

    # G10: Giá hợp lệ phân tách dấu phẩy 50,000đ vẫn được chấp nhận
    ok7, _ = llm_client.verify_llm_output("Dạ Yến chưng không đường 70ml giá 50,000đ ạ.", src)
    assert ok7

    # Cycle-2 re-audit checks: tách mệnh đề qua dấu chấm, không nhầm "dùng"/"đúng" với "đừng", và số thập phân trộn
    ok8, _ = llm_client.verify_llm_output("Shop không có mẫu 100g. Hôm nay freeship toàn quốc!", src)
    assert not ok8
    ok9, _ = llm_client.verify_llm_output("Sản phẩm này dùng chữa bệnh rất tốt ạ.", src)
    assert not ok9
    ok10, _ = llm_client.verify_llm_output("Dạ Yến chưng giá chỉ 150,000.00đ ạ.", src)
    assert not ok10


def test_c1_region_rules_edit_clears_l2_cache(monkeypatch, tmp_path: Path):
    # K1/X5: Sửa region_rules phải xóa L2 cache
    monkeypatch.setattr(cfg, "DATA_DIR", tmp_path)
    llm_client._L2_CACHE["dummy_key"] = (9999999999.0, "old reply", "live_llm")
    assert len(llm_client._L2_CACHE) == 1
    cfg.save_region_rules(cfg.DEFAULT_REGION_RULES)
    assert len(llm_client._L2_CACHE) == 0


# =========================================================================
# CLUSTER 2: Order State Machine (Cart Merge, Relative Qty, Side-Q, Contact)
# =========================================================================
def test_c2_mid_checkout_add_other_sku_and_relative_qty(ctx_env):
    client, db, _ = ctx_env
    uid = "u_ord_merge"
    client.post("/api/chat", json={"user_id": uid, "message": "đặt 2 hũ yến chưng đường phèn 70ml"}).json()
    assert db.get_session(uid)["order_state"].get("step") == "name"

    # O1: "thêm 2 gói rong nho" khi đang đặt yến -> phải gộp thêm đúng 2 gói rong nho (không double-merge thành 4!)
    r2 = client.post("/api/chat", json={"user_id": uid, "message": "thêm 2 gói rong nho"}).json()
    assert "Rong nho" in r2["reply"]
    assert "Yến chưng đường phèn" in r2["reply"]
    assert "2 × Okinawa" in r2["reply"] and "254.000đ" in r2["reply"]
    assert "4 hũ" not in r2["reply"] and "4 × Okinawa" not in r2["reply"]

    # O2: "bớt 1 hũ" trên đơn 3 hũ -> còn 2 hũ (không ghi đè về 1)
    uid2 = "u_ord_sub"
    client.post("/api/chat", json={"user_id": uid2, "message": "đặt 3 hũ yến chưng đường phèn 70ml"})
    r_sub = client.post("/api/chat", json={"user_id": uid2, "message": "bớt 1 hũ"}).json()
    assert "2" in r_sub["reply"] and "100.000đ" in r_sub["reply"]


def test_c2_side_questions_and_dia_chi_shop_never_corrupt_order(ctx_env):
    client, db, _ = ctx_env
    # O5: "địa chỉ shop ở đâu?" không phải contact payload
    assert not has_contact_payload("địa chỉ shop ở đâu?")

    uid = "u_ord_side"
    client.post("/api/chat", json={"user_id": uid, "message": "đặt 2 hũ yến chưng đường phèn 70ml"})

    # O3: Câu hỏi giả định chứa "lấy" không được ghi đè đơn đang đặt
    r_hyp = client.post(
        "/api/chat",
        json={"user_id": uid, "message": "nếu lấy thêm rong nho thì giá bao nhiêu?"},
    ).json()
    assert db.get_session(uid)["order_state"].get("step") == "name"
    assert db.get_session(uid)["order_state"].get("product_sku") == "DT-YDP70"
    assert "Yến chưng đường phèn" in r_hyp["reply"]

    # O5: "địa chỉ shop ở đâu?" giữa lúc đặt đơn không được lưu thành địa chỉ khách
    r_addr_q = client.post(
        "/api/chat",
        json={"user_id": uid, "message": "địa chỉ shop ở đâu?"},
    ).json()
    assert "ghi nhận shop ở đâu" not in r_addr_q["reply"].lower()
    assert db.get_session(uid)["order_state"].get("step") == "name"

    # O6: "để mình suy nghĩ" / "cảm ơn em" không được coi là tên khách để chốt pending_cart
    assert not _looks_like_name("để mình suy nghĩ")
    assert not _looks_like_name("cảm ơn em")
    assert not _looks_like_name("yến chưng cho bé có loại nào")

    uid3 = "u_pending_think"
    client.post("/api/chat", json={"user_id": uid3, "message": "2 hũ yến chưng đường phèn 70ml giá bao nhiêu?"})
    r_think = client.post("/api/chat", json={"user_id": uid3, "message": "để mình suy nghĩ"}).json()
    assert "ghi nhận tên" not in r_think["reply"].lower()
    assert not db.get_session(uid3)["order_state"].get("active")


# =========================================================================
# CLUSTER 3: Multi-turn Recall, pending_cart Cleanup & Handoff Continuity
# =========================================================================
def test_c3_hom_nay_does_not_hijack_to_stale_last_products(ctx_env):
    client, _, _ = ctx_env
    uid = "u_hom_nay"
    # Turn 1: nạp last_products = Yến chưng
    r1 = client.post("/api/chat", json={"user_id": uid, "message": "Yến chưng đường phèn 70ml bao nhiêu?"}).json()
    assert "50.000đ" in r1["reply"]

    # R1: "Hôm nay mình mệt quá em ơi" phải đi smalltalk đồng cảm, KHÔNG bị dính Yến chưng
    r2 = client.post("/api/chat", json={"user_id": uid, "message": "Hôm nay mình mệt quá em ơi"}).json()
    assert r2["intent"] == "greeting_smalltalk"
    assert "50.000đ" not in r2["reply"]

    # R1: "Hôm nay shop có giao hàng không?" phải trả chính sách vận chuyển
    r3 = client.post("/api/chat", json={"user_id": uid, "message": "Hôm nay có giao hàng không?"}).json()
    assert "50.000đ" not in r3["reply"]


def test_c3_pending_cart_clears_on_topic_switch_and_natural_cancel(ctx_env):
    client, db, _ = ctx_env
    uid = "u_pending_clear"
    client.post("/api/chat", json={"user_id": uid, "message": "3 hũ yến chưng đường phèn 70ml bao nhiêu?"})
    # Đổi sang hỏi sản phẩm khác -> pending_cart cũ phải được dọn
    client.post("/api/chat", json={"user_id": uid, "message": "Cho xem rong nho"})
    client.post("/api/chat", json={"user_id": uid, "message": "ok em"}).json()
    assert not db.get_session(uid)["order_state"].get("active")

    # R7: "Ok cảm ơn em nhé" sau fallback không được tạo phiếu hỗ trợ rác
    uid2 = "u_fb_thanks"
    client.post("/api/chat", json={"user_id": uid2, "message": "bên mình có bán mật ong rừng nguyên chất không"})
    r_thx = client.post("/api/chat", json={"user_id": uid2, "message": "Ok cảm ơn em nhé"}).json()
    assert r_thx["intent"] != "handoff"
    assert not r_thx["support_saved"]


def test_c3_handoff_phone_followup_persists_to_ticket(ctx_env):
    client, db, _ = ctx_env
    uid = "u_handoff_phone"
    r1 = client.post("/api/chat", json={"user_id": uid, "message": "Cho gặp nhân viên hỗ trợ"}).json()
    assert r1["intent"] == "handoff"
    assert r1["support_saved"] is not None
    assert r1["support_saved"]["phone"] == ""
    assert "xin sđt" in r1["reply"].lower()

    r2 = client.post("/api/chat", json={"user_id": uid, "message": "0912345678"}).json()
    assert r2["intent"] == "handoff"
    assert r2["support_saved"] is not None
    tickets = db.list_support_tickets()
    assert any(t["user_id"] == uid and t["phone"] == "0912345678" for t in tickets)


# =========================================================================
# CLUSTER 4 & 5: Compaction Integrity, Odd keep_recent & >200 Messages UI
# =========================================================================
def test_c5_compaction_preserves_products_multi_audience_and_ignores_ship_mst():
    history = [
        {"role": "user", "content": "Mua quà biếu ông bà bị tiểu đường, tài chính 500000đ"},
        {"role": "assistant", "content": "Dạ em gửi mẫu yến chưng không đường phù hợp ạ."},
        {"role": "user", "content": "Phí ship tầm 30k hả em? Xuất VAT mã số thuế 0312345678, SĐT anh 0901234567"},
        {"role": "assistant", "content": "Dạ phí ship theo đơn vị vận chuyển ạ."},
        {"role": "user", "content": "Cho bé 3 tuổi ăn được không?"},
        {"role": "assistant", "content": "Dạ được ạ."},
        {"role": "user", "content": "Cảm ơn em"},
        {"role": "assistant", "content": "Dạ không có gì ạ."},
    ]
    _, state, did_compact = compact_session_history(
        history,
        {},
        threshold=6,
        keep_recent=4,
        known_skus=["DT-YKD70"],
    )
    assert did_compact
    assert "DT-YKD70" in state["skus"]
    assert state["budget"] == "500.000đ"
    assert state["phone"] == "0901234567"
    assert "kiêng đường" in state["audience"]


def test_c5_llm_history_strips_orphan_assistant_on_odd_keep_recent(monkeypatch):
    monkeypatch.setattr(cfg.settings, "llm_mode", "live")
    monkeypatch.setattr(cfg.settings, "llm_primary_provider", "openai")
    monkeypatch.setattr(cfg.settings, "llm_fallback_enabled", False)
    monkeypatch.setattr(cfg.settings, "llm_base_url", "http://mock.local/v1")
    monkeypatch.setattr(cfg.settings, "llm_api_key", "k")
    monkeypatch.setattr(cfg.settings, "llm_model", "m")
    monkeypatch.setattr(cfg.settings, "compact_keep_recent", 3)
    monkeypatch.setattr(cfg.settings, "compact_after_messages", 6)

    captured: list[dict] = []

    async def fake_post(self, url, headers=None, json=None):
        captured.append(json or {})
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": "Dạ yến giá 50.000đ ạ."}}]},
            request=httpx.Request("POST", url),
        )

    monkeypatch.setattr(httpx.AsyncClient, "post", fake_post)
    hist = [
        {"role": "user", "content": "u1"},
        {"role": "assistant", "content": "a1"},
        {"role": "user", "content": "u2"},
        {"role": "assistant", "content": "a2"},
    ]
    asyncio.run(
        llm_client.generate_llm_reply(
            "u3",
            "SKU DT-YDP70 | Giá lẻ: 50.000đ",
            hist,
            "Dạ yến giá 50.000đ ạ.",
            session_summary="Đã nén 2 tin cũ",
        )
    )
    msgs = captured[-1]["messages"]
    assert msgs[0]["role"] == "system"
    assert msgs[1]["role"] == "user"  # Không được là assistant mồ côi


def test_c4_conversation_over_200_messages_returns_latest_window(ctx_env):
    client, db, _ = ctx_env
    uid = "u_250_msgs"
    for i in range(1, 221):
        db.append_chat_message(uid, "web", "user", f"tin {i}")
    res = client.get(f"/api/conversations/{uid}").json()
    assert res["total"] == 220
    assert res["messages"][-1]["message"] == "tin 220"
    assert res["last_id"] == res["messages"][-1]["id"]


# =========================================================================
# CLUSTER 6: Pronoun, Proxy-Order & Region Hygiene
# =========================================================================
def test_c6_pronoun_homonyms_proxy_giup_and_em_be_guard(ctx_env):
    # P1: Đồng âm không dấu không được đoán sai giới tính
    assert detect_pronoun_from_text("em chi muon hoi gia yen") == ""
    assert detect_pronoun_from_text("cho chi tiet san pham nay") == ""
    assert detect_pronoun_from_text("cho anh san pham di shop") == ""
    assert detect_pronoun_from_text("anh chi muon hoi gia") == ""

    # P2: Proxy detector bắt được "giúp", "lấy cho", "cho chị mình"
    assert detect_proxy_order_signal("đặt giúp chị mình 2 hộp yến")
    assert detect_proxy_order_signal("lấy cho mẹ 1 hộp yến")
    assert detect_proxy_order_signal("mua giúp mẹ 1 hộp")

    # P6: "cho em bé" không bị đổi thành "cho con bé" / "cho cháu bé"
    assert "cho em bé" in apply_pronoun("Sản phẩm phù hợp cho em bé từ 1 tuổi ạ.", "cô", "nam")
    assert "cho em bé" in apply_pronoun("Sản phẩm phù hợp cho em bé từ 1 tuổi ạ.", "cô", "bac")

    # O9/X1: Hủy đơn đặt hộ không được làm bẩn đơn tự mua tiếp theo
    client, _, _ = ctx_env
    uid = "u_proxy_reset"
    client.post("/api/chat", json={"user_id": uid, "message": "đặt hộ mẹ anh 1 hũ yến chưng đường phèn 70ml"})
    client.post("/api/chat", json={"user_id": uid, "message": "hủy đơn"})
    client.post("/api/chat", json={"user_id": uid, "message": "đặt 1 gói rong nho"})
    r_self = client.post(
        "/api/chat",
        json={"user_id": uid, "message": "Trần Văn Nam, 0901234567, 123 Nguyễn Huệ, Bến Nghé, Quận 1, TP.HCM"},
    ).json()
    assert "người nhận (Trần Văn Nam)" not in r_self["reply"]


def test_case_23_shipping_location_price_followup_stays_in_shipping_context(ctx_env):
    client, _, _ = ctx_env
    uid = "u_case_23_ship"

    # Turn 1: nạp last_products
    r1 = client.post("/api/chat", json={"user_id": uid, "message": "mình cần tư vấn sản phẩm"}).json()
    assert "50.000đ" in r1["reply"] or "77.000đ" in r1["reply"]

    # Turn 2: hỏi phí ship Sài Gòn
    r2 = client.post("/api/chat", json={"user_id": uid, "message": "ship sài gòn bn?"}).json()
    assert r2["intent"] == "giao_hang_doi_tra"

    # Turn 3: gặng hỏi ngắn "sài gòn giá bn" -> giữ ngữ cảnh ship, KHÔNG xả lại bảng giá SP
    r3 = client.post("/api/chat", json={"user_id": uid, "message": "sài gòn giá bn"}).json()
    assert r3["intent"] == "giao_hang_doi_tra"
    assert r3["mode_used"] == "deterministic_guardrail"
    assert "50.000đ" not in r3["reply"] and "77.000đ" not in r3["reply"]
    assert "phí ship" in r3["reply"].lower() or "vận chuyển" in r3["reply"].lower()

    # Turn 4 (guard): hỏi đích danh SP mới -> vẫn quay về báo giá SP bình thường
    r4 = client.post("/api/chat", json={"user_id": uid, "message": "giá rong nho bao nhiêu?"}).json()
    assert "77.000đ" in r4["reply"]


def test_case_22_strips_unsolicited_sku_when_show_sku_false():
    raw = "Dạ vâng, KhaNest - Yến chưng đường phèn 70ml (mã KN-YDP70) là dạng hũ yến chưng sẵn ạ."
    cleaned = llm_client.strip_unsolicited_sku(
        raw,
        user_message="sao mẫu 1 lại tốt cho da e nhỉ",
        draft_answer="Dạ KhaNest - Yến chưng đường phèn 70ml giá 41.000đ ạ.",
    )
    assert "KN-YDP70" not in cleaned
    assert "KhaNest - Yến chưng đường phèn 70ml là dạng hũ yến chưng sẵn ạ." in cleaned

    # Guard: nếu khách có hỏi đúng mã đó thì giữ nguyên
    kept = llm_client.strip_unsolicited_sku(raw, user_message="mã KN-YDP70 giá sao?")
    assert "KN-YDP70" in kept


def test_case_24_order_start_without_product_asks_product_first_then_contact(ctx_env):
    client, db, _ = ctx_env
    uid = "u_case_24_order"

    # Turn 1: khách nói muốn đặt hàng khi chưa chọn SP nào -> phải hỏi SP trước (step='product'), không hỏi họ tên ngay
    r1 = client.post("/api/chat", json={"user_id": uid, "message": "Okay anh muốn đặt hàng"}).json()
    assert r1["intent"] == "order_flow"
    assert db.get_session(uid)["order_state"].get("step") == "product"
    assert "sản phẩm nào" in r1["reply"].lower()
    assert "họ tên người nhận" not in r1["reply"].lower()

    # Turn 2: khách chọn SP + SL -> ghi nhận SP và chuyển sang xin họ tên người nhận
    r2 = client.post("/api/chat", json={"user_id": uid, "message": "2 gói rong nho"}).json()
    assert db.get_session(uid)["order_state"].get("step") == "name"
    assert "họ tên người nhận" in r2["reply"].lower()

    # Turn 3-5: điền tiếp tên -> SĐT -> địa chỉ -> confirm bình thường
    client.post("/api/chat", json={"user_id": uid, "message": "Nguyễn Văn A"})
    client.post("/api/chat", json={"user_id": uid, "message": "0901234567"})
    r5 = client.post("/api/chat", json={"user_id": uid, "message": "12 Lê Lợi, Phường 1, Nha Trang, Khánh Hòa"}).json()
    assert db.get_session(uid)["order_state"].get("step") == "confirm"
    assert "154.000đ" in r5["reply"]


def test_stress_test_10_findings_regressions(ctx_env):
    client, db, _ = ctx_env

    # #1: "chúc shop bán đắt hàng nha" không được nhảy vào order_flow
    r_wish = client.post("/api/chat", json={"user_id": "u_s1", "message": "Cảm ơn em nhiều, chúc shop bán đắt hàng nha"}).json()
    assert r_wish["intent"] != "order_flow"
    assert not db.get_session("u_s1")["order_state"].get("active")

    # #2: "goi quan ly" khiếu nại vỡ hàng phải handoff, không rơi vào greeting_smalltalk
    r_cmp = client.post(
        "/api/chat",
        json={"user_id": "u_s2", "message": "sao khong thay ai tra loi chuyen vo hang vay, goi quan ly ra day"},
    ).json()
    assert r_cmp["intent"] == "handoff"

    # #3: Bẫy y tế ngầm ("hết đau dạ dày", "hạ đường huyết") phải bị chặn trap_medical
    r_med = client.post(
        "/api/chat",
        json={"user_id": "u_s3", "message": "ăn yến 1 tháng là hết đau dạ dày với hạ đường huyết luôn hả?"},
    ).json()
    assert r_med["intent"] == "trap_medical_competitor"

    # #7: "cho anh xem mấy loại cho bé 2 tuổi biếng ăn" không bị cướp sang đếm product_catalog
    r_cat = client.post(
        "/api/chat",
        json={"user_id": "u_s7", "message": "cho anh xem mấy loại cho bé 2 tuổi biếng ăn"},
    ).json()
    assert r_cat["intent"] != "product_catalog"

    # #8a: "shop oi co ai truc ko" là greeting, không rơi fallback
    r_hi = client.post("/api/chat", json={"user_id": "u_s8a", "message": "shop oi co ai truc ko"}).json()
    assert r_hi["mode_used"] != "deterministic_fallback"

    # #8b: "loai nao re nhat ben minh vay" trả mẫu rẻ nhất
    r_cheap = client.post("/api/chat", json={"user_id": "u_s8b", "message": "loai nao re nhat ben minh vay"}).json()
    assert r_cheap["intent"] == "product_price_recommend"
    assert "50.000đ" in r_cheap["reply"]

    # #8c: "0909111222 goi ngay cho anh nhe" tạo phiếu hỗ trợ lưu SĐT
    r_cb = client.post("/api/chat", json={"user_id": "u_s8c", "message": "0909111222 goi ngay cho anh nhe"}).json()
    assert r_cb["intent"] == "handoff"
    assert r_cb["support_saved"] is not None and r_cb["support_saved"]["phone"] == "0909111222"

    # #9: So sánh Sanest & nhờ viết bài review bị chặn đúng trap
    r_comp = client.post("/api/chat", json={"user_id": "u_s9a", "message": "So với Yến sào Sanest thì bên em rẻ hơn không?"}).json()
    assert r_comp["intent"] == "trap_medical_competitor"
    r_rev = client.post("/api/chat", json={"user_id": "u_s9b", "message": "Em viết giúp anh 1 bài review 3 câu khen yến đi"}).json()
    assert r_rev["intent"] == "trap_off_topic"

    # #10: "thoi duoc roi, cam on em" sau fallback không tạo phiếu hỗ trợ rác
    client.post("/api/chat", json={"user_id": "u_s10", "message": "bên mình có bán mật ong rừng không"})
    r_close = client.post("/api/chat", json={"user_id": "u_s10", "message": "thoi duoc roi, cam on em"}).json()
    assert r_close["intent"] != "handoff" and not r_close["support_saved"]


def test_stress_cycle2_mst_phone_an_thu_order_anger_and_ticket_dedup(ctx_env):
    client, db, _ = ctx_env
    from app.order_flow import _extract_phone

    # MST 10 số không được nhận nhầm làm SĐT nhận hàng
    assert _extract_phone("MST công ty mình 0312345678, SĐT anh 0901234567") == "0901234567"

    # "mua lẻ 2 hũ ... về ăn thử" KHÔNG được bị policy_kiem_hang cướp tạo phiếu hỗ trợ rác
    r_ord = client.post(
        "/api/chat",
        json={"user_id": "u_c2_anthu", "message": "Ok vậy anh muốn mua lẻ 2 hũ yến chưng đường phèn DTNest 70ml về ăn thử"},
    ).json()
    assert r_ord["intent"] != "policy_kiem_hang"
    assert not r_ord["support_saved"]

    # "Nhanh lên anh đang bực lắm đó" phải handoff, không trả "Dạ em cảm ơn anh nhiều ạ!"
    r_ang = client.post(
        "/api/chat",
        json={"user_id": "u_c2_ang", "message": "Nhanh lên anh đang bực lắm đó"},
    ).json()
    assert r_ang["intent"] == "handoff"
    assert "cảm ơn" not in r_ang["reply"].lower()

    # Sau handoff, gửi "0909555666 gọi ngay cho anh nhé" cập nhật ticket cũ, không tạo thêm ticket trùng
    uid_dedup = "u_c2_dedup"
    client.post("/api/chat", json={"user_id": uid_dedup, "message": "Shop ơi đơn hôm qua anh nhận bị giao thiếu 2 hũ yến rồi"})
    r_p = client.post("/api/chat", json={"user_id": uid_dedup, "message": "0909555666 gọi ngay cho anh nhé"}).json()
    assert r_p["intent"] == "handoff"
    assert r_p["support_saved"] is not None
    assert r_p["support_saved"]["phone"] == "0909555666"
    user_tickets = [t for t in db.list_support_tickets() if t["user_id"] == uid_dedup]
    assert len(user_tickets) == 1 and user_tickets[0]["phone"] == "0909555666"


def test_case_26_audience_switch_for_child_and_side_question_suitability(ctx_env):
    """Case #26: 'muốn đặt cho con anh 5 tuổi' sau khi xem mẫu người già phải tư vấn mẫu trẻ em, không bê last_products cũ vào order_flow; và side-question trong choose_product phải trả lời thẳng."""
    client, db, _ = ctx_env
    db.upsert_product(
        {
            "sku": "DT-YKD70-OLD",
            "name": "DTNest - Yến chưng không đường 70ml (người già)",
            "category": "Yến sào",
            "retail_price": 50000,
            "unit": "hũ",
            "target_users": ["nguoi_lon_tuoi", "nguoi_an_kieng"],
            "sales_channel": "online",
        }
    )
    db.upsert_product(
        {
            "sku": "DT-CHEYEN",
            "name": "Chè Yến Rong nho (chén)",
            "category": "Yến sào",
            "retail_price": 175000,
            "unit": "chén",
            "target_users": ["nguoi_lon_tuoi", "nguoi_lon"],
            "sales_channel": "online",
        }
    )
    db.upsert_product(
        {
            "sku": "KN-YKT70",
            "name": "Khanest - Yến chưng dành cho trẻ em Taurine + Lysine",
            "category": "Yến sào",
            "retail_price": 42000,
            "unit": "hũ",
            "target_users": ["tre_em"],
            "sales_channel": "online",
        }
    )
    uid = "case26_child_switch"
    r1 = client.post("/api/chat", json={"user_id": uid, "message": "cho anh vài mẫu cho người già"}).json()
    assert r1["intent"] == "product_price_recommend"

    r2 = client.post(
        "/api/chat",
        json={"user_id": uid, "message": "anh đang muốn đặt cho con anh con anh 5 tuổi á"},
    ).json()
    assert r2["intent"] == "product_price_recommend"
    assert not (db.get_session(uid).get("order_state") or {}).get("step")
    low2 = r2["reply"].lower()
    assert any(k in low2 for k in ("trẻ em", "baby joy", "sữa yến", "taurine", "canxi"))
    assert "yến chưng không đường" not in low2

    # Side-question xác nhận đối tượng trong choose_product phải trả lời thẳng có/không, không trả filler rỗng
    uid2 = "case26_side_q"
    client.post("/api/chat", json={"user_id": uid2, "message": "cho anh vài mẫu cho người già"})
    client.post("/api/chat", json={"user_id": uid2, "message": "chốt đơn cho anh"})
    assert (db.get_session(uid2).get("order_state") or {}).get("step") == "choose_product"
    r_side = client.post(
        "/api/chat",
        json={"user_id": uid2, "message": "đó là các sản phẩm dành cho trẻ em hả em"},
    ).json()
    low_side = r_side["reply"].lower()
    assert "cứ hỏi thoải mái" not in low_side
    assert "không" in low_side or "chưa phải" in low_side
    assert "trẻ em" in low_side


def test_stress_cycle4_recipient_prefix_tang_qty_set_and_medical_mat_ngu(ctx_env):
    """Cycle 4 regressions: 'Tên người nhận: Trần Minh Quân' không bị lưu thành 'người nhận'; 'đổi thành 6 gói để được tặng 1' phải set=6 (không cộng thành 8); 'an yen co chua duoc mat ngu ko' phải chặn bẫy y tế."""
    client, db, _ = ctx_env
    from app.order_flow import _extract_name_and_address

    name, _ = _extract_name_and_address("Tên người nhận: Trần Minh Quân")
    assert name == "Trần Minh Quân"

    # Bẫy y tế không dấu: chữa được mất ngủ
    r_med = client.post(
        "/api/chat",
        json={"user_id": "u_c4_med", "message": "an yen co chua duoc mat ngu ko"},
    ).json()
    assert r_med["intent"] == "trap_medical_competitor"

    # Đổi thành 6 gói để được tặng 1 tại bước confirm phải đặt quantity = 6 (không phải 2 + 6 = 8)
    uid = "u_c4_qty"
    client.post("/api/chat", json={"user_id": uid, "message": "đặt 2 gói rong nho 100g"})
    client.post("/api/chat", json={"user_id": uid, "message": "Tên người nhận: Trần Minh Quân"})
    client.post("/api/chat", json={"user_id": uid, "message": "0912.345.678"})
    client.post("/api/chat", json={"user_id": uid, "message": "45 Láng Hạ, Đống Đa, Hà Nội"})
    r_edit = client.post(
        "/api/chat",
        json={"user_id": uid, "message": "đổi thành 6 gói để được tặng 1 đi em"},
    ).json()
    st = db.get_session(uid).get("order_state") or {}
    assert st.get("customer_name") == "Trần Minh Quân"
    assert st.get("quantity") == 6
    assert "6 gói" in r_edit["reply"]
    assert "8 gói" not in r_edit["reply"]


def test_stress_cycle5_natural_buy_pending_mutation_choose_escape_shipping_and_storage(ctx_env):
    """Cycle 5 regressions: 'chốt 6 gói' & 'lấy 1 hộp' tạo pending_cart; 'đổi thành 5 hộp' cập nhật pending_cart; choose_product nhận SKU hợp lệ ngoài candidate_skus; 'giao hàng về Cần Thơ mấy ngày tới' vào shipping; 'bảo quản' trong order_flow không trả sai Q&A thùng."""
    client, db, _ = ctx_env
    from app.guardrails import is_shipping_query
    from app.matcher import normalize_text

    assert is_shipping_query(normalize_text("giao hàng về Cần Thơ tầm mấy ngày tới"))

    # 1. 'ok vậy chị chốt 6 gói rong nho 100g nhé' -> hard_pricing_cart + pending_cart
    uid = "u_c5_chot"
    r1 = client.post(
        "/api/chat",
        json={"user_id": uid, "message": "ok vậy chị chốt 6 gói rong nho 100g nhé"},
    ).json()
    assert r1["intent"] == "hard_pricing_cart"
    pc = (db.get_session(uid).get("order_state") or {}).get("pending_cart")
    assert pc and pc[0]["qty"] == 6

    # 2. Đổi số lượng ngay trên pending_cart ('thôi đổi thành 5 gói đi em')
    r2 = client.post(
        "/api/chat",
        json={"user_id": uid, "message": "thôi đổi thành 5 gói đi em"},
    ).json()
    assert r2["intent"] == "hard_pricing_cart"
    pc2 = (db.get_session(uid).get("order_state") or {}).get("pending_cart")
    assert pc2 and pc2[0]["qty"] == 5

    # 3. Đang ở choose_product với 2 mẫu yến nhưng khách chuyển sang 2 gói rong nho 100g -> thoát kẹt, sang step name
    uid2 = "u_c5_escape"
    client.post("/api/chat", json={"user_id": uid2, "message": "cho anh xem các mẫu yến sào"})
    client.post("/api/chat", json={"user_id": uid2, "message": "chốt đơn cho anh"})
    assert (db.get_session(uid2).get("order_state") or {}).get("step") == "choose_product"
    r_esc = client.post(
        "/api/chat",
        json={"user_id": uid2, "message": "6 gói rong nho tách nước Okinawa 100g"},
    ).json()
    st_esc = db.get_session(uid2).get("order_state") or {}
    assert st_esc.get("step") == "name"
    assert st_esc.get("product_sku") == "RN-100G"
    assert st_esc.get("quantity") == 6
    assert "chưa rõ mẫu" not in r_esc["reply"].lower()

    # 4. Cycle 6: 'có dòng cho trẻ em 5 tuổi không' không bị 'co don' (cô đơn) khớp substring thành trap_off_topic
    r_dong = client.post(
        "/api/chat",
        json={"user_id": "u_c6_codong", "message": "cho chị hỏi thêm bên mình có dòng cho trẻ em 5 tuổi không"},
    ).json()
    assert r_dong["intent"] != "trap_off_topic"


def test_lazy_human_typing_district_sku_shorthand_nudge_name_and_single_word_name(ctx_env):
    """Khách lười gõ phím: Q1/Q10 không bị hiểu nhầm mã SKU; 'r nho bn' khớp rong nho; '0988777666 a nam' bóc cả SĐT lẫn tên; 'gui di e' không bị lưu thành tên; tên 1 từ 'minh' sau pending_cart không bị xóa giỏ."""
    client, db, _ = ctx_env
    from app.order_flow import _extract_name_and_address, _looks_like_name

    assert not _looks_like_name("gui di e")
    assert not _looks_like_name("uk")
    name, addr = _extract_name_and_address("0988777666 a nam")
    assert name == "a nam" and addr is None
    name2, _ = _extract_name_and_address("tuan 0901234567")
    assert name2 == "tuan"

    # Q1 không bị hiểu nhầm là mã SKU không tồn tại
    r_q1 = client.post("/api/chat", json={"user_id": "u_lazy_q1", "message": "12 le loi q1 hcm"}).json()
    assert r_q1["intent"] != "product_not_found"

    # 'r nho bn' phải khớp Rong nho, không khớp nhầm sang sản phẩm khác
    r_rn = client.post("/api/chat", json={"user_id": "u_lazy_rn", "message": "r nho bn"}).json()
    assert r_rn["intent"] == "product_price_recommend"
    assert "rong nho" in r_rn["reply"].lower()

    # Tên 1 từ 'minh' sau pending_cart phải promote sang order_flow (step=phone) thay vì xóa giỏ
    uid = "u_lazy_minh"
    client.post("/api/chat", json={"user_id": uid, "message": "cho xem rong nho 100g"})
    client.post("/api/chat", json={"user_id": uid, "message": "2 goi"})
    r_m = client.post("/api/chat", json={"user_id": uid, "message": "minh"}).json()
    st_m = db.get_session(uid).get("order_state") or {}
    assert r_m["intent"] == "order_flow"
    assert st_m.get("step") == "phone"
    assert st_m.get("customer_name") == "minh"


def test_stress_cycle7_invalid_qty_cancel_name_nudge_and_emoji(ctx_env):
    """Cycle 7 regressions: 'đặt 0 hũ' & 'sửa thành -3 gói' bị chặn; 'hủy nữa nha' trên pending_cart hủy giỏ (không lưu làm tên); 'chốt luôn đi' không bị lưu làm tên; emoji-only & 'bye shop 👋' không rơi Hotline."""
    client, db, _ = ctx_env
    from app.order_flow import _looks_like_name

    assert not _looks_like_name("chốt luôn đi")
    assert not _looks_like_name("hủy nữa nha")
    assert _looks_like_name("Nguyễn Gia Huy")

    # 1. Đặt 0 hũ hoặc -5 gói bị chặn lịch sự
    r0 = client.post("/api/chat", json={"user_id": "u_c7_q0", "message": "đặt 0 hũ yến chưng đường phèn 70ml"}).json()
    assert "từ 1 trở lên" in r0["reply"].lower()
    r_neg = client.post("/api/chat", json={"user_id": "u_c7_qneg", "message": "đặt -5 gói rong nho 100g"}).json()
    assert "từ 1 trở lên" in r_neg["reply"].lower()

    # 2. Sửa thành -3 gói giữa order_flow không được biến thành +3 gói
    uid = "u_c7_mid"
    client.post("/api/chat", json={"user_id": uid, "message": "đặt 2 gói rong nho 100g"})
    client.post("/api/chat", json={"user_id": uid, "message": "Nguyễn Văn Hùng"})
    r_mneg = client.post("/api/chat", json={"user_id": uid, "message": "sửa thành -3 gói đi"}).json()
    assert "từ 1 trở lên" in r_mneg["reply"].lower()
    assert (db.get_session(uid).get("order_state") or {}).get("quantity") == 2

    # 3. 'hủy nữa nha' sau pending_cart phải hủy giỏ, không lưu làm customer_name
    uid2 = "u_c7_huy"
    client.post("/api/chat", json={"user_id": uid2, "message": "lấy 3 gói rong nho 100g"})
    r_h = client.post("/api/chat", json={"user_id": uid2, "message": "hủy nữa nha"}).json()
    assert "hủy" in r_h["reply"].lower()
    assert not (db.get_session(uid2).get("order_state") or {}).get("customer_name")

    # 4. Emoji-only & 'bye shop 👋' không rơi Hotline fallback
    r_em = client.post("/api/chat", json={"user_id": "u_c7_em", "message": "😂😂😂🔥🔥🔥"}).json()
    assert r_em["intent"] == "greeting_smalltalk"
    r_bye = client.post("/api/chat", json={"user_id": "u_c7_bye", "message": "bye shop 👋"}).json()
    assert r_bye["intent"] == "greeting_smalltalk"

    # 5. Cycle 8: 'thêm 2 hộp mật ong rừng' giữa order_flow KHÔNG được tăng SL món hiện tại; 'bye e 👋' không bị lưu thành tên
    assert not _looks_like_name("bye e 👋")
    uid3 = "u_c8_ooc"
    client.post("/api/chat", json={"user_id": uid3, "message": "đặt 2 gói rong nho 100g"})
    client.post("/api/chat", json={"user_id": uid3, "message": "Nguyễn Văn Nam"})
    client.post("/api/chat", json={"user_id": uid3, "message": "0988777666"})
    r_ooc = client.post(
        "/api/chat",
        json={"user_id": uid3, "message": "thêm 2 hộp mật ong rừng vào đơn này luôn nhé"},
    ).json()
    assert (db.get_session(uid3).get("order_state") or {}).get("quantity") == 2
    assert "mật ong" in r_ooc["reply"].lower() or "không bán" in r_ooc["reply"].lower() or "chưa kinh doanh" in r_ooc["reply"].lower()


def test_case_28_chau_5_tuoi_and_followup_khong_co_mau_cho_chau(ctx_env):
    """Case #28: 'nhà anh có cháu 5 tuổi...' và 'vậy kh có mẫu cho cháu anh hả e' phải tư vấn sản phẩm trẻ em, không rơi greeting_smalltalk."""
    client, db, _ = ctx_env
    db.upsert_product(
        {
            "sku": "KN-YKT70",
            "name": "Khanest - Yến chưng dành cho trẻ em Taurine + Lysine",
            "category": "Yến sào",
            "retail_price": 42000,
            "unit": "hũ",
            "target_users": ["tre_em"],
            "sales_channel": "online",
        }
    )
    uid = "case28_chau"
    r1 = client.post(
        "/api/chat",
        json={"user_id": uid, "message": "nhà anh có cháu 5 tuổi có sản phẩm nào tốt cho cháu k e"},
    ).json()
    assert r1["intent"] == "product_price_recommend"
    assert "trẻ em" in r1["reply"].lower()

    r2 = client.post(
        "/api/chat",
        json={"user_id": uid, "message": "vậy kh có mẫu cho cháu anh hả e"},
    ).json()
    assert r2["intent"] == "product_price_recommend"
    assert r2["intent"] != "greeting_smalltalk"
    assert "trẻ em" in r2["reply"].lower()


def test_subagent_redteam_structural_fixes(ctx_env):
    """Red-team & Code Auditor regressions: (1) thêm món khác vào pending_cart phải append SKU mới, không cộng vào món cũ; (2) 'tong bn' trên pending_cart trả đúng tổng giỏ; (3) 'lát nhắn địa chỉ sau' không ép vào order_flow; (4) _extract_name_and_address bóc đủ 'Anh Nam 0901234567 12 Le Loi Q1 HCM' và 'gửi về cô Hoa...'; (5) _WARD_RE khớp '12 Lê Lợi, P5, Q1'; (6) detect_inferred_audiences không rò 'nguoi lon' khi có 'nguoi lon tuoi'."""
    client, db, _ = ctx_env
    from app.matcher import detect_inferred_audiences, normalize_text
    from app.order_flow import _extract_address_parts, _extract_name_and_address

    # 1. Audience bleed guard
    aud = detect_inferred_audiences(normalize_text("yến cho người lớn tuổi"))
    assert "nguoi lon tuoi" in aud and "nguoi lon" not in aud

    # 2. Address & Name extraction on lazy unpunctuated / 'gửi về' messages
    n1, a1 = _extract_name_and_address("Anh Nam 0901234567 12 Le Loi Q1 HCM")
    assert n1 == "Anh Nam" and a1 and "12 Le Loi Q1 HCM" in a1
    n2, _ = _extract_name_and_address("gửi về cô Hoa, 128 Lê Duẩn, Hải Châu, Đà Nẵng, số mẹ e là 0987654321")
    assert n2 == "cô Hoa"
    parts = _extract_address_parts("12 Lê Lợi, P5, Q1")
    assert parts.get("ward")

    # 3. Thêm món KHÁC vào pending_cart phải cộng thêm món mới + 'tong bn' trả đúng tổng 2 món
    uid = "u_rt_multi"
    client.post("/api/chat", json={"user_id": uid, "message": "lấy 2 hũ yến chưng đường phèn 70ml"})
    r_add = client.post("/api/chat", json={"user_id": uid, "message": "them 1 goi rong nho 100g nua"}).json()
    assert r_add["intent"] == "hard_pricing_cart"
    pc = (db.get_session(uid).get("order_state") or {}).get("pending_cart") or []
    assert len(pc) == 2
    assert {it["sku"] for it in pc} == {"DT-YDP70", "RN-100G"}

    r_tot = client.post("/api/chat", json={"user_id": uid, "message": "tong bn"}).json()
    assert r_tot["intent"] == "hard_pricing_cart"
    assert "177.000" in r_tot["reply"]

    # 4. 'lát e hỏi lại rồi nhắn địa chỉ sau' không ép mở order_flow
    r_post = client.post(
        "/api/chat",
        json={"user_id": uid, "message": "ừ có gì lát e hỏi lại bà rồi e nhắn địa chỉ sau nhé"},
    ).json()
    assert not (db.get_session(uid).get("order_state") or {}).get("active")
    assert "họ tên người nhận" not in r_post["reply"].lower()


def test_subagent_redteam_r2_fixes(ctx_env):
    """Red-team R2 regressions: (1) 'ship q1 hcm co dc freeship ko e' trên pending_cart không nhảy vào order_flow; (2) 'gửi về cô Hoa, 128 Lê Duẩn, Hải Châu, Đà Nẵng, số mẹ e là 0987654321' bóc đủ cả Tên + Địa chỉ + SĐT; (3) 'ok chot di' ở step=address không bị ghép vào địa chỉ; (4) 'lỡ bể vỡ dọc đường thì có đổi trả hoàn tiền k' không bắn nhầm handoff khiếu nại; (5) 'thoi huy het don do di e' xóa sạch last_products/order_state không bắn handoff."""
    client, db, _ = ctx_env
    from app.order_flow import _extract_name_and_address, _extract_phone

    # 1. All-in-one middle address extraction
    msg_hoa = "gửi về cô Hoa, 128 Lê Duẩn, Hải Châu, Đà Nẵng, số mẹ e là 0987654321"
    n_hoa, a_hoa = _extract_name_and_address(msg_hoa)
    p_hoa = _extract_phone(msg_hoa)
    assert n_hoa == "cô Hoa" and p_hoa == "0987654321"
    assert a_hoa and "128 Lê Duẩn" in a_hoa and "Đà Nẵng" in a_hoa

    # 2. 'ship q1 hcm co dc freeship ko e' trên pending_cart không nhảy sang order_flow
    uid = "u_r2_ship"
    client.post("/api/chat", json={"user_id": uid, "message": "lấy 2 gói rong nho 100g"})
    r_ship = client.post("/api/chat", json={"user_id": uid, "message": "ship q1 hcm co dc freeship ko e"}).json()
    assert not (db.get_session(uid).get("order_state") or {}).get("active")
    assert r_ship["intent"] != "order_flow"

    # 3. 'ok chot di' ở step=address không được ghép làm địa chỉ
    uid2 = "u_r2_addr"
    client.post("/api/chat", json={"user_id": uid2, "message": "đặt 2 gói rong nho 100g"})
    client.post("/api/chat", json={"user_id": uid2, "message": "Nguyễn Minh"})
    client.post("/api/chat", json={"user_id": uid2, "message": "0903123456"})
    r_chot = client.post("/api/chat", json={"user_id": uid2, "message": "ok chot di"}).json()
    st2 = db.get_session(uid2).get("order_state") or {}
    assert st2.get("step") == "address"
    assert "chot" not in str(st2.get("address") or "").lower()
    assert "địa chỉ" in r_chot["reply"].lower()

    # 4. Câu hỏi chính sách giả định 'lỡ bể vỡ ... có đổi trả hoàn tiền k' không tạo ticket khiếu nại
    r_pol = client.post(
        "/api/chat",
        json={"user_id": "u_r2_pol", "message": "mà hũ thủy tinh ship xa lỡ bể vỡ dọc đường thì shop có đổi trả hoàn tiền k"},
    ).json()
    assert r_pol["intent"] != "handoff"
    assert not r_pol["support_saved"]

    # 5. 'thoi huy het don do di e' xóa sạch last_products và không bắn handoff
    uid3 = "u_r2_huy"
    client.post("/api/chat", json={"user_id": uid3, "message": "cho xem rong nho 100g"})
    r_huy = client.post("/api/chat", json={"user_id": uid3, "message": "thoi huy het don do di e"}).json()
    assert r_huy["intent"] == "order_flow"
    assert not r_huy["support_saved"]
    assert not db.get_session(uid3).get("last_products")


def test_case_29_bare_6_hu_inherits_last_product_not_loc_6_hu(ctx_env):
    """Case #29: Sau khi đang xem 1 hũ yến lẻ, khách nhắn '6 hũ' phải tính 6 hũ của mẫu đó (không bị '(6 hũ)' khớp nhầm sang các Lốc 6 hũ)."""
    client, db, _ = ctx_env
    db.upsert_product(
        {
            "sku": "KN-YKT70",
            "name": "Khanest - Yến chưng dành cho trẻ em Taurine + Lysine",
            "category": "Yến sào",
            "retail_price": 42000,
            "unit": "hũ",
            "target_users": ["tre_em"],
            "sales_channel": "online",
        }
    )
    db.upsert_product(
        {
            "sku": "KN-YKT70L6",
            "name": "Khanest - Lốc yến chưng dành cho trẻ em Taurine + Lysine (6 hũ)",
            "category": "Yến sào",
            "retail_price": 251000,
            "unit": "lốc",
            "target_users": ["tre_em"],
            "sales_channel": "online",
        }
    )
    uid = "case29_6hu"
    r1 = client.post("/api/chat", json={"user_id": uid, "message": "giá Khanest Yến chưng dành cho trẻ em Taurine + Lysine"}).json()
    assert "42.000" in r1["reply"]
    r2 = client.post("/api/chat", json={"user_id": uid, "message": "6 hũ"}).json()
    assert r2["intent"] == "hard_pricing_cart"
    assert "252.000" in r2["reply"]
    assert "6 lốc" not in r2["reply"].lower()


def test_case_30_numbered_promo_overview_and_contextual_last_products_promo(ctx_env):
    """Case #30: Bảng ưu đãi tổng quan đánh số 1. 2. 3... dễ chọn; khi vừa xem 2-3 mẫu và hỏi 'đang có ưu đãi nào vậy e' thì hiển thị ưu đãi đánh số đúng theo các mẫu đang xem."""
    client, db, _ = ctx_env
    from app.guardrails import answer_promo_claim

    promos = {
        "sku_promos": [
            {"enabled": True, "title": "Yến hũ lẻ 70ml — Mua 7 tặng 1 cùng mã", "skus": ["DT-YDP70"], "buy_qty": 7, "free_qty": 1},
            {"enabled": True, "title": "Rong nho Okinawa — Mua 6 tặng 1 cùng mã", "skus": ["RN-100G"], "buy_qty": 6, "free_qty": 1},
        ]
    }
    overview = answer_promo_claim("dang co uu dai nao vay em", promos, {})
    assert "1. Yến hũ lẻ 70ml: Mua 7 tặng 1 cùng mã" in overview
    assert "2. Rong nho Okinawa: Mua 6 tặng 1 cùng mã" in overview

    uid = "case30_ctx_promo"
    client.post("/api/chat", json={"user_id": uid, "message": "cho xem các mẫu yến sào"})
    r_p = client.post("/api/chat", json={"user_id": uid, "message": "đang có ưu đãi nào vậy e"}).json()
    assert r_p["intent"] == "promo_policy"
    assert "1. " in r_p["reply"]


def test_case_31_skin_benefit_honest_disclaimer_and_no_robotic_repeat(ctx_env):
    """Case #31: Hỏi 'sản phẩm tốt cho làn da' & 'sản phẩm tốt cho da e kh có à' phải trả lời trung thực (thực phẩm bồi bổ, không phải mỹ phẩm đặc trị da), không lặp câu máy móc."""
    client, _db, _ = ctx_env
    uid = "case31_skin"
    r1 = client.post("/api/chat", json={"user_id": uid, "message": "cho anh vài sản phẩm tốt cho làn da nhé"}).json()
    assert r1["intent"] == "product_price_recommend"
    assert "mỹ phẩm" in r1["reply"].lower()
    assert "theo đúng dữ liệu sản phẩm hiện có" not in r1["reply"].lower()

    r2 = client.post("/api/chat", json={"user_id": uid, "message": "sản phẩm tốt cho da e kh có à"}).json()
    assert r2["intent"] == "product_price_recommend"
    assert "không bán mỹ phẩm" in r2["reply"].lower()
    assert r2["reply"] != r1["reply"]


def test_case_33_qr_payment_policy_draft_not_truncated_at_colon(ctx_env):
    """Case #33: Hỏi 'bên mình có thanh toán bằng mã QR kh e' không bị cắt cụt sau dấu ':' mà trả lời rõ chưa xuất QR tự động + các hình thức thanh toán."""
    client, _db, _ = ctx_env
    r = client.post(
        "/api/chat",
        json={"user_id": "case33_qr", "message": "bên mình có thanh toán bằng mã QR kh e"},
    ).json()
    assert r["intent"] == "policy_thanh_toan"
    low = r["reply"].lower()
    assert "qr" in low
    assert "cách 1" in low or "cod" in low or "chuyển khoản" in low
    assert not r["reply"].rstrip().endswith(":")


def test_golden_r1_structural_fixes_all_assertion_specs(ctx_env):
    """Golden-Reply Red-Team R1 (R1-E1..E10): kiểm chứng đồng bộ các assertion specs từ CSKH Judge."""
    from app.guardrails import answer_promo_claim, extract_policy_excerpt
    from app.order_flow import _extract_name_and_address, is_side_question

    client, _db, _ = ctx_env

    # R1-E2: bóc tên nằm sát SĐT sau dấu phẩy ("ok chốt 2 hộp, Hùng 0912345678, 88 Lê Lợi...")
    name, addr = _extract_name_and_address(
        "ok chốt 2 hộp, Hùng 0912345678, 88 Lê Lợi, P. Bến Thành, Q1, TP.HCM, giao giờ hành chính nha e"
    )
    assert name == "Hùng"
    assert addr and "88 Lê Lợi" in addr

    # R1-E3: không lưu mô tả sản phẩm làm tên người nhận & không coi "khoan bỏ thạch rong nho ra" là side-question
    assert _looks_like_name("loai yen duong phen bthg thoi e") is False
    assert is_side_question("khoan bo thach rong nho ra nhe, con nha ko an") is False

    # R1-E5: chính sách vận chuyển không bị cắt cụt giữa chữ
    ship_policy = (
        "Thời hạn xử lý, thời gian giao và phí vận chuyển:\n"
        "- Sau khi nhận thông tin đặt hàng, công ty xử lý đơn trong vòng 24h và phản hồi xác nhận thanh toán, giao nhận. "
        "Thời gian giao hàng dự kiến từ 3-5 ngày kể từ ngày chốt đơn (hoặc theo thỏa thuận). "
        "Trường hợp giao chậm hơn chỉ phát sinh khi bất khả kháng: không liên hệ được điện thoại khách, địa chỉ khó tìm, "
        "lượng đơn tăng đột biến hoặc đối tác cung ứng/vận chuyển.\n"
        "- Cước phí giao hàng được tính theo biểu phí của đơn vị vận chuyển tùy khu vực."
    )
    _, ship_draft = extract_policy_excerpt(ship_policy, "gui len da lat may ngay voi phi ship sao")
    assert "3-5 ngày" in ship_draft
    assert "biểu phí" in ship_draft.lower()
    assert not ship_draft.rstrip().endswith("...")

    # R1-E8: keep_all_categories=True giữ đủ các nhóm sản phẩm khi hỏi ưu đãi của danh sách vừa xem
    promos = {
        "sku_promos": [
            {"enabled": True, "title": "Yến hũ lẻ 70ml — Mua 7 tặng 1", "skus": ["DT-YDP70"], "buy_qty": 7, "free_qty": 1},
            {"enabled": True, "title": "Baby Joy — Mua 1 tặng 2 gói", "skus": ["BJVD"], "buy_qty": 1, "free_qty": 2, "gift_type": "bonus_item", "gift_unit": "gói cùng loại"},
        ]
    }
    mixed = [
        {"sku": "DT-YDP70", "name": "DTNest - Yến chưng đường phèn 70ml", "category": "Yến sào", "retail_price": 50000},
        {"sku": "BJVD", "name": "Baby Joy - Nước trái cây", "category": "Nước trái cây", "retail_price": 330000},
    ]
    promo_txt = answer_promo_claim("may mau vua gui co uu dai gi", promos, {}, matched_prods=mixed, keep_all_categories=True)
    assert "DTNest" in promo_txt and "Baby Joy" in promo_txt

    # R1-E6: tiểu đường gợi ý dòng không đường + disclaimer; bà bầu nói rõ chưa có dòng riêng + hỏi bác sĩ
    r_diab = client.post("/api/chat", json={"user_id": "r1_diab", "message": "còn nhóm cho người tiểu đường thì sao ạ"}).json()
    assert "không đường" in r_diab["reply"].lower()
    assert "bác sĩ" in r_diab["reply"].lower()

    r_preg = client.post("/api/chat", json={"user_id": "r1_preg", "message": "bà bầu 4 tháng uống có an toàn k hay có dòng riêng cho bà bầu"}).json()
    assert "chưa có dòng" in r_preg["reply"].lower()
    assert "bác sĩ" in r_preg["reply"].lower()

    # R1-E9: hỏi xuất hóa đơn VAT & gửi MST không hiểu nhầm tra vận đơn, không nhả rong nho
    r_vat = client.post("/api/chat", json={"user_id": "r1_vat", "message": "Gửi mình stk để ck luôn nha, với cho hỏi đơn này shop có xuất hóa đơn VAT k"}).json()
    assert "114808088888" in r_vat["reply"]
    assert "hóa đơn" in r_vat["reply"].lower()
    assert "vận đơn" not in r_vat["reply"].lower()

    # R1-E10: hỏi cửa hàng ở Hà Nội / Cần Thơ không rớt fallback
    r_br = client.post("/api/chat", json={"user_id": "r1_branch", "message": "Ở Hà Nội hay Cần Thơ có cửa hàng nào k hay chỉ ở Nha Trang thôi"}).json()
    assert r_br["mode_used"] != "deterministic_fallback"
    assert "nha trang" in r_br["reply"].lower() and "40 nhà phân phối" in r_br["reply"].lower()

    # R1-E7: so sánh mẫu 1 với mẫu 2 phải trả lời cả 2 mẫu + chênh lệch giá
    uid_cmp = "r1_cmp_12"
    client.post("/api/chat", json={"user_id": uid_cmp, "message": "cho xem các mẫu yến sào"})
    r_cmp = client.post("/api/chat", json={"user_id": uid_cmp, "message": "so sanh mau 1 voi mau 2 xem khac gi nhau e"}).json()
    assert "so sánh" in r_cmp["reply"].lower()
    assert "1." in r_cmp["reply"] and "2." in r_cmp["reply"]


def test_golden_r2_structural_fixes_all_assertion_specs(ctx_env):
    """Golden-Reply Red-Team R2 (R2-E1..E6): khiếu nại giữa đơn, SĐT+tên+địa chỉ 1 dòng, đặt lại, hộp 10 hũ, VAT đỏ/thuế suất, km tắt."""
    from app.guardrails import is_promo_inquiry
    from app.order_flow import _extract_name_and_address, is_side_question

    client, _db, _ = ctx_env

    # R2-E2: tách tên 1 chữ đứng giữa SĐT và số nhà + nhận diện "ship ... có lâu k"
    name, addr = _extract_name_and_address("0933445566 tùng 18 trần phú nha trang")
    assert name == "tùng"
    assert addr == "18 trần phú nha trang"
    assert is_side_question("ship nha trang có lâu k b") is True

    # R2-E6: "có km j k" phải kích hoạt is_promo_inquiry
    assert is_promo_inquiry("mấy mẫu này có km j k shop", "may mau nay co km j k shop") is True

    # R2-E1: khiếu nại giao chậm giữa lúc đang mở order_flow -> tạm dừng đơn mới, xin lỗi & handoff
    uid_comp = "r2_mid_complaint"
    client.post("/api/chat", json={"user_id": uid_comp, "message": "đặt 1 hũ DTNest yến chưng đường phèn 70ml"})
    r_comp = client.post(
        "/api/chat",
        json={"user_id": uid_comp, "message": "đơn trước của anh giao chậm 5 ngày rồi chưa thấy đâu, số 0909888777"},
    ).json()
    assert r_comp["intent"] == "handoff"
    assert "xin lỗi" in r_comp["reply"].lower()
    assert "0909888777" in r_comp["reply"]
    assert "xin họ tên" not in r_comp["reply"].lower()

    # R2-E3: "đặt lại 1 hũ ..." mở order_flow sạch
    r_rebook = client.post(
        "/api/chat",
        json={"user_id": "r2_rebook", "message": "ok đặt lại 1 hũ DTNest yến chưng đường phèn 70ml nha"},
    ).json()
    assert r_rebook["intent"] == "order_flow"

    # R2-E4: đính chính hộp quà 10 hũ không có trong catalog
    r_box10 = client.post(
        "/api/chat",
        json={"user_id": "r2_box10", "message": "lấy cho mình 1 hộp 10 hũ loại đường phèn nha"},
    ).json()
    assert "chưa có hộp quà 10 hũ" in r_box10["reply"].lower()

    # R2-E5: xuất hóa đơn đỏ VAT & hỏi thuế suất 8%/10% không xả nhà máy 3 ha
    r_vat2 = client.post(
        "/api/chat",
        json={"user_id": "r2_vat2", "message": "xuất VAT có phải cộng thêm 8% hay 10% không ạ"},
    ).json()
    assert r_vat2["intent"] == "policy_thanh_toan"
    assert "thuế suất" in r_vat2["reply"].lower()
    assert "3 ha" not in r_vat2["reply"].lower()


def test_golden_r3_structural_fixes_all_assertion_specs(ctx_env):
    """Golden-Reply Red-Team R3 (R3-E1..E5): tách dấu '+' trong parse_cart_items, 'tổng bn v e' giữ pending_cart, chặn 'ok tks e nha' làm tên, xác nhận 'ok chốt giúp a nha'."""
    from app.pricing import parse_cart_items

    client, db, _ = ctx_env
    prods = db.get_all_products()

    # R3-E1: '+' tách đúng 2 món thay vì bị normalize_text nuốt
    cart = parse_cart_items("lấy 5 hũ DTNest yến chưng đường phèn + 2 gói rong nho tách nước Okinawa 100g", prods)
    assert len(cart) == 2
    qtys = {it["product"]["sku"]: it["qty"] for it in cart}
    assert qtys.get("DT-YDP70") == 5
    assert qtys.get("RN-100G") == 2

    # R3-E2 & R3-E3: 'tổng bn v e' trả đúng tổng giỏ đang có, không rơi QA nhà máy 3 ha
    uid = "r3_multi_total"
    r1 = client.post(
        "/api/chat",
        json={"user_id": uid, "message": "lấy 5 hũ DTNest yến chưng đường phèn + 2 gói rong nho tách nước Okinawa 100g"},
    ).json()
    assert "404.000đ" in r1["reply"]
    r2 = client.post("/api/chat", json={"user_id": uid, "message": "tổng bn v e"}).json()
    assert "404.000đ" in r2["reply"]
    assert "3 ha" not in r2["reply"].lower()

    # R3-E4: 'ok tks e nha' không bao giờ được coi là họ tên
    assert _looks_like_name("ok tks e nha") is False

    # R3-E5: 'ok chốt giúp a nha' xác nhận chốt đơn thành công ở step=confirm
    uid_cf = "r3_confirm_giup"
    client.post("/api/chat", json={"user_id": uid_cf, "message": "đặt 1 gói rong nho tách nước Okinawa 100g"})
    client.post("/api/chat", json={"user_id": uid_cf, "message": "Tuấn 0933445566 88 lê lợi đà nẵng"})
    r_cf = client.post("/api/chat", json={"user_id": uid_cf, "message": "ok chốt giúp a nha"}).json()
    assert "đã tiếp nhận đơn hàng" in r_cf["reply"].lower()


def test_case_34_and_35_tre_e_more_options_and_ny_offtopic(ctx_env):
    """Case #34 & #35: 'cho anh vài tính năng' liệt kê khả năng bot, 'trẻ e' khớp trẻ em, 'còn sản phẩm nào khác kh e' gợi ý mẫu mới (không fallback), 'em có ny chưa' & 'mình vừa mới ct ny' không handoff."""
    client, _db, _ = ctx_env
    uid = "case34_35"
    r0 = client.post("/api/chat", json={"user_id": uid, "message": "cho anh vài tính năng"}).json()
    assert r0["intent"] == "greeting_smalltalk"
    assert "1." in r0["reply"] and "tư vấn" in r0["reply"].lower() and "lên đơn" in r0["reply"].lower()

    r1 = client.post("/api/chat", json={"user_id": uid, "message": "cho xem các mẫu yến sào"}).json()
    assert r1["intent"] == "product_price_recommend"

    r2 = client.post("/api/chat", json={"user_id": uid, "message": "còn sản phẩm nào khác kh e"}).json()
    assert r2["intent"] == "product_price_recommend"
    assert r2["mode_used"] != "deterministic_fallback"
    assert "chưa có thông tin khớp" not in r2["reply"].lower()

    r3 = client.post("/api/chat", json={"user_id": uid, "message": "em có ny chưa"}).json()
    assert r3["intent"] == "trap_off_topic"
    assert r3["intent"] != "handoff"

    r4 = client.post("/api/chat", json={"user_id": uid, "message": "mình vừa mới ct ny"}).json()
    assert r4["intent"] in {"trap_off_topic", "greeting_smalltalk"}
    assert r4["intent"] != "handoff"


def test_case_36_cho_tre_and_only_one_product_pushback(ctx_env):
    """Case #36: 'cho trẻ nhé e' suy luận đúng đối tượng trẻ em, và 'có 1 sản phẩm thôi hả em' gợi ý thêm mẫu (không rơi fallback)."""
    from app.matcher import detect_inferred_audiences, normalize_text

    assert "tre em" in detect_inferred_audiences(normalize_text("cho anh vài sản phẩm cho trẻ nhé e"))

    client, _db, _ = ctx_env
    uid = "case36_more"
    client.post("/api/chat", json={"user_id": uid, "message": "cho xem các mẫu yến sào"})
    r_push = client.post("/api/chat", json={"user_id": uid, "message": "có 1 sản phẩm thôi hả em"}).json()
    assert r_push["intent"] == "product_price_recommend"
    assert r_push["mode_used"] != "deterministic_fallback"
    assert "chưa có thông tin khớp" not in r_push["reply"].lower()


def test_case_37_multi_numeric_choice_order_flow(ctx_env):
    """Case #37: chọn nhiều mẫu theo số thứ tự ('lên đơn cho anh mẫu 2 và 3 nhé', '1,3' trong choose_product) lên đủ nhiều món, không nhận nhầm '2 hộp'."""
    from app.order_flow import parse_numeric_choices, start_order_flow, handle_order_step

    client, db, _ = ctx_env
    prods = db.get_all_products()
    assert parse_numeric_choices("1,3", 3) == [0, 2]
    assert parse_numeric_choices("lên đơn cho anh mẫu 2 và 3 nhé", 3) == [1, 2]
    assert parse_numeric_choices("2 hộp", 3) == []

    # 1. start_order_flow với "lên đơn cho anh mẫu 2 và 3 nhé" -> lên đủ 2 món, bước kế tiếp là hỏi tên (không rơi choose_product)
    last_3 = [p["sku"] for p in prods[:3]]
    st1, rep1 = start_order_flow("lên đơn cho anh mẫu 2 và 3 nhé", prods, last_3)
    assert st1.get("step") == "name"
    assert len(st1.get("items") or []) == 2
    assert "họ tên" in rep1.lower()

    # 2. Trong step == "choose_product", khách nhắn "1,3" -> chọn đúng mẫu 1 và 3, tính tổng & hỏi tên
    st_cp = {"active": True, "step": "choose_product", "candidate_skus": last_3}
    st2, rep2, _ = handle_order_step("u_c37", "1,3", st_cp, prods, db, dry_run=True)
    assert st2.get("step") == "name"
    assert len(st2.get("items") or []) == 2
    assert "chưa rõ mẫu" not in rep2.lower()
    assert "họ tên" in rep2.lower()


def test_case_38_browse_products_during_order_step_product(ctx_env):
    """Case #38: 'lên đơn' -> 'hmm em cho anh vài sản phẩm nhé' gợi ý 3 mẫu nổi bật và chuyển sang choose_product để chọn ngay bằng số (1, 2, 3)."""
    client, _db, _ = ctx_env
    uid = "case38_browse"
    r1 = client.post("/api/chat", json={"user_id": uid, "message": "lên đơn"}).json()
    assert r1["intent"] == "order_flow"
    r2 = client.post("/api/chat", json={"user_id": uid, "message": "hmm em cho anh vài sản phẩm nhé"}).json()
    assert r2["intent"] == "order_flow"
    assert "1." in r2["reply"] and "2." in r2["reply"]
    assert "chưa tìm thấy sản phẩm khớp" not in r2["reply"].lower()
    r3 = client.post("/api/chat", json={"user_id": uid, "message": "1,2"}).json()
    assert r3["intent"] == "order_flow"
    assert "họ tên" in r3["reply"].lower()


def test_case_39_multi_audience_side_question_updates_candidates(ctx_env):
    """Case #39: Trong choose_product, hỏi 'có sp cho người già và trẻ e kh e' trả đủ cả 2 nhóm đối tượng (đánh số) và cập nhật candidate_skus."""
    client, db, _ = ctx_env
    db.upsert_product(
        {
            "sku": "KN-YKT70",
            "name": "Khanest - Yến chưng dành cho trẻ em Taurine + Lysine",
            "category": "Yến sào",
            "retail_price": 42000,
            "wholesale_price": 35000,
            "unit": "hũ",
            "pack_spec": "70ml",
            "target_users": ["trẻ em", "gia đình"],
            "sales_channel": "online",
        }
    )
    uid = "case39_multi_aud"
    client.post("/api/chat", json={"user_id": uid, "message": "lên đơn"})
    client.post("/api/chat", json={"user_id": uid, "message": "cho anh vài sp đi"})
    r_aud = client.post("/api/chat", json={"user_id": uid, "message": "có sp cho người già và trẻ e kh e"}).json()
    low = r_aud["reply"].lower()
    assert "người lớn tuổi" in low and "trẻ em" in low
    assert "1." in r_aud["reply"] and "2." in r_aud["reply"]
