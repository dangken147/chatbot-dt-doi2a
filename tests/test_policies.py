"""Kiểm thử hồi quy cho tab Chính sách 1 tầng toàn văn, API /api/policies và trích đoạn AI."""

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
from app.guardrails import extract_policy_excerpt
from app.pricing import normalize_text


LONG_VAN_CHUYEN = """a) Phương thức giao hàng
Chúng tôi sử dụng 02 phương thức: khách hàng mua trực tiếp tại công ty (KCN Đắc Lộc, P. Bắc Nha Trang, Khánh Hòa) hoặc giao tận nơi qua đơn vị vận chuyển.

b) Thời hạn xử lý, thời gian giao và phí vận chuyển
Sau khi nhận thông tin đặt hàng, công ty xử lý đơn trong vòng 24h và giao hàng dự kiến từ 3-5 ngày. Cước phí tính theo khu vực và trọng lượng.

d) Chứng từ hàng hóa và niêm phong trong quá trình giao nhận
Tất cả đơn hàng được niêm phong theo nguyên tắc "nguyên đai, nguyên kiện". Bưu kiện được gửi kèm hóa đơn tài chính hoặc phiếu xuất kho hợp lệ (nếu có) làm căn cứ lưu thông.

e) Trách nhiệm khi hàng hư hỏng hoặc chậm trễ vận chuyển
Đối với hàng hóa bị hư hỏng trong quá trình vận chuyển, Công ty Cổ phần DT Food sẽ trực tiếp đứng ra giải quyết quyền lợi cho khách hàng và làm việc đền bù với đối tác vận chuyển."""

LONG_BAO_MAT = """1. Mục đích và phạm vi thu thập thông tin
Khi liên hệ đặt hàng, thông tin thu thập gồm: Họ tên, Địa chỉ, Điện thoại, Email cùng tên sản phẩm và số lượng.

3. Thời gian lưu trữ thông tin
Dữ liệu cá nhân chỉ xóa đi khi khách hàng có yêu cầu gửi về email info@dtvietnam.com.

6. Phương tiện tiếp cận và chỉnh sửa dữ liệu
Khách hàng có thể liên hệ Email info@dtvietnam.com hoặc Hotline 0833 83 11 83 để yêu cầu xem lại, chỉnh sửa hoặc xóa dữ liệu cá nhân của mình."""

THANH_TOAN_FULL = """Có 3 hình thức thanh toán: tiền mặt tại KCN Đắc Lộc, COD khi nhận hàng, hoặc chuyển khoản trước.

Cách 3: Chuyển khoản trước:
- Chủ tài khoản: Công ty Cổ phần DT Food
- Số tài khoản: 114808088888 — Ngân hàng Vietinbank — CN Khánh Hòa
- Nội dung chuyển khoản ghi SĐT hoặc Số đơn hàng."""


@pytest.fixture()
def policy_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    (data_dir / "bot_identity.json").write_text(
        json.dumps({"brand_name": "DT Food", "hotline": "0833 83 11 83", "greeting_text": ""}, ensure_ascii=False),
        encoding="utf-8",
    )
    (data_dir / "company_profile.json").write_text(
        json.dumps({"ten_phap_nhan": "Công ty Cổ phần DT Food", "mst": "4201794039"}, ensure_ascii=False),
        encoding="utf-8",
    )
    (data_dir / "promotions.json").write_text(
        json.dumps(cfg.normalize_promotions_payload({}), ensure_ascii=False),
        encoding="utf-8",
    )
    monkeypatch.setattr(cfg, "DATA_DIR", data_dir)

    db = Database(db_path=tmp_path / "test_policy.db")

    monkeypatch.setattr(main_mod, "db", db)
    monkeypatch.setattr(main_mod, "engine", ChatEngine(db))
    monkeypatch.setattr(cfg.settings, "admin_password", "")
    monkeypatch.setattr(cfg.settings, "llm_mode", "offline")

    client = TestClient(main_mod.app)
    try:
        yield client, data_dir
    finally:
        client.close()


def test_extract_policy_excerpt_targets_matching_clauses():
    ex_ship, draft_ship = extract_policy_excerpt(
        LONG_VAN_CHUYEN,
        normalize_text("Khi giao hàng có kèm hóa đơn tài chính hay phiếu xuất kho không?"),
    )
    assert "hóa đơn tài chính" in ex_ship.lower()
    assert len(ex_ship) <= 700
    assert len(draft_ship) <= 420

    ex_priv, _ = extract_policy_excerpt(
        LONG_BAO_MAT,
        normalize_text("Làm sao để xóa thông tin cá nhân của tôi?"),
    )
    assert "xóa" in ex_priv.lower()
    assert "info@dtvietnam.com" in ex_priv or "0833 83 11 83" in ex_priv


def test_general_payment_question_answers_all_payment_methods():
    content = (
        "Shop nhận 2 hình thức thanh toán: tiền mặt trực tiếp tại trụ sở, "
        "thanh toán khi nhận hàng (COD), hoặc chuyển khoản trước khi giao hàng.\n"
        "Cách 1: Thanh toán tiền mặt trực tiếp tại trụ sở Công ty Cổ phần DT Food.\n\n"
        "Cách 2: Thanh toán khi nhận hàng (COD).\n\n"
        "Cách 3: Chuyển khoản trước, sau đó công ty tiến hành giao hàng."
    )
    excerpt, draft = extract_policy_excerpt(
        content,
        normalize_text("Shop nhận thanh toán bằng những cách nào vậy em"),
    )

    assert "tiền mặt trực tiếp" in excerpt
    assert "COD" in excerpt
    assert "chuyển khoản trước" in excerpt
    assert "tiền mặt trực tiếp" in draft
    assert "COD" in draft
    assert "chuyển khoản trước" in draft


def test_general_payment_question_collects_all_numbered_sections():
    content = (
        "Có 3 hình thức thanh toán để khách hàng lựa chọn thuận tiện và phù hợp nhất:\n\n"
        "Cách 1: Thanh toán tiền mặt trực tiếp tại trụ sở Công ty Cổ phần DT Food "
        "(KCN Đắc Lộc, P. Bắc Nha Trang, Khánh Hòa). Khách hàng mua trực tiếp tại địa điểm kinh doanh.\n\n"
        "Cách 2: Thanh toán khi nhận hàng (COD). Khách hàng nhận và kiểm tra hàng tại nhà.\n\n"
        "Cách 3: Chuyển khoản trước, sau đó công ty tiến hành giao hàng theo thỏa thuận hoặc hợp đồng:\n"
        "- Số tài khoản: 114808088888 — Ngân hàng Vietinbank — CN Khánh Hòa\n\n"
        "Đối với khách hàng mua số lượng lớn, vui lòng liên hệ PKD."
    )
    excerpt, draft = extract_policy_excerpt(
        content,
        normalize_text("Shop nhận thanh toán bằng những cách nào vậy em"),
    )

    assert "Cách 1:" in excerpt and "Cách 2:" in excerpt and "Cách 3:" in excerpt
    assert "114808088888" in excerpt
    assert "tiền mặt trực tiếp" in draft
    assert "P. Bắc Nha Trang" in draft
    assert "COD" in draft
    assert "Chuyển khoản trước" in draft


def test_index_html_policy_listeners_are_wired_to_policy_groups_host():
    html = (Path(__file__).resolve().parent.parent / "static" / "index.html").read_text(encoding="utf-8")
    assert 'id="policyGroupsHost"' in html
    assert "policyAccordion" not in html
    assert 'document.getElementById("policyGroupsHost")' in html
    assert 'input[data-pol-toggle]' in html
    assert 'textarea[data-pol-input]' in html


def test_policies_api_roundtrip_and_shipping_sync(policy_client):
    client, _ = policy_client
    r_get = client.get("/api/policies")
    assert r_get.status_code == 200
    body = r_get.json()
    assert len(body["policies"]) == 8
    assert all(not item["enabled"] for item in body["policies"].values())

    payload = {
        "policies": {
            "thanh_toan": {"enabled": True, "content": THANH_TOAN_FULL},
            "van_chuyen": {"enabled": True, "content": LONG_VAN_CHUYEN},
            "bao_mat": {"enabled": True, "content": LONG_BAO_MAT},
            "doi_tra": {"enabled": False, "content": ""},
        }
    }
    r_put = client.put("/api/policies", json=payload)
    assert r_put.status_code == 200
    saved = r_put.json()["policies"]
    assert saved["thanh_toan"]["enabled"] is True
    assert "114808088888" in saved["thanh_toan"]["content"]
    assert saved["doi_tra"]["enabled"] is False

    promo = client.get("/api/promotions").json()
    assert promo["shipping_policy"]["status"] == "active"
    assert "24h" in promo["shipping_policy"]["note"]


def test_policy_routing_active_vs_disabled_and_no_mst_hijack(policy_client):
    from app.agent_tools import AgentToolExecutor
    from app.guardrails import detect_policy_query
    from app.pricing import normalize_text

    client, _ = policy_client
    db = main_mod.db
    client.put(
        "/api/policies",
        json={
            "policies": {
                "thanh_toan": {"enabled": True, "content": THANH_TOAN_FULL},
                "van_chuyen": {"enabled": True, "content": LONG_VAN_CHUYEN},
                "bao_mat": {"enabled": True, "content": LONG_BAO_MAT},
                "chu_quan": {
                    "enabled": True,
                    "content": "Đã thông báo Bộ Công Thương. Pháp nhân: Công ty Cổ phần DT Food — MST: 4201794039.",
                },
                "doi_tra": {"enabled": False, "content": ""},
                "bao_hanh": {"enabled": False, "content": ""},
                "kiem_hang": {"enabled": False, "content": ""},
            }
        },
    )
    policies_cfg = cfg.load_policies()
    identity = cfg.load_bot_identity()
    profile = cfg.load_company_profile()
    ex = AgentToolExecutor(
        db=db, user_id="u_pol", channel="web", session=db.get_session("u_pol"), turn_id=1,
        identity=identity, company_profile=profile, promotions=cfg.load_promotions(),
        policies_cfg=policies_cfg, products=[], qa_list=[], dry_run=True,
    )

    r_pay = ex.execute("lookup_knowledge", {"query": "Cho xin STK chuyển khoản trước?", "topic": "payment"})
    assert r_pay["found"] is True and "114808088888" in r_pay["facts"]

    r_doc = ex.execute("lookup_knowledge", {"query": "Khi giao hàng có kèm hóa đơn tài chính hay phiếu xuất kho không?", "topic": "shipping"})
    assert r_doc["found"] is True and "hóa đơn tài chính" in r_doc["facts"].lower()

    r_dmg = ex.execute("lookup_knowledge", {"query": "Hàng bị hư hỏng trong quá trình vận chuyển thì ai xử lý?"})
    assert r_dmg["found"] is True and "đối tác vận chuyển" in r_dmg["facts"].lower()

    r_ret = ex.execute("lookup_knowledge", {"query": "Mua về không hợp muốn đổi trả hoàn tiền thì sao?"})
    assert r_ret["found"] is True and "0833 83 11 83" in r_ret["facts"] and "14 ngày" not in r_ret["facts"]

    r_mst = ex.execute("lookup_knowledge", {"query": "mã số thuế công ty là gì"})
    assert r_mst["found"] is True and "4201794039" in r_mst["facts"]

    pol_code = detect_policy_query("cho xin voucher code nha shop", normalize_text("cho xin voucher code nha shop"), policies_cfg, identity)
    assert pol_code is None or pol_code["key"] != "thanh_toan"


def test_empty_shell_disabled_policies_never_leak_dt_data(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from app.guardrails import detect_policy_query
    from app.pricing import normalize_text

    data_dir = tmp_path / "empty_data"
    data_dir.mkdir(parents=True, exist_ok=True)
    (data_dir / "bot_identity.json").write_text(
        json.dumps({"brand_name": "", "hotline": "", "greeting_text": ""}, ensure_ascii=False),
        encoding="utf-8",
    )
    (data_dir / "company_profile.json").write_text("{}", encoding="utf-8")
    (data_dir / "promotions.json").write_text(
        json.dumps(cfg.normalize_promotions_payload({}), ensure_ascii=False),
        encoding="utf-8",
    )
    monkeypatch.setattr(cfg, "DATA_DIR", data_dir)
    policies_cfg = cfg.load_policies()
    identity = cfg.load_bot_identity()
    for msg in (
        "Đổi trả hoàn tiền sao shop?",
        "Chính sách bảo hành thế nào?",
        "Cho mình xem kiểm hàng trước khi trả tiền",
        "Chuyển khoản STK nào shop?",
    ):
        pol = detect_policy_query(msg, normalize_text(msg), policies_cfg, identity)
        assert pol is not None and pol["enabled"] is False
        assert "0833" not in pol["reply"]
        assert "114808088888" not in pol["reply"]
        assert "DT Food" not in pol["reply"]
