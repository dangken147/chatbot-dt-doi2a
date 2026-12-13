"""Kiểm thử API Khuyến mãi: validation schema, tương thích ngược & nhập/xuất CSV 2 quy tắc."""

from __future__ import annotations

from tests.test_end_to_end import isolated_env  # noqa: F401


def test_put_promotions_keeps_partial_payload_compat(isolated_env):
    client, _, _ = isolated_env
    res = client.put(
        "/api/promotions",
        json={
            "currency": "VNĐ",
            "allow_stacking": False,
            "shipping_policy": {"status": "active", "note": "Đồng giá ship 25.000đ toàn quốc"},
        },
    )
    assert res.status_code == 200
    body = res.json()
    assert body["shipping_policy"]["note"] == "Đồng giá ship 25.000đ toàn quốc"
    assert body["promo_rules_demo"]["buy_x_get_y"]["enabled"] is False
    assert body["promo_rules_demo"]["order_threshold_discount"]["enabled"] is False
    assert body["promo_rules_demo"]["default_live_retail_promo"]["enabled"] is False


def test_put_promotions_rejects_invalid_enabled_numbers(isolated_env):
    client, _, _ = isolated_env
    bad_bxy = client.put(
        "/api/promotions",
        json={
            "allow_stacking": False,
            "promo_rules_demo": {
                "buy_x_get_y": {"enabled": True, "buy_qty": 0, "free_qty": 1},
            },
        },
    )
    assert bad_bxy.status_code == 400

    bad_otd = client.put(
        "/api/promotions",
        json={
            "allow_stacking": False,
            "promo_rules_demo": {
                "order_threshold_discount": {"enabled": True, "min_subtotal": 50000, "discount_amount": 0},
            },
        },
    )
    assert bad_otd.status_code == 400


def test_promotions_csv_template_import_export_and_pricing_sync(isolated_env):
    client, _, _ = isolated_env

    # Tạo sẵn ghi chú ship để xác nhận import CSV thiếu cột ghi chú không làm mất dữ liệu cũ
    assert (
        client.put(
            "/api/promotions",
            json={
                "allow_stacking": False,
                "shipping_policy": {"status": "active", "note": "Freeship đơn từ 500k"},
                "promo_rules_demo": {
                    "default_live_retail_promo": {"enabled": False, "note": "Áp dụng đến hết tháng"},
                },
            },
        ).status_code
        == 200
    )

    tpl = client.get("/api/promotions/template-csv")
    assert tpl.status_code == 200
    assert tpl.text.startswith("\ufeff")
    assert "buy_x_get_y" in tpl.text
    assert "order_threshold_discount" in tpl.text

    # Import CSV chuẩn Excel Việt (dấu ';', tiếng Việt 'có', bỏ qua cột ghi chú)
    csv_semicolon = (
        "\ufeffrule_type;enabled;param_1;param_2;allow_stacking\n"
        "buy_x_get_y;có;2;1;true\n"
        "order_threshold_discount;bật;50000;10000;true\n"
    ).encode("utf-8")
    imp = client.post(
        "/api/promotions/import-csv",
        files={"file": ("khuyen_mai.csv", csv_semicolon, "text/csv")},
    )
    assert imp.status_code == 200, imp.text
    promo = imp.json()["promotions"]
    assert promo["allow_stacking"] is True
    assert promo["promo_rules_demo"]["buy_x_get_y"]["enabled"] is True
    assert promo["promo_rules_demo"]["buy_x_get_y"]["buy_qty"] == 2
    assert promo["promo_rules_demo"]["buy_x_get_y"]["free_qty"] == 1
    assert promo["promo_rules_demo"]["order_threshold_discount"]["enabled"] is True
    assert promo["promo_rules_demo"]["order_threshold_discount"]["min_subtotal"] == 50000
    assert promo["promo_rules_demo"]["order_threshold_discount"]["discount_amount"] == 10000
    assert promo["shipping_policy"]["note"] == "Freeship đơn từ 500k"
    assert promo["promo_rules_demo"]["default_live_retail_promo"]["note"] == "Áp dụng đến hết tháng"

    # Bot tính giá nóng ngay theo cấu hình vừa nhập CSV (2*22k + 1*42k cộng dồn -> 76.000đ)
    chat = client.post(
        "/api/chat",
        json={"user_id": "promo_csv_test", "message": "2 món 22k + 1 món 42k tính sao?", "dry_run": True},
    )
    assert chat.status_code == 200
    assert "76.000đ" in chat.json()["reply"]

    # Export CSV phản ánh đúng cấu hình đang chạy
    exp = client.get("/api/promotions/export-csv")
    assert exp.status_code == 200
    assert "buy_x_get_y,true,2,1,true" in exp.text
    assert "order_threshold_discount,true,50000,10000,true" in exp.text


def test_promotions_csv_import_rejects_invalid_and_keeps_state(isolated_env):
    client, _, _ = isolated_env
    assert (
        client.put(
            "/api/promotions",
            json={
                "allow_stacking": False,
                "shipping_policy": {"status": "active", "note": "Giữ nguyên ghi chú"},
            },
        ).status_code
        == 200
    )

    bad_cases = [
        b"",
        b"rule_type,enabled,param_1,param_2\nunknown_rule,true,2,1\n",
        b"rule_type,enabled,param_1,param_2\nbuy_x_get_y,true,0,1\n",
        b"rule_type,enabled,param_1,param_2\nbuy_x_get_y,true,abc,1\n",
        b"rule_type,enabled,param_1,param_2\nbuy_x_get_y,true,2,1\nbuy_x_get_y,false,3,1\n",
    ]
    for raw in bad_cases:
        res = client.post(
            "/api/promotions/import-csv",
            files={"file": ("bad.csv", raw, "text/csv")},
        )
        assert res.status_code == 400

    # Dữ liệu trước đó vẫn nguyên vẹn
    current = client.get("/api/promotions").json()
    assert current["shipping_policy"]["note"] == "Giữ nguyên ghi chú"


def test_index_html_contains_tab_promo_controls_and_csv_endpoints(isolated_env):
    client, _, _ = isolated_env
    res = client.get("/")
    assert res.status_code == 200
    html = res.text
    for marker in (
        "promoStatStatus",
        "promoStatCount",
        "promoStatMethod",
        "promoBxyBody",
        "promoOtdBody",
        "promoPreview",
        "promoCsvFile",
        "importPromotionsCsv",
        "/api/promotions/template-csv",
        "/api/promotions/export-csv",
        "/api/promotions/import-csv",
    ):
        assert marker in html

