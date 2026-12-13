"""Kiểm thử xuất CSV toàn bộ Kho sản phẩm (SKU) với môi trường cô lập."""

from __future__ import annotations

import csv
import io
import json

from tests.test_end_to_end import isolated_env  # noqa: F401


def test_products_export_csv_is_utf8_bom_full_inventory_and_preserves_lists(isolated_env):
    client, db, _ = isolated_env
    db.upsert_products(
        [
            {
                "sku": "SKU-B",
                "stt": 2,
                "barcode": "8930000000002",
                "name": "Rong nho tách nước",
                "brand": "Okinawa",
                "category": "Rong nho",
                "retail_price": 85000,
                "retail_price_no_vat": 0,
                "target_users": ["người ăn chay", "gia đình"],
                "synonyms": ["rong nho 100g", "sea grapes"],
                "buy_url": "https://example.test/rong-nho",
                "notes": "Dùng thử, vị tự nhiên",
            },
            {
                "sku": "SKU-A",
                "stt": 1,
                "barcode": "8930000000001",
                "name": "Yến chưng đường phèn",
                "brand": "DTNest",
                "category": "Yến sào",
                "retail_price": 45000,
                "target_users": ["người lớn"],
                "synonyms": ["yến hũ", "yến chưng"],
            },
        ]
    )

    response = client.get("/api/products/export-csv", params={"q": "SKU-A"})
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/csv")
    assert 'attachment; filename="products_sku_dt_food.csv"' in response.headers["content-disposition"]
    assert response.content.startswith(b"\xef\xbb\xbf")

    decoded = response.content.decode("utf-8-sig")
    rows = list(csv.DictReader(io.StringIO(decoded)))
    assert [row["sku"] for row in rows] == ["SKU-A", "SKU-B"]
    assert len(rows) == 2, "Export luôn lấy toàn bộ kho, không áp dụng query/filter của bảng SKU"
    assert rows[0]["name"] == "Yến chưng đường phèn"
    assert rows[1]["notes"] == "Dùng thử, vị tự nhiên"
    assert json.loads(rows[1]["target_users"]) == ["người ăn chay", "gia đình"]
    assert json.loads(rows[1]["synonyms"]) == ["rong nho 100g", "sea grapes"]
    assert rows[1]["retail_price"] == "85000"
