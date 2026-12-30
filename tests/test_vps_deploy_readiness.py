"""TDD tests for DT Lab VPS Docker readiness (/state persistence, clean seed, offline price/order, dtlab/ profile)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest


def test_state_dir_bootstrap_copies_defaults_once_and_never_overwrites(tmp_path):
    from app.config import SEED_DATA_DIR, bootstrap_state_data

    state_dir = tmp_path / "state"
    state_dir.mkdir()

    data_dir = bootstrap_state_data(state_dir, SEED_DATA_DIR)
    assert data_dir == state_dir / "data"
    assert (data_dir / "prompts").is_dir()
    assert (data_dir / "bot_identity.json").is_file()
    assert (data_dir / "promotions.json").is_file()

    # Mutate file inside /state/data -> subsequent bootstrap must NOT overwrite user edits
    id_file = data_dir / "bot_identity.json"
    edited = json.loads(id_file.read_text(encoding="utf-8"))
    edited["short_name"] = "DT Custom VPS"
    id_file.write_text(json.dumps(edited, ensure_ascii=False), encoding="utf-8")

    bootstrap_state_data(state_dir, SEED_DATA_DIR)
    after = json.loads(id_file.read_text(encoding="utf-8"))
    assert after["short_name"] == "DT Custom VPS"


def test_settings_defaults_db_path_to_state_dir_when_active(tmp_path, monkeypatch):
    import app.config as cfg

    state_dir = tmp_path / "vps_state"
    state_dir.mkdir()
    monkeypatch.setenv("DT_STATE_DIR", str(state_dir))
    monkeypatch.delenv("DB_PATH", raising=False)

    assert cfg.resolve_state_dir() == state_dir
    s = cfg.Settings()
    assert s.db_path == state_dir / "dt_chatbot.db"


def test_seed_files_are_clean_and_have_no_pii_or_secrets():
    import re
    from app.config import SEED_DATA_DIR

    p_file = SEED_DATA_DIR / "seed_products.json"
    q_file = SEED_DATA_DIR / "seed_qa.json"
    assert p_file.is_file() and q_file.is_file()

    prods = json.loads(p_file.read_text(encoding="utf-8"))
    qas = json.loads(q_file.read_text(encoding="utf-8"))
    assert len(prods) >= 40
    assert len(qas) >= 100
    assert all(p.get("sku") and p.get("name") for p in prods)
    assert all(q.get("question") and q.get("answer") for q in qas)

    raw_blob = p_file.read_text(encoding="utf-8") + "\n" + q_file.read_text(encoding="utf-8")
    assert not re.search(r"\b(?:sk-|gsk_|EAA[A-Za-z0-9]{10,}|BEGIN\s+PRIVATE\s+KEY)\b", raw_blob)
    assert "0336155495" not in raw_blob  # No personal test phone numbers


def test_seed_from_json_if_empty_populates_once_and_preserves_edits(tmp_path):
    from app.config import SEED_DATA_DIR
    from app.database import Database

    db = Database(tmp_path / "vps_seed.db")
    assert db.count_products() == 0
    assert db.count_qa() == 0

    seeded1 = db.seed_from_json_if_empty(
        SEED_DATA_DIR / "seed_products.json",
        SEED_DATA_DIR / "seed_qa.json",
    )
    assert seeded1["products"] >= 40
    assert seeded1["qa"] >= 100
    assert db.count_products() == seeded1["products"]
    assert db.count_qa() == seeded1["qa"]

    # Mutate one SKU price -> re-running seed must do nothing and preserve the edited price
    first_prod = db.get_all_products()[0]
    sku = first_prod["sku"]
    db.upsert_product({**first_prod, "retail_price": 999000})

    seeded2 = db.seed_from_json_if_empty(
        SEED_DATA_DIR / "seed_products.json",
        SEED_DATA_DIR / "seed_qa.json",
    )
    assert seeded2 == {"products": 0, "qa": 0}
    assert db.get_product_by_sku(sku)["retail_price"] == 999000


def test_offline_mode_answers_vietnamese_price_query_and_completes_2step_order(tmp_path, monkeypatch):
    import asyncio
    from app.config import SEED_DATA_DIR, settings
    from app.dashboard import dashboard_summary
    from app.database import Database
    from app.engine import ChatEngine

    monkeypatch.setattr(settings, "llm_mode", "offline")
    db = Database(tmp_path / "offline_vps.db")
    db.seed_from_json_if_empty(
        SEED_DATA_DIR / "seed_products.json",
        SEED_DATA_DIR / "seed_qa.json",
    )
    engine = ChatEngine(db)

    # 1. Ask price in natural Vietnamese (no SKU code) -> must return real DB prices, NOT "tạm bận"
    r_price = asyncio.run(engine.chat("vps_demo_u1", "yến chưng đường phèn giá bao nhiêu em", channel="web"))
    assert "41.000đ" in r_price["reply"] or "50.000đ" in r_price["reply"]
    assert "tạm bận" not in r_price["reply"].lower()

    # 2. Place a test order offline -> returns 2-step order summary awaiting confirmation
    r_draft = asyncio.run(
        engine.chat(
            "vps_demo_u1",
            "đặt 2 hũ KN-YDP70, tên Nguyễn Văn A, sđt 0901234567, địa chỉ 12 Trần Phú, Nha Trang",
            channel="web",
        )
    )
    assert "82.000đ" in r_draft["reply"]
    assert "xác nhận" in r_draft["reply"].lower()
    assert r_draft.get("order_saved") is None

    # 3. Confirm -> saves real order in SQLite & Dashboard reflects 82.000đ immediately
    r_confirm = asyncio.run(engine.chat("vps_demo_u1", "xác nhận", channel="web"))
    assert r_confirm.get("order_saved") is not None
    orders = db.list_orders()
    assert len(orders) == 1
    assert orders[0]["total_price"] == 82000
    assert dashboard_summary(db, 7)["order_value"] == 82000


def test_dtlab_docker_profile_matches_vps_template():
    import re

    root = Path(__file__).resolve().parent.parent
    dtlab_dir = root / "dtlab"
    assert sorted(p.name for p in dtlab_dir.iterdir()) == [".dockerignore", "Dockerfile", "compose.yaml"]
    assert not (root / "Local-Docker").exists()

    df = (dtlab_dir / "Dockerfile").read_text(encoding="utf-8")
    assert 'FROM dtlab-runtime:py312-1' in df
    assert 'LABEL vn.upbase.lab="2a"' in df
    ver_m = re.search(r'LABEL vn\.upbase\.version="([^"]+)"', df)
    assert ver_m and re.fullmatch(r"[A-Za-z0-9._-]{1,32}", ver_m.group(1))
    assert ver_m.group(1) != "v1"
    assert 'CMD ["dt-start"]' in df

    comp = (dtlab_dir / "compose.yaml").read_text(encoding="utf-8")
    for required in (
        'image: dtb-2a:lab',
        'user: "24003:24003"',
        'network_mode: "none"',
        'read_only: true',
        'cpus: 0.40',
        'mem_limit: 168m',
        'pids_limit: 64',
        'cap_drop: [ALL]',
        'security_opt: ["no-new-privileges:true"]',
    ):
        assert required in comp

    ign = [ln.strip() for ln in (dtlab_dir / ".dockerignore").read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert ign == ["*", "!release.txt", "!Dockerfile"]


def test_admin_frontend_throttles_api_concurrency_and_retries_transient_502():
    root = Path(__file__).resolve().parent.parent
    html = (root / "static" / "index.html").read_text(encoding="utf-8")
    assert "const MAX_CONCURRENT_API = 2;" in html
    assert "resp.status === 502 || resp.status === 503 || resp.status === 504" in html
    assert 'window.addEventListener("load"' in html
    assert "_dashboardScriptRetried" in html




