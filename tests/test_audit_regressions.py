"""Regression tests for pure-code cleanup rounds (0 live AI API calls)."""

from __future__ import annotations

import asyncio
import sqlite3

import httpx
import pytest

import app.config as cfg
import app.qa_rag as qa_rag
from app.database import Database


def test_database_connect_closes_connection_on_exit(tmp_path):
    """Mục 6: `with db._connect() as conn:` phải đóng hẳn SQLite handle khi thoát."""
    db = Database(tmp_path / "close_check.db")
    with db._connect() as conn:
        assert conn.execute("SELECT 1").fetchone()[0] == 1
    with pytest.raises(sqlite3.ProgrammingError):
        conn.execute("SELECT 1")


def test_qa_rag_closes_sqlite_connection(tmp_path, monkeypatch):
    """Mục 6: `_load_or_sync_vectors` phải đóng SQLite connection sau khi đồng bộ."""
    db = Database(tmp_path / "rag_close.db")
    opened: list[sqlite3.Connection] = []
    real_connect = sqlite3.connect

    def spy_connect(*args, **kwargs):
        conn = real_connect(*args, **kwargs)
        opened.append(conn)
        return conn

    monkeypatch.setattr(qa_rag.sqlite3, "connect", spy_connect)
    qa_list = [{"id": "Q1", "question": "Yến sào có đường không?", "answer": "Có dòng không đường."}]
    vecs = qa_rag._load_or_sync_vectors(qa_list, db_path=db.db_path)
    assert "Q1" in vecs
    assert len(opened) == 1
    with pytest.raises(sqlite3.ProgrammingError):
        opened[0].execute("SELECT 1")


def test_conftest_blocks_live_network_and_isolates_env():
    """Mục 11: pytest mặc định phải khóa offline, cô lập ENV_PATH/DB_PATH và chặn httpx thật."""
    assert cfg.settings.llm_mode == "offline"
    assert cfg.ENV_PATH != cfg.BASE_DIR / ".env"
    cfg.settings.reload()
    assert cfg.settings.db_path != cfg.BASE_DIR / "dt_chatbot.db"
    assert cfg.settings.llm_mode == "offline"

    async def _try_live_get():
        async with httpx.AsyncClient() as client:
            await client.get("https://example.com")

    with pytest.raises(RuntimeError, match="pytest"):
        asyncio.run(_try_live_get())
