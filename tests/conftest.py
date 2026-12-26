"""Cách ly tuyệt đối DB thật, .env thật, mạng live và Google Sheets trong mọi bài chạy pytest."""

from __future__ import annotations

import atexit
import os
import shutil
import sys
import tempfile
from pathlib import Path

import httpx
import pytest

import app.config as cfg
import app.sheets_sync as sheets_sync

_PYTEST_SESSION_ROOT = Path(tempfile.mkdtemp(prefix="dt_pytest_"))
_SESSION_EMPTY_ENV = _PYTEST_SESSION_ROOT / "_pytest_session.env"
_SESSION_EMPTY_ENV.write_text("LLM_MODE=offline\n", encoding="utf-8")
_SESSION_DB_PATH = _PYTEST_SESSION_ROOT / "session_default.db"
_SESSION_NO_CREDS = _PYTEST_SESSION_ROOT / "_no_live_credentials.json"

# Xóa toàn bộ biến đã nạp từ .env thật lúc import app.config trước khi bất kỳ test nào import app.main.
for _env_key in set(cfg.ALLOWED_ENV_KEYS) | {
    "ADMIN_PASSWORD",
    "CHAT_API_KEY",
    "DB_PATH",
    "PROMPT_VERSION_FILE",
    "APP_HOST",
    "APP_PORT",
}:
    os.environ.pop(_env_key, None)

cfg.ENV_PATH = _SESSION_EMPTY_ENV
os.environ["DB_PATH"] = str(_SESSION_DB_PATH)
os.environ["LLM_MODE"] = "offline"
os.environ["GSHEET_ID"] = ""
os.environ["GSHEET_CREDS_PATH"] = str(_SESSION_NO_CREDS)
cfg.settings.reload()


def _cleanup_session_dir() -> None:
    shutil.rmtree(_PYTEST_SESSION_ROOT, ignore_errors=True)


atexit.register(_cleanup_session_dir)


def _block_live_gsheet(*args, **kwargs):
    raise RuntimeError(
        "Chặn gọi Google Sheets API thật trong pytest; hãy mock sync_order_to_sheet / sync_support_to_sheet."
    )


_REAL_ASYNC_SEND = httpx.AsyncClient.send


async def _guarded_async_send(self: httpx.AsyncClient, request: httpx.Request, *args, **kwargs):
    transport = getattr(self, "_transport", None)
    if isinstance(transport, (httpx.MockTransport, httpx.ASGITransport)):
        return await _REAL_ASYNC_SEND(self, request, *args, **kwargs)
    raise RuntimeError(
        f"Chặn gọi mạng thật trong pytest ({request.method} {request.url}); hãy mock httpx hoặc dùng MockTransport."
    )


def _reset_runtime_singletons() -> None:
    agent_mod = sys.modules.get("app.agent_core")
    if agent_mod is not None:
        if hasattr(agent_mod, "clear_agent_cooldowns"):
            agent_mod.clear_agent_cooldowns()
        if hasattr(agent_mod, "clear_agent_l2_cache"):
            agent_mod.clear_agent_l2_cache()
    llm_mod = sys.modules.get("app.llm_client")
    if llm_mod is not None and hasattr(llm_mod, "clear_llm_cache"):
        llm_mod.clear_llm_cache()
    cfg._JSON_FILE_CACHE.clear()
    rag_mod = sys.modules.get("app.qa_rag")
    if rag_mod is not None:
        rag_mod._RAG_INDEX_CACHE.clear()
        rag_mod._MEM_VEC_CACHE.clear()
    pimg_mod = sys.modules.get("app.product_images")
    if pimg_mod is not None:
        pimg_mod._IMAGE_URL_CACHE.clear()
    sheets_sync._clear_sync_error()
    sheets_sync.clear_gsheet_cache()
    main_mod = sys.modules.get("app.main")
    if main_mod is not None:
        for attr in ("_auth_fail_limiter", "_chat_rate_limiter"):
            limiter = getattr(main_mod, attr, None)
            if limiter is not None and hasattr(limiter, "_hits"):
                limiter._hits.clear()
        deduper = getattr(main_mod, "_webhook_deduper", None)
        if deduper is not None and hasattr(deduper, "_seen"):
            deduper._seen.clear()


@pytest.fixture(autouse=True)
def _isolate_pytest_runtime(tmp_path: Path):
    """Khóa offline, cô lập .env/DB/GSheet/httpx và khôi phục state sau monkeypatch của test."""
    orig_env = dict(os.environ)
    orig_settings = dict(cfg.settings.__dict__)

    empty_env = tmp_path / "_pytest_empty.env"
    empty_env.write_text("LLM_MODE=offline\n", encoding="utf-8")
    no_creds = tmp_path / "_no_live_credentials.json"

    try:
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(cfg, "ENV_PATH", empty_env)
            mp.setenv("DB_PATH", str(_SESSION_DB_PATH))
            mp.setenv("LLM_MODE", "offline")
            mp.setenv("GSHEET_ID", "")
            mp.setenv("GSHEET_CREDS_PATH", str(no_creds))
            mp.setattr(cfg.settings, "llm_mode", "offline")
            mp.setattr(cfg.settings, "gsheet_id", "")
            mp.setattr(cfg.settings, "gsheet_creds_path", no_creds)
            mp.setattr(sheets_sync, "_get_worksheet", _block_live_gsheet)
            mp.setattr(httpx.AsyncClient, "send", _guarded_async_send)
            _reset_runtime_singletons()
            yield
    finally:
        _reset_runtime_singletons()
        os.environ.clear()
        os.environ.update(orig_env)
        cfg.settings.__dict__.clear()
        cfg.settings.__dict__.update(orig_settings)
