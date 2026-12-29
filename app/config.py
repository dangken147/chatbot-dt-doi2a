"""Cấu hình trung tâm, đọc/lưu nóng .env, danh tính thương hiệu, Prompt phiên bản & Khuyến mãi."""

from __future__ import annotations

import copy
import csv
import io
import json
import logging
import os
import re
import shutil
import sys
import tempfile
import threading
import unicodedata
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from dotenv import load_dotenv

logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent.parent
SEED_DATA_DIR = BASE_DIR / "data"
STATIC_DIR = BASE_DIR / "static"

_STATE_BOOTSTRAP_FILES = (
    "bot_identity.json",
    "company_profile.json",
    "promotions.json",
    "policies.json",
    "region_rules.json",
)


def resolve_state_dir() -> Path | None:
    """Nhận diện thư mục ghi bền vững (/state trên VPS DT Lab hoặc DT_STATE_DIR); trả None khi chạy local."""
    override = os.getenv("DT_STATE_DIR", "").strip()
    if override:
        p = Path(override)
        if p.is_dir() and os.access(p, os.W_OK):
            return p
        return None
    if os.name != "nt":
        vps_state = Path("/state")
        if vps_state.is_dir() and os.access(vps_state, os.W_OK):
            return vps_state
    return None


def bootstrap_state_data(state_dir: Path, seed_dir: Path) -> Path:
    """Chuẩn bị state_dir/data cho container read_only: true (chỉ copy file mặc định nếu chưa có)."""
    data_dir = state_dir / "data"
    (data_dir / "prompts").mkdir(parents=True, exist_ok=True)
    for fname in _STATE_BOOTSTRAP_FILES:
        src = seed_dir / fname
        dst = data_dir / fname
        if src.is_file() and not dst.exists():
            shutil.copy2(src, dst)
    return data_dir


_ACTIVE_STATE_DIR = resolve_state_dir()
if _ACTIVE_STATE_DIR is not None:
    DATA_DIR = bootstrap_state_data(_ACTIVE_STATE_DIR, SEED_DATA_DIR)
    ENV_PATH = _ACTIVE_STATE_DIR / ".env"
else:
    DATA_DIR = SEED_DATA_DIR
    ENV_PATH = BASE_DIR / ".env"
PROMPTS_DIR = DATA_DIR / "prompts"

load_dotenv(ENV_PATH)

ALLOWED_ENV_KEYS = {
    "LLM_MODE",
    "LLM_PRIMARY_PROVIDER",
    "LLM_FALLBACK_ENABLED",
    "LLM_BASE_URL",
    "LLM_API_KEY",
    "LLM_MODEL",
    "LLM_BACKUP_BASE_URL",
    "LLM_BACKUP_API_KEY",
    "LLM_BACKUP_MODEL",
    "LLM_AGENT_MODEL",
    "LLM_FALLBACK_MODEL",
    "LLM_AGENT_PRIMARY_TIMEOUT_SEC",
    "LLM_AGENT_FALLBACK_TIMEOUT_SEC",
    "WEBHOOK_DEBOUNCE_SEC",
    "WEBHOOK_DEBOUNCE_MAX_SEC",
    "UPBASE_BASE_URL",
    "UPBASE_API_KEY",
    "VISION_PROVIDER",
    "VISION_MODEL",
    "VISION_BASE_URL",
    "VISION_API_KEY",
    "LLM_TIMEOUT_SEC",
    "LLM_CACHE_TTL_SEC",
    "COMPACT_AFTER_MESSAGES",
    "COMPACT_KEEP_RECENT",
    "META_VERIFY_TOKEN",
    "META_PAGE_ACCESS_TOKEN",
    "META_APP_SECRET",
    "ZALO_BOT_TOKEN",
    "ZALO_BOT_WEBHOOK_SECRET",
    "ZALO_BOT_WEBHOOK_URL",
    "GSHEET_ID",
    "GSHEET_CREDS_PATH",
    "PROMPT_VERSION_FILE",
    "CHAT_API_KEY",
}

SECRET_ENV_KEYS = {
    "LLM_API_KEY",
    "LLM_BACKUP_API_KEY",
    "UPBASE_API_KEY",
    "META_PAGE_ACCESS_TOKEN",
    "META_APP_SECRET",
    "VISION_API_KEY",
    "ZALO_BOT_TOKEN",
    "ZALO_BOT_WEBHOOK_SECRET",
    "CHAT_API_KEY",
}


def _atomic_write_text(path: Path, content: str) -> None:
    """Ghi file nguyên tử qua tệp tạm cùng thư mục + os.replace để tránh hỏng file khi ghi đồng thời."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=str(path.parent),
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as fh:
            tmp_path = fh.name
            fh.write(content)
            fh.flush()
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
        raise


def _safe_float_env(name: str, default: float, lo: float, hi: float) -> float:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        val = float(raw)
    except ValueError:
        return default
    return max(lo, min(hi, val))


def _safe_int_env(name: str, default: int, lo: int, hi: int) -> int:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        val = int(raw)
    except ValueError:
        return default
    return max(lo, min(hi, val))


def mask_secret(value: str) -> str:
    """Che khóa bí mật trước khi gửi ra giao diện quản trị local."""
    v = (value or "").strip()
    if not v:
        return ""
    if len(v) <= 8:
        return "••••"
    return f"{v[:4]}••••{v[-4:]}"


def is_masked_value(value: str | None) -> bool:
    return bool(value and "••••" in value)


def normalize_gsheet_id(raw: str) -> str:
    """Chuẩn hóa GSHEET_ID: nhận nguyên link Google Sheet hoặc ID trần."""
    s = (raw or "").strip()
    m = re.search(r"/spreadsheets/d/([A-Za-z0-9_-]+)", s)
    return m.group(1) if m else s


def read_gsheet_service_email(path: Path) -> str:
    """Đọc an toàn client_email từ tệp Service Account JSON (không bao giờ lộ khóa)."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return ""
    if not isinstance(data, dict):
        return ""
    return str(data.get("client_email") or "").strip()


def notify_agent_data_changed() -> None:
    """Thông báo vô hiệu hóa cache L2 của AgentCore khi dữ liệu kho/cấu hình thay đổi."""
    agent_mod = sys.modules.get("app.agent_core")
    if agent_mod is not None and hasattr(agent_mod, "bump_agent_data_version"):
        agent_mod.bump_agent_data_version()


_ENV_WRITE_LOCK = threading.Lock()
_JSON_FILE_CACHE: dict[str, tuple[int, int, int, Any]] = {}


class Settings:
    """Đọc cấu hình từ biến môi trường (.env)."""

    def __init__(self) -> None:
        self.reload()

    def reload(self) -> None:
        load_dotenv(ENV_PATH, override=True)
        self.llm_mode: str = os.getenv("LLM_MODE", "auto").strip().lower()
        raw_primary = os.getenv("LLM_PRIMARY_PROVIDER", "openai").strip().lower()
        self.llm_primary_provider: str = (
            raw_primary if raw_primary in {"openai", "upbase"} else "openai"
        )
        raw_fb = os.getenv("LLM_FALLBACK_ENABLED", "true").strip().lower()
        self.llm_fallback_enabled: bool = raw_fb not in {"0", "false", "no", "off"}
        self.llm_base_url: str = os.getenv("LLM_BASE_URL", "").strip().rstrip("/")
        self.llm_api_key: str = os.getenv("LLM_API_KEY", "").strip()
        self.llm_model: str = os.getenv("LLM_MODEL", "").strip()
        self.llm_backup_base_url: str = os.getenv("LLM_BACKUP_BASE_URL", "").strip().rstrip("/")
        self.llm_backup_api_key: str = os.getenv("LLM_BACKUP_API_KEY", "").strip()
        self.llm_backup_model: str = os.getenv("LLM_BACKUP_MODEL", "").strip()
        self._raw_llm_agent_model: str = os.getenv("LLM_AGENT_MODEL", "").strip()
        self._raw_llm_fallback_model: str = os.getenv("LLM_FALLBACK_MODEL", "").strip()
        self.llm_agent_primary_timeout_sec: float = _safe_float_env(
            "LLM_AGENT_PRIMARY_TIMEOUT_SEC", 4.0, 1.0, 30.0
        )
        self.llm_agent_fallback_timeout_sec: float = _safe_float_env(
            "LLM_AGENT_FALLBACK_TIMEOUT_SEC", 3.0, 1.0, 30.0
        )
        self.webhook_debounce_sec: float = _safe_float_env(
            "WEBHOOK_DEBOUNCE_SEC", 2.8, 0.0, 15.0
        )
        self.webhook_debounce_max_sec: float = _safe_float_env(
            "WEBHOOK_DEBOUNCE_MAX_SEC", 7.0, 0.0, 30.0
        )
        self.upbase_base_url: str = (
            os.getenv("UPBASE_BASE_URL", "https://ai.upbase.vn/v1").strip()
            or "https://ai.upbase.vn/v1"
        ).rstrip("/")
        self.upbase_api_key: str = os.getenv("UPBASE_API_KEY", "").strip()
        raw_vision_provider = os.getenv("VISION_PROVIDER", "auto").strip().lower()
        self.vision_provider: str = (
            raw_vision_provider
            if raw_vision_provider in {"auto", "gemini", "groq", "openai_compatible"}
            else "auto"
        )
        self.vision_model: str = os.getenv("VISION_MODEL", "").strip()
        self.vision_base_url: str = os.getenv("VISION_BASE_URL", "").strip().rstrip("/")
        self.vision_api_key: str = os.getenv("VISION_API_KEY", "").strip()
        self.llm_timeout_sec: float = _safe_float_env("LLM_TIMEOUT_SEC", 8.0, 1.0, 60.0)
        self.llm_cache_ttl_sec: int = _safe_int_env("LLM_CACHE_TTL_SEC", 300, 0, 3600)
        self.compact_after_messages: int = _safe_int_env("COMPACT_AFTER_MESSAGES", 10, 0, 100)
        self.compact_keep_recent: int = _safe_int_env("COMPACT_KEEP_RECENT", 6, 2, 50)

        self.meta_verify_token: str = os.getenv("META_VERIFY_TOKEN", "").strip()
        self.meta_page_access_token: str = os.getenv(
            "META_PAGE_ACCESS_TOKEN", ""
        ).strip()
        self.meta_app_secret: str = os.getenv("META_APP_SECRET", "").strip()
        self.admin_password: str = os.getenv("ADMIN_PASSWORD", "").strip()
        self.chat_api_key: str = os.getenv("CHAT_API_KEY", "").strip()

        self.zalo_bot_token: str = os.getenv("ZALO_BOT_TOKEN", "").strip()
        self.zalo_bot_webhook_secret: str = os.getenv(
            "ZALO_BOT_WEBHOOK_SECRET", ""
        ).strip()
        self.zalo_bot_webhook_url: str = os.getenv("ZALO_BOT_WEBHOOK_URL", "").strip()

        self.gsheet_id: str = normalize_gsheet_id(os.getenv("GSHEET_ID", ""))
        self.gsheet_creds_path: Path = BASE_DIR / os.getenv(
            "GSHEET_CREDS_PATH", "credentials.json"
        ).strip()

        self.app_host: str = os.getenv("APP_HOST", "127.0.0.1").strip()
        self.app_port: int = _safe_int_env("APP_PORT", 8000, 1, 65535)
        db_path_env = os.getenv("DB_PATH", "").strip()
        if db_path_env:
            self.db_path = (
                Path(db_path_env) if Path(db_path_env).is_absolute() else BASE_DIR / db_path_env
            )
        else:
            st_dir = resolve_state_dir()
            self.db_path = (
                (st_dir / "dt_chatbot.db") if st_dir is not None else (BASE_DIR / "dt_chatbot.db")
            )
        prompt_env = os.getenv("PROMPT_VERSION_FILE", "").strip()
        self.prompt_version_file: Path | None = (BASE_DIR / prompt_env) if prompt_env else None
        # Xóa mtime cache và L2 cache trong RAM khi reload cấu hình nóng
        global _BOT_IDENTITY_CACHE, _SYSTEM_PROMPT_CACHE
        _BOT_IDENTITY_CACHE = None
        _SYSTEM_PROMPT_CACHE = None
        _JSON_FILE_CACHE.clear()
        llm_mod = sys.modules.get("app.llm_client")
        if llm_mod is not None and hasattr(llm_mod, "clear_llm_cache"):
            llm_mod.clear_llm_cache()
        agent_mod = sys.modules.get("app.agent_core")
        if agent_mod is not None and hasattr(agent_mod, "clear_agent_cooldowns"):
            agent_mod.clear_agent_cooldowns()

    @property
    def has_openai_config(self) -> bool:
        return bool(self.llm_base_url and self.llm_api_key)

    @property
    def has_backup_openai_config(self) -> bool:
        return bool(self.llm_backup_base_url and self.llm_backup_api_key)

    @property
    def has_upbase_config(self) -> bool:
        return bool(self.upbase_base_url and self.upbase_api_key)

    @property
    def has_live_llm_config(self) -> bool:
        return self.has_openai_config or self.has_backup_openai_config or self.has_upbase_config

    def active_provider_order(self) -> list[str]:
        """Trả thứ tự provider đủ cấu hình theo Primary và tùy chọn Dự phòng."""
        candidates = [self.llm_primary_provider]
        if self.llm_fallback_enabled:
            if self.llm_primary_provider == "upbase":
                candidates.extend(["openai", "openai_backup"])
            else:
                candidates.extend(["openai_backup", "upbase"])
        return [
            p
            for p in candidates
            if (p == "openai" and self.has_openai_config)
            or (p == "openai_backup" and self.has_backup_openai_config)
            or (p == "upbase" and self.has_upbase_config)
        ]

    @property
    def has_gemini_vision_config(self) -> bool:
        return bool(self.vision_api_key and self.vision_base_url)

    @property
    def is_groq_llm_endpoint(self) -> bool:
        return urlparse(self.llm_base_url).hostname == "api.groq.com"

    @property
    def is_groq_backup_endpoint(self) -> bool:
        return urlparse(self.llm_backup_base_url).hostname == "api.groq.com"

    @property
    def groq_credentials(self) -> tuple[str, str]:
        """Tìm endpoint & API key Groq từ Primary hoặc Backup để Vision không gãy khi đảo FPT lên chính."""
        if self.has_openai_config and self.is_groq_llm_endpoint:
            return (self.llm_base_url, self.llm_api_key)
        if self.has_backup_openai_config and self.is_groq_backup_endpoint:
            return (self.llm_backup_base_url, self.llm_backup_api_key)
        return ("", "")

    @property
    def llm_backup_models(self) -> list[str]:
        """Danh sách model cho Backup provider (tự xoay vòng 3 model đang sống nếu Backup là Groq)."""
        out: list[str] = []
        if self.llm_backup_model:
            for m in self.llm_backup_model.split(","):
                ms = m.strip()
                if ms and ms not in out:
                    out.append(ms)
        if self.is_groq_backup_endpoint:
            for cand in ("openai/gpt-oss-120b", "qwen/qwen3.8-27b", "openai/gpt-oss-20b"):
                if cand not in out:
                    out.append(cand)
        return out

    @property
    def llm_agent_model(self) -> str:
        if self._raw_llm_agent_model:
            return self._raw_llm_agent_model
        if self.llm_model:
            return self.llm_model
        if self.is_groq_llm_endpoint:
            return "openai/gpt-oss-120b"
        return ""

    @property
    def llm_fallback_model(self) -> str:
        models = self.llm_fallback_models
        return models[0] if models else self.llm_agent_model

    @property
    def llm_fallback_models(self) -> list[str]:
        primary = self.llm_agent_model
        out: list[str] = []
        if self._raw_llm_fallback_model:
            for m in self._raw_llm_fallback_model.split(","):
                ms = m.strip()
                if ms and ms != primary and ms not in out:
                    out.append(ms)
        if self.is_groq_llm_endpoint:
            for cand in ("qwen/qwen3.8-27b", "openai/gpt-oss-20b", "openai/gpt-oss-120b"):
                if cand != primary and cand not in out:
                    out.append(cand)
        elif self.llm_model and self.llm_model != primary and self.llm_model not in out:
            out.append(self.llm_model)
        return out

    @property
    def effective_vision_provider(self) -> str:
        """Resolve Vision provider without changing the configured chat provider."""
        if self.vision_provider != "auto":
            return self.vision_provider
        if self.has_gemini_vision_config:
            return "gemini"
        if self.has_groq_vision_config:
            # Keep custom legacy model IDs working; otherwise prefer Groq's current vision model.
            if self.vision_model and not self.vision_model.startswith("qwen/"):
                return "openai_compatible"
            return "groq"
        return "openai_compatible"

    @property
    def has_groq_vision_config(self) -> bool:
        base_url, api_key = self.groq_credentials
        return bool(base_url and api_key)

    @property
    def has_vision_config(self) -> bool:
        provider = self.effective_vision_provider
        if provider == "gemini":
            return self.has_gemini_vision_config
        if provider == "groq":
            return self.has_groq_vision_config
        return self.has_openai_config

    @property
    def effective_vision_model(self) -> str:
        provider = self.effective_vision_provider
        if provider == "gemini":
            return self.vision_model if self.vision_model.startswith("gemini-") else "gemini-flash-latest"
        if provider == "groq":
            return self.vision_model if self.vision_model.startswith("qwen/") else "qwen/qwen3.8-27b"
        if self.vision_model:
            return self.vision_model
        return ""

    @property
    def has_meta_token(self) -> bool:
        return bool(self.meta_page_access_token)

    @property
    def has_gsheet_config(self) -> bool:
        return bool(self.gsheet_id and self.gsheet_creds_path.exists())

    @property
    def has_zalo_bot_config(self) -> bool:
        return bool(self.zalo_bot_token)

    @property
    def has_zalo_webhook_config(self) -> bool:
        return bool(self.zalo_bot_token and self.zalo_bot_webhook_secret)

    def to_safe_dict(self) -> dict[str, Any]:
        """Trả cấu hình an toàn cho giao diện Admin (đã che bí mật)."""
        return {
            "LLM_MODE": self.llm_mode,
            "LLM_PRIMARY_PROVIDER": self.llm_primary_provider,
            "LLM_FALLBACK_ENABLED": self.llm_fallback_enabled,
            "LLM_BASE_URL": self.llm_base_url,
            "LLM_API_KEY": mask_secret(self.llm_api_key),
            "LLM_API_KEY_SET": bool(self.llm_api_key),
            "LLM_MODEL": self.llm_model,
            "LLM_BACKUP_BASE_URL": self.llm_backup_base_url,
            "LLM_BACKUP_API_KEY": mask_secret(self.llm_backup_api_key),
            "LLM_BACKUP_API_KEY_SET": bool(self.llm_backup_api_key),
            "LLM_BACKUP_MODEL": self.llm_backup_model,
            "LLM_AGENT_MODEL": self.llm_agent_model,
            "LLM_FALLBACK_MODEL": self.llm_fallback_model,
            "LLM_AGENT_PRIMARY_TIMEOUT_SEC": self.llm_agent_primary_timeout_sec,
            "LLM_AGENT_FALLBACK_TIMEOUT_SEC": self.llm_agent_fallback_timeout_sec,
            "WEBHOOK_DEBOUNCE_SEC": self.webhook_debounce_sec,
            "WEBHOOK_DEBOUNCE_MAX_SEC": self.webhook_debounce_max_sec,
            "UPBASE_BASE_URL": self.upbase_base_url,
            "UPBASE_API_KEY": mask_secret(self.upbase_api_key),
            "UPBASE_API_KEY_SET": bool(self.upbase_api_key),
            "VISION_PROVIDER": self.vision_provider,
            "EFFECTIVE_VISION_PROVIDER": self.effective_vision_provider,
            "VISION_MODEL": self.vision_model,
            "VISION_BASE_URL": self.vision_base_url,
            "VISION_API_KEY": mask_secret(self.vision_api_key),
            "VISION_API_KEY_SET": bool(self.vision_api_key),
            "EFFECTIVE_VISION_MODEL": self.effective_vision_model,
            "HAS_GROQ_VISION": self.has_groq_vision_config,
            "LLM_TIMEOUT_SEC": self.llm_timeout_sec,
            "LLM_CACHE_TTL_SEC": self.llm_cache_ttl_sec,
            "COMPACT_AFTER_MESSAGES": self.compact_after_messages,
            "COMPACT_KEEP_RECENT": self.compact_keep_recent,
            "META_VERIFY_TOKEN": self.meta_verify_token,
            "META_PAGE_ACCESS_TOKEN": mask_secret(self.meta_page_access_token),
            "META_PAGE_ACCESS_TOKEN_SET": bool(self.meta_page_access_token),
            "META_APP_SECRET": mask_secret(self.meta_app_secret),
            "META_APP_SECRET_SET": bool(self.meta_app_secret),
            "GSHEET_ID": self.gsheet_id,
            "GSHEET_CREDS_PATH": str(self.gsheet_creds_path.relative_to(BASE_DIR))
            if str(self.gsheet_creds_path).startswith(str(BASE_DIR))
            else str(self.gsheet_creds_path),
            "GSHEET_CONFIGURED": self.has_gsheet_config,
            "GSHEET_CREDS_EXISTS": self.gsheet_creds_path.exists(),
            "GSHEET_SERVICE_EMAIL": read_gsheet_service_email(self.gsheet_creds_path),
            "ZALO_BOT_TOKEN": mask_secret(self.zalo_bot_token),
            "ZALO_BOT_TOKEN_SET": bool(self.zalo_bot_token),
            "ZALO_BOT_WEBHOOK_SECRET": mask_secret(self.zalo_bot_webhook_secret),
            "ZALO_BOT_WEBHOOK_SECRET_SET": bool(self.zalo_bot_webhook_secret),
            "ZALO_BOT_WEBHOOK_URL": self.zalo_bot_webhook_url,
            "ZALO_BOT_CONFIGURED": self.has_zalo_bot_config,
            "ZALO_BOT_WEBHOOK_READY": self.has_zalo_webhook_config,
            "CHAT_API_KEY": mask_secret(self.chat_api_key),
            "CHAT_API_KEY_SET": bool(self.chat_api_key),
            "PROMPT_VERSION_FILE": (
                str(self.prompt_version_file.relative_to(BASE_DIR)).replace("\\", "/")
                if self.prompt_version_file and str(self.prompt_version_file).startswith(str(BASE_DIR))
                else (str(self.prompt_version_file) if self.prompt_version_file else "")
            ),
            "APP_PORT": self.app_port,
        }

    def to_public_dict(self) -> dict[str, Any]:
        """Alias công khai cho cấu hình an toàn (không chứa bí mật)."""
        return self.to_safe_dict()


settings = Settings()


def save_env_settings(updates: dict[str, Any]) -> dict[str, Any]:
    """
    Cập nhật an toàn các khóa được phép vào file .env local rồi nạp lại nóng.
    Không ghi đè khóa bí mật nếu người dùng giữ nguyên chuỗi che (••••) hoặc bỏ trống khi chưa yêu cầu xóa.
    """
    filtered: dict[str, str] = {}
    for k, v in updates.items():
        if k not in ALLOWED_ENV_KEYS or v is None:
            continue
        if k == "LLM_FALLBACK_ENABLED" and isinstance(v, bool):
            val_str = "true" if v else "false"
        else:
            val_str = str(v).strip()
        if k in SECRET_ENV_KEYS and is_masked_value(val_str):
            continue
        # Loại bỏ ký tự xuống dòng tránh hỏng định dạng .env
        val_str = val_str.replace("\r", "").replace("\n", "")

        # Kiểm tra hợp lệ TRƯỚC khi ghi .env để không bao giờ làm hỏng startup server
        if k == "LLM_TIMEOUT_SEC" and val_str:
            try:
                timeout_v = float(val_str)
            except ValueError as exc:
                raise ValueError("LLM_TIMEOUT_SEC phải là số thực hợp lệ (1–60 giây).") from exc
            if not (1.0 <= timeout_v <= 60.0):
                raise ValueError("LLM_TIMEOUT_SEC phải nằm trong khoảng 1 đến 60 giây.")
        elif k == "LLM_CACHE_TTL_SEC" and val_str:
            try:
                cache_ttl_v = int(val_str)
            except ValueError as exc:
                raise ValueError("LLM_CACHE_TTL_SEC phải là số nguyên (0–3600 giây).") from exc
            if not (0 <= cache_ttl_v <= 3600):
                raise ValueError("LLM_CACHE_TTL_SEC phải nằm trong khoảng 0 đến 3600 giây.")
        elif k == "COMPACT_AFTER_MESSAGES" and val_str:
            try:
                c_after = int(val_str)
            except ValueError as exc:
                raise ValueError("COMPACT_AFTER_MESSAGES phải là số nguyên (0–100).") from exc
            if not (0 <= c_after <= 100):
                raise ValueError("COMPACT_AFTER_MESSAGES phải nằm trong khoảng 0 đến 100.")
        elif k == "COMPACT_KEEP_RECENT" and val_str:
            try:
                c_keep = int(val_str)
            except ValueError as exc:
                raise ValueError("COMPACT_KEEP_RECENT phải là số nguyên (2–50).") from exc
            if not (2 <= c_keep <= 50):
                raise ValueError("COMPACT_KEEP_RECENT phải nằm trong khoảng 2 đến 50.")
        elif k == "LLM_AGENT_PRIMARY_TIMEOUT_SEC" and val_str:
            try:
                v_t = float(val_str)
            except ValueError as exc:
                raise ValueError("LLM_AGENT_PRIMARY_TIMEOUT_SEC phải là số thực (1–30 giây).") from exc
            if not (1.0 <= v_t <= 30.0):
                raise ValueError("LLM_AGENT_PRIMARY_TIMEOUT_SEC phải nằm trong khoảng 1 đến 30 giây.")
        elif k == "LLM_AGENT_FALLBACK_TIMEOUT_SEC" and val_str:
            try:
                v_t = float(val_str)
            except ValueError as exc:
                raise ValueError("LLM_AGENT_FALLBACK_TIMEOUT_SEC phải là số thực (1–30 giây).") from exc
            if not (1.0 <= v_t <= 30.0):
                raise ValueError("LLM_AGENT_FALLBACK_TIMEOUT_SEC phải nằm trong khoảng 1 đến 30 giây.")
        elif k == "WEBHOOK_DEBOUNCE_SEC" and val_str:
            try:
                v_d = float(val_str)
            except ValueError as exc:
                raise ValueError("WEBHOOK_DEBOUNCE_SEC phải là số thực (0–15 giây).") from exc
            if not (0.0 <= v_d <= 15.0):
                raise ValueError("WEBHOOK_DEBOUNCE_SEC phải nằm trong khoảng 0 đến 15 giây.")
        elif k == "WEBHOOK_DEBOUNCE_MAX_SEC" and val_str:
            try:
                v_dm = float(val_str)
            except ValueError as exc:
                raise ValueError("WEBHOOK_DEBOUNCE_MAX_SEC phải là số thực (0–30 giây).") from exc
            if not (0.0 <= v_dm <= 30.0):
                raise ValueError("WEBHOOK_DEBOUNCE_MAX_SEC phải nằm trong khoảng 0 đến 30 giây.")
        elif k == "GSHEET_CREDS_PATH" and val_str:
            cand_path = Path(val_str)
            if cand_path.is_absolute() or ".." in cand_path.parts:
                raise ValueError("GSHEET_CREDS_PATH phải là đường dẫn tương đối bên trong thư mục dự án.")
            resolved = (BASE_DIR / cand_path).resolve()
            if not resolved.is_relative_to(BASE_DIR.resolve()):
                raise ValueError("GSHEET_CREDS_PATH không được vượt ra ngoài thư mục dự án.")
        elif k == "GSHEET_ID":
            val_str = normalize_gsheet_id(val_str)

        filtered[k] = val_str

    eff_after = (
        int(filtered["COMPACT_AFTER_MESSAGES"])
        if filtered.get("COMPACT_AFTER_MESSAGES")
        else settings.compact_after_messages
    )
    eff_keep = (
        int(filtered["COMPACT_KEEP_RECENT"])
        if filtered.get("COMPACT_KEEP_RECENT")
        else settings.compact_keep_recent
    )
    if eff_after > 0 and eff_keep >= eff_after:
        raise ValueError(
            "COMPACT_KEEP_RECENT phải nhỏ hơn COMPACT_AFTER_MESSAGES khi bật nén tự động."
        )

    with _ENV_WRITE_LOCK:
        existing_lines: list[str] = []
        if ENV_PATH.exists():
            existing_lines = ENV_PATH.read_text(encoding="utf-8").splitlines()

        seen: set[str] = set()
        new_lines: list[str] = []
        for line in existing_lines:
            stripped = line.strip()
            if not stripped or stripped.startswith("#") or "=" not in line:
                new_lines.append(line)
                continue
            key = line.split("=", 1)[0].strip()
            if key in filtered:
                new_lines.append(f"{key}={filtered[key]}")
                seen.add(key)
            else:
                new_lines.append(line)

        for key, val in filtered.items():
            if key not in seen:
                new_lines.append(f"{key}={val}")

        _atomic_write_text(ENV_PATH, "\n".join(new_lines).rstrip() + "\n")
        for key, val in filtered.items():
            os.environ[key] = val
        settings.reload()
        return settings.to_safe_dict()


_BOT_IDENTITY_CACHE: tuple[str, int, int, dict[str, Any]] | None = None
_SYSTEM_PROMPT_CACHE: tuple[str, int, int, str, str] | None = None


def _load_cached_json(path: Path, default_factory, normalizer=None) -> Any:
    """Đọc tệp JSON cấu hình kèm cache theo (mtime_ns, size, ino); KHÔNG cache khi gặp lỗi đọc/parse."""
    key = str(path)
    try:
        st = path.stat()
    except OSError:
        _JSON_FILE_CACHE.pop(key, None)
        return copy.deepcopy(default_factory())
    cached = _JSON_FILE_CACHE.get(key)
    if (
        cached is not None
        and cached[0] == st.st_mtime_ns
        and cached[1] == st.st_size
        and cached[2] == st.st_ino
    ):
        return copy.deepcopy(cached[3])
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        val = normalizer(raw) if normalizer is not None else raw
    except Exception as exc:
        logger.warning("Failed to parse JSON config %s (%s); using default.", path.name, type(exc).__name__)
        _JSON_FILE_CACHE.pop(key, None)
        return copy.deepcopy(default_factory())
    _JSON_FILE_CACHE[key] = (st.st_mtime_ns, st.st_size, st.st_ino, val)
    return copy.deepcopy(val)


def load_bot_identity() -> dict[str, Any]:
    """Đọc danh xưng thương hiệu và văn phong cấu hình nóng từ tab Context (cache theo mtime)."""
    global _BOT_IDENTITY_CACHE
    path = DATA_DIR / "bot_identity.json"
    default_data = {
        "brand_name": "",
        "short_name": "",
        "hotline": "",
        "website": "",
        "tone_style": "",
        "persona_rules": "",
        "greeting_text": "",
    }
    try:
        st = path.stat()
    except OSError:
        _BOT_IDENTITY_CACHE = None
        return dict(default_data)
    path_key = str(path)
    if (
        _BOT_IDENTITY_CACHE is not None
        and _BOT_IDENTITY_CACHE[0] == path_key
        and _BOT_IDENTITY_CACHE[1] == st.st_mtime_ns
        and _BOT_IDENTITY_CACHE[2] == st.st_size
    ):
        return dict(_BOT_IDENTITY_CACHE[3])
    try:
        loaded = json.loads(path.read_text(encoding="utf-8"))
        merged = {**default_data, **(loaded if isinstance(loaded, dict) else {})}
        _BOT_IDENTITY_CACHE = (path_key, st.st_mtime_ns, st.st_size, merged)
        return dict(merged)
    except Exception:
        _BOT_IDENTITY_CACHE = None
        return dict(default_data)


def save_bot_identity(data: dict[str, Any]) -> dict[str, Any]:
    global _BOT_IDENTITY_CACHE, _SYSTEM_PROMPT_CACHE
    current = load_bot_identity()
    allowed = {
        "brand_name",
        "short_name",
        "hotline",
        "website",
        "tone_style",
        "persona_rules",
        "greeting_text",
    }
    for k in allowed:
        if k in data and data[k] is not None:
            current[k] = str(data[k]).strip()
    path = DATA_DIR / "bot_identity.json"
    _atomic_write_text(path, json.dumps(current, ensure_ascii=False, indent=2) + "\n")
    _BOT_IDENTITY_CACHE = None
    _SYSTEM_PROMPT_CACHE = None
    notify_agent_data_changed()
    return current


def load_system_prompt() -> str:
    """Đọc nội dung System Prompt theo phiên bản đang kích hoạt (cache theo mtime)."""
    global _SYSTEM_PROMPT_CACHE
    identity = load_bot_identity()
    brand_name = str(identity.get("brand_name") or "")
    prompt_path = settings.prompt_version_file
    if not prompt_path:
        _SYSTEM_PROMPT_CACHE = None
        return ""
    try:
        st = prompt_path.stat()
    except OSError:
        _SYSTEM_PROMPT_CACHE = None
        return ""
    path_key = str(prompt_path)
    if (
        _SYSTEM_PROMPT_CACHE is not None
        and _SYSTEM_PROMPT_CACHE[0] == path_key
        and _SYSTEM_PROMPT_CACHE[1] == st.st_mtime_ns
        and _SYSTEM_PROMPT_CACHE[2] == st.st_size
        and _SYSTEM_PROMPT_CACHE[3] == brand_name
    ):
        return _SYSTEM_PROMPT_CACHE[4]
    try:
        raw = prompt_path.read_text(encoding="utf-8").strip()
    except (OSError, UnicodeDecodeError):
        _SYSTEM_PROMPT_CACHE = None
        return ""
    if brand_name:
        raw = raw.replace("{brand_name}", brand_name)
    _SYSTEM_PROMPT_CACHE = (path_key, st.st_mtime_ns, st.st_size, brand_name, raw)
    return raw


def list_prompt_versions() -> list[dict[str, Any]]:
    """Liệt kê toàn bộ các phiên bản System Prompt lưu theo ngày để rollback 1 chạm."""
    PROMPTS_DIR.mkdir(parents=True, exist_ok=True)
    active_name = settings.prompt_version_file.name if settings.prompt_version_file else ""
    files = sorted(PROMPTS_DIR.glob("*.txt"), key=lambda p: p.stat().st_mtime, reverse=True)
    items: list[dict[str, Any]] = []
    for p in files:
        items.append(
            {
                "filename": p.name,
                "active": p.name == active_name,
                "modified_at": datetime.fromtimestamp(p.stat().st_mtime).strftime("%Y-%m-%d %H:%M:%S"),
                "content": p.read_text(encoding="utf-8"),
            }
        )
    return items


def save_prompt_version(content: str, label: str = "") -> dict[str, Any]:
    """Lưu 1 bản sao System Prompt mới kèm dấu ngày giờ và kích hoạt ngay."""
    PROMPTS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", (label or "v").strip()).strip("_")[:24] or "v"
    filename = f"system_prompt_{slug}_{stamp}.txt"
    target = PROMPTS_DIR / filename
    _atomic_write_text(target, content.strip() + "\n")
    rel = f"data/prompts/{filename}"
    save_env_settings({"PROMPT_VERSION_FILE": rel})
    return {"filename": filename, "rel_path": rel, "active": True}


def activate_prompt_version(filename: str) -> dict[str, Any]:
    """Chuyển System Prompt đang chạy về một bản sao trước đó (rollback)."""
    safe_name = Path(filename).name
    target = PROMPTS_DIR / safe_name
    if not target.exists():
        raise FileNotFoundError(f"Không tìm thấy phiên bản prompt: {safe_name}")
    rel = f"data/prompts/{safe_name}"
    save_env_settings({"PROMPT_VERSION_FILE": rel})
    return {"filename": safe_name, "rel_path": rel, "active": True}


def load_company_profile() -> dict[str, Any]:
    """Đọc hồ sơ công ty chuẩn (cache theo mtime; trả {} sạch nếu chưa có file)."""
    path = DATA_DIR / "company_profile.json"
    return _load_cached_json(path, lambda: {})


def save_company_profile(data: dict[str, Any]) -> dict[str, Any]:
    """Lưu cập nhật hồ sơ công ty chuẩn."""
    path = DATA_DIR / "company_profile.json"
    _atomic_write_text(path, json.dumps(data, ensure_ascii=False, indent=2) + "\n")
    _JSON_FILE_CACHE.pop(str(path), None)
    notify_agent_data_changed()
    return data


PROMO_CSV_FIELDNAMES = [
    "rule_type",
    "enabled",
    "param_1",
    "param_2",
    "allow_stacking",
    "shipping_note",
    "retail_note",
]

_PROMO_CSV_ALIASES: dict[str, set[str]] = {
    "rule_type": {"rule_type", "ruletype", "rule", "loai_uu_dai", "quy_tac"},
    "enabled": {"enabled", "enable", "active", "bat", "trang_thai"},
    "param_1": {"param_1", "param1", "buy_qty", "min_subtotal", "tham_so_1"},
    "param_2": {"param_2", "param2", "free_qty", "discount_amount", "tham_so_2"},
    "allow_stacking": {"allow_stacking", "stacking", "cong_don"},
    "shipping_note": {"shipping_note", "shipping", "chinh_sach_giao_hang", "giao_hang"},
    "retail_note": {"retail_note", "retail", "ghi_chu_ban_le", "ghi_chu"},
}


def _norm_promo_col(raw: str) -> str:
    s = (raw or "").strip().lower().replace("đ", "d")
    s = "".join(c for c in unicodedata.normalize("NFD", s) if unicodedata.category(c) != "Mn")
    return re.sub(r"[^a-z0-9]+", "_", s).strip("_")


def _parse_promo_bool(raw: Any, field: str) -> bool:
    if isinstance(raw, bool):
        return raw
    s = _norm_promo_col(str(raw or ""))
    if s in {"1", "true", "yes", "co", "bat", "on"}:
        return True
    if s in {"0", "false", "no", "khong", "tat", "off", ""}:
        return False
    raise ValueError(f"Giá trị boolean không hợp lệ ở cột '{field}': {raw!r}")


def _parse_promo_int(raw: Any, field: str) -> int:
    if isinstance(raw, bool):
        raise ValueError(f"Giá trị số nguyên không hợp lệ ở '{field}'.")
    if isinstance(raw, int):
        val = raw
    else:
        txt = str(raw if raw is not None else "").strip()
        if not txt:
            return 0
        try:
            val = int(txt)
        except ValueError as exc:
            raise ValueError(f"Giá trị số nguyên không hợp lệ ở '{field}': {raw!r}") from exc
    if val < 0:
        raise ValueError(f"'{field}' không được nhỏ hơn 0.")
    return val


def _fmt_vnd_dot(amount: int) -> str:
    return f"{amount:,}".replace(",", ".") + "đ"


def _normalize_sku_promos(raw_items: Any) -> list[dict[str, Any]]:
    """Chuẩn hóa danh sách khuyến mãi theo từng nhóm SKU (mặc định [] cho vỏ rỗng)."""
    if raw_items is None:
        return []
    if not isinstance(raw_items, list):
        raise ValueError("Trường 'sku_promos' phải là danh sách JSON.")
    out: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for idx, item in enumerate(raw_items, start=1):
        if not isinstance(item, dict):
            continue
        enabled = bool(item.get("enabled", True))
        buy_qty = _parse_promo_int(item.get("buy_qty", 1), "sku_promos.buy_qty")
        free_qty = _parse_promo_int(item.get("free_qty", 1), "sku_promos.free_qty")
        if enabled and (buy_qty < 1 or free_qty < 1):
            raise ValueError(
                f"Nhóm CTKM #{idx}: khi bật phải có Mua (buy_qty) >= 1 và Tặng (free_qty) >= 1."
            )
        raw_skus = item.get("skus") or []
        if isinstance(raw_skus, str):
            raw_skus = re.split(r"[\s,;|\n]+", raw_skus)
        skus: list[str] = []
        seen_sku: set[str] = set()
        for s in raw_skus:
            clean_s = re.sub(r"\s*-\s*", "-", str(s or "").strip().upper())
            if clean_s and clean_s not in seen_sku:
                seen_sku.add(clean_s)
                skus.append(clean_s)
        gift_type = str(item.get("gift_type") or "same_sku").strip().lower()
        if gift_type not in {"same_sku", "bonus_item"}:
            gift_type = "same_sku"
        gift_unit = str(item.get("gift_unit") or "").strip()
        if gift_type == "bonus_item" and not gift_unit:
            gift_unit = "gói cùng loại"
        gift_label = str(item.get("gift_label") or "").strip()
        if not gift_label:
            gift_label = (
                f"{free_qty} {gift_unit}"
                if gift_type == "bonus_item"
                else f"{free_qty} sản phẩm cùng mã hàng"
            )
        title = str(item.get("title") or "").strip() or (
            f"Mua {buy_qty} tặng {gift_label}"
        )
        rid = re.sub(r"[^a-zA-Z0-9_-]+", "_", str(item.get("id") or f"sku_promo_{idx}").strip()) or f"sku_promo_{idx}"
        while rid in seen_ids:
            rid = f"{rid}_{idx}"
        seen_ids.add(rid)
        out.append(
            {
                "id": rid,
                "title": title,
                "enabled": enabled,
                "skus": skus,
                "buy_qty": buy_qty,
                "free_qty": free_qty,
                "gift_type": gift_type,
                "gift_unit": gift_unit,
                "gift_label": gift_label,
            }
        )
    return out


def normalize_promotions_payload(
    data: dict[str, Any], base: dict[str, Any] | None = None
) -> dict[str, Any]:
    """Chuẩn hóa + kiểm tra hợp lệ cấu hình khuyến mãi, giữ tương thích ngược payload thiếu nhánh."""
    if not isinstance(data, dict):
        raise ValueError("Cấu hình khuyến mãi phải là JSON object.")

    src_base = base if isinstance(base, dict) else {}
    base_rules = src_base.get("promo_rules_demo") or {}
    base_bxy = base_rules.get("buy_x_get_y") or {}
    base_otd = base_rules.get("order_threshold_discount") or {}
    base_live = base_rules.get("default_live_retail_promo") or {}
    base_ship = src_base.get("shipping_policy") or {}

    in_rules = data.get("promo_rules_demo") or {}
    in_bxy = in_rules.get("buy_x_get_y") if "buy_x_get_y" in in_rules else base_bxy
    in_otd = (
        in_rules.get("order_threshold_discount")
        if "order_threshold_discount" in in_rules
        else base_otd
    )
    in_live = (
        in_rules.get("default_live_retail_promo")
        if "default_live_retail_promo" in in_rules
        else base_live
    )
    in_ship = data.get("shipping_policy") if "shipping_policy" in data else base_ship

    bxy_enabled = bool((in_bxy or {}).get("enabled", False))
    buy_qty = _parse_promo_int((in_bxy or {}).get("buy_qty", 1 if not in_bxy else 0), "buy_qty")
    free_qty = _parse_promo_int((in_bxy or {}).get("free_qty", 0), "free_qty")
    if bxy_enabled and (buy_qty < 1 or free_qty < 1):
        raise ValueError("Khi bật 'Mua X tặng Y', cả Mua (X) và Tặng (Y) phải >= 1.")

    otd_enabled = bool((in_otd or {}).get("enabled", False))
    min_subtotal = _parse_promo_int((in_otd or {}).get("min_subtotal", 0), "min_subtotal")
    discount_amount = _parse_promo_int(
        (in_otd or {}).get("discount_amount", 0), "discount_amount"
    )
    if otd_enabled and (min_subtotal < 1 or discount_amount < 1):
        raise ValueError(
            "Khi bật 'Giảm theo ngưỡng đơn', đơn tối thiểu và mức giảm phải >= 1."
        )

    ship_note = str((in_ship or {}).get("note") or "").strip()
    ship_status = str((in_ship or {}).get("status") or "active").strip() or "active"
    live_note = str((in_live or {}).get("note") or "").strip()
    allow_stacking = bool(
        data["allow_stacking"]
        if "allow_stacking" in data
        else src_base.get("allow_stacking", False)
    )

    in_sku_promos = (
        data["sku_promos"]
        if "sku_promos" in data
        else src_base.get("sku_promos", [])
    )
    sku_promos = _normalize_sku_promos(in_sku_promos)

    return {
        "currency": str(data.get("currency") or src_base.get("currency") or "VNĐ"),
        "allow_stacking": allow_stacking,
        "shipping_policy": {
            "status": ship_status,
            "note": ship_note,
        },
        "promo_rules_demo": {
            "buy_x_get_y": {
                "enabled": bxy_enabled,
                "buy_qty": buy_qty,
                "free_qty": free_qty,
                "applies_to_same_unit_price": bool(
                    (in_bxy or {}).get("applies_to_same_unit_price", True)
                ),
                "description": (
                    f"Mua {buy_qty} tặng {free_qty}"
                    if bxy_enabled
                    else "Không có chương trình mua X tặng Y đang áp dụng"
                ),
            },
            "order_threshold_discount": {
                "enabled": otd_enabled,
                "min_subtotal": min_subtotal,
                "discount_amount": discount_amount,
                "description": (
                    f"Đơn từ {_fmt_vnd_dot(min_subtotal)} giảm {_fmt_vnd_dot(discount_amount)}"
                    if otd_enabled
                    else "Không có chương trình giảm theo ngưỡng đơn đang áp dụng"
                ),
            },
            "default_live_retail_promo": {
                "enabled": bool((in_live or {}).get("enabled", False)),
                "note": live_note,
            },
        },
        "sku_promos": sku_promos,
    }


def load_promotions() -> dict[str, Any]:
    """Đọc cấu hình phí ship và khuyến mãi (cache theo mtime; trả vỏ rỗng sạch nếu chưa có file)."""
    path = DATA_DIR / "promotions.json"
    return _load_cached_json(path, lambda: normalize_promotions_payload({}))


def save_promotions(data: dict[str, Any]) -> dict[str, Any]:
    """Chuẩn hóa, kiểm tra hợp lệ và lưu nóng cấu hình khuyến mãi và phí ship."""
    path = DATA_DIR / "promotions.json"
    base: dict[str, Any] | None = None
    if path.exists():
        try:
            existing = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(existing, dict):
                base = existing
        except Exception:
            base = None
    normalized = normalize_promotions_payload(data, base=base)
    _atomic_write_text(path, json.dumps(normalized, ensure_ascii=False, indent=2) + "\n")
    _JSON_FILE_CACHE.pop(str(path), None)
    notify_agent_data_changed()
    return normalized


def export_promotions_template_csv() -> str:
    """Xuất CSV mẫu 2 dòng cho 2 quy tắc khuyến mãi."""
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=PROMO_CSV_FIELDNAMES)
    writer.writeheader()
    writer.writerow(
        {
            "rule_type": "buy_x_get_y",
            "enabled": "false",
            "param_1": 2,
            "param_2": 1,
            "allow_stacking": "false",
            "shipping_note": "Miễn phí ship đơn từ 500.000đ",
            "retail_note": "",
        }
    )
    writer.writerow(
        {
            "rule_type": "order_threshold_discount",
            "enabled": "true",
            "param_1": 500000,
            "param_2": 50000,
            "allow_stacking": "false",
            "shipping_note": "",
            "retail_note": "",
        }
    )
    return buf.getvalue()


def export_promotions_csv(promotions: dict[str, Any]) -> str:
    """Xuất cấu hình khuyến mãi hiện tại ra CSV 2 dòng."""
    cfg_norm = normalize_promotions_payload(promotions)
    rules = cfg_norm["promo_rules_demo"]
    bxy = rules["buy_x_get_y"]
    otd = rules["order_threshold_discount"]
    stack_str = "true" if cfg_norm["allow_stacking"] else "false"
    ship_note = cfg_norm["shipping_policy"]["note"]
    retail_note = rules["default_live_retail_promo"]["note"]

    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=PROMO_CSV_FIELDNAMES)
    writer.writeheader()
    writer.writerow(
        {
            "rule_type": "buy_x_get_y",
            "enabled": "true" if bxy["enabled"] else "false",
            "param_1": bxy["buy_qty"],
            "param_2": bxy["free_qty"],
            "allow_stacking": stack_str,
            "shipping_note": ship_note,
            "retail_note": retail_note,
        }
    )
    writer.writerow(
        {
            "rule_type": "order_threshold_discount",
            "enabled": "true" if otd["enabled"] else "false",
            "param_1": otd["min_subtotal"],
            "param_2": otd["discount_amount"],
            "allow_stacking": stack_str,
            "shipping_note": "",
            "retail_note": "",
        }
    )
    return buf.getvalue()


def import_promotions_csv(csv_text: str, current: dict[str, Any] | None = None) -> dict[str, Any]:
    """Đọc CSV 1-2 dòng cấu hình khuyến mãi, giữ lại ghi chú hiện tại nếu CSV bỏ qua cột."""
    cleaned = (csv_text or "").lstrip("\ufeff")
    first_line = next((ln for ln in cleaned.splitlines() if ln.strip()), "")
    if not first_line:
        raise ValueError("File CSV trống hoặc không có dòng tiêu đề.")

    delimiter = ";" if first_line.count(";") > first_line.count(",") else ","
    reader = csv.DictReader(io.StringIO(cleaned), delimiter=delimiter)
    if not reader.fieldnames:
        raise ValueError("File CSV trống hoặc không có dòng tiêu đề.")

    col_map: dict[str, str] = {}
    for raw_col in reader.fieldnames:
        norm = _norm_promo_col(raw_col)
        for canonical, aliases in _PROMO_CSV_ALIASES.items():
            if norm in aliases and canonical not in col_map:
                col_map[canonical] = raw_col
                break

    required = {"rule_type", "enabled", "param_1", "param_2"}
    missing = sorted(required - set(col_map))
    if missing:
        raise ValueError("File CSV thiếu cột bắt buộc: " + ", ".join(missing))

    base = copy.deepcopy(current) if isinstance(current, dict) else {}
    rules = copy.deepcopy(base.get("promo_rules_demo") or {})
    seen_types: set[str] = set()
    stack_val: bool | None = None
    ship_val: str | None = None
    retail_val: str | None = None

    for row in reader:
        raw_type = _norm_promo_col(row.get(col_map["rule_type"]) or "")
        if not raw_type and not str(row.get(col_map["enabled"]) or "").strip():
            continue
        if raw_type not in {"buy_x_get_y", "order_threshold_discount"}:
            raise ValueError(
                f"Loại quy tắc không hợp lệ '{row.get(col_map['rule_type'])}'. Chỉ hỗ trợ buy_x_get_y và order_threshold_discount."
            )
        if raw_type in seen_types:
            raise ValueError(f"Trùng dòng quy tắc '{raw_type}' trong file CSV (chỉ tối đa 1 dòng mỗi loại).")
        seen_types.add(raw_type)

        enabled = _parse_promo_bool(row.get(col_map["enabled"]), "enabled")
        p1 = _parse_promo_int(row.get(col_map["param_1"]), "param_1")
        p2 = _parse_promo_int(row.get(col_map["param_2"]), "param_2")

        if raw_type == "buy_x_get_y":
            rules["buy_x_get_y"] = {
                "enabled": enabled,
                "buy_qty": p1,
                "free_qty": p2,
                "applies_to_same_unit_price": True,
            }
        else:
            rules["order_threshold_discount"] = {
                "enabled": enabled,
                "min_subtotal": p1,
                "discount_amount": p2,
            }

        if "allow_stacking" in col_map and stack_val is None:
            raw_stack = str(row.get(col_map["allow_stacking"]) or "").strip()
            if raw_stack:
                stack_val = _parse_promo_bool(raw_stack, "allow_stacking")
        if "shipping_note" in col_map and ship_val is None:
            raw_ship = str(row.get(col_map["shipping_note"]) or "").strip()
            if raw_ship:
                ship_val = raw_ship
        if "retail_note" in col_map and retail_val is None:
            raw_retail = str(row.get(col_map["retail_note"]) or "").strip()
            if raw_retail:
                retail_val = raw_retail

    if not seen_types:
        raise ValueError("File CSV không có dòng quy tắc hợp lệ nào.")

    merged = copy.deepcopy(base)
    merged["promo_rules_demo"] = rules
    if stack_val is not None:
        merged["allow_stacking"] = stack_val
    if ship_val is not None:
        merged.setdefault("shipping_policy", {"status": "active"})
        merged["shipping_policy"]["note"] = ship_val
    if retail_val is not None:
        merged["promo_rules_demo"].setdefault("default_live_retail_promo", {"enabled": False})
        merged["promo_rules_demo"]["default_live_retail_promo"]["note"] = retail_val

    return normalize_promotions_payload(merged, base=base)


DEFAULT_REGION_RULES: dict[str, Any] = {
    "enabled": True,
    "noise_phrases": [
        "nha khoa",
        "nha sĩ",
        "nha công",
        "nhà máy",
        "nhà xưởng",
        "nhà yến",
        "trung tâm",
        "trung bình",
        "trung thực",
        "trung thu",
        "bắc cực",
        "nam cực",
        "nam nữ",
        "nam giới",
        "phía bắc",
        "phía nam",
    ],
    "regions": {
        "bac": {
            "label": "Miền Bắc",
            "keywords": [
                "vâng",
                "dạ vâng",
                "thế à",
                "thế ạ",
                "thế nhỉ",
                "nhỉ",
                "nhở",
                "nhé ạ",
                "với ạ",
                "đấy ạ",
                "cơ ạ",
                "bao giờ",
                "sao thế",
                "làm sao thế",
                "tớ",
                "cậu",
                "cháu muốn",
                "cháu cần",
                "cháu hỏi",
                "cháu đặt",
                "cháu mua",
                "cháu xem",
                "cháu cảm ơn",
                "ngoài bắc",
                "ra ngoài này",
                "ship ra",
                "đắt quá",
                "đắt thế",
                "mấy hôm",
                "một chút ạ",
                "giúp em với ạ",
            ],
            "locations": [
                "hà nội",
                "hải phòng",
                "quảng ninh",
                "bắc ninh",
                "bắc giang",
                "hải dương",
                "hưng yên",
                "nam định",
                "thái bình",
                "ninh bình",
                "vĩnh phúc",
                "phú thọ",
                "thái nguyên",
                "lào cai",
                "yên bái",
                "tuyên quang",
                "hà giang",
                "cao bằng",
                "bắc kạn",
                "lạng sơn",
                "hòa bình",
                "sơn la",
                "điện biên",
                "lai châu",
                "hà nam",
                "ha noi",
                "hai phong",
                "quang ninh",
                "bac ninh",
                "thai nguyen",
            ],
            "style_elder": 'Sắc thái miền Bắc: xưng "cháu" gọi "{pronoun}", mở đầu "Dạ vâng / Vâng", cuối câu giữ chữ "ạ" đầy đủ, dùng "nhé ạ / với ạ / một chút", chỉn chu đúng chính tả, không kéo dài chữ.',
            "style_peer": 'Sắc thái miền Bắc: xưng "em", mở đầu "Dạ vâng / Vâng", cuối câu giữ chữ "ạ" đầy đủ, dùng "nhé ạ / với ạ / giúp em", chỉn chu đúng chính tả, không kéo dài chữ.',
        },
        "trung": {
            "label": "Miền Trung",
            "keywords": [
                "mô",
                "răng",
                "rứa",
                "tê",
                "ni",
                "nớ",
                "chừ",
                "bữa ni",
                "khi mô",
                "ở mô",
                "miền trung",
                "ngoài trung",
            ],
            "locations": [
                "đà nẵng",
                "huế",
                "thừa thiên huế",
                "quảng nam",
                "hội an",
                "quảng ngãi",
                "bình định",
                "quy nhơn",
                "phú yên",
                "nha trang",
                "khánh hòa",
                "ninh thuận",
                "bình thuận",
                "quảng bình",
                "quảng trị",
                "hà tĩnh",
                "nghệ an",
                "thanh hóa",
                "da nang",
                "khanh hoa",
                "quy nhon",
            ],
            "style_elder": 'Sắc thái miền Trung: xưng "con" gọi "{pronoun}", mở đầu "Dạ", giọng mộc mạc chân thành, lễ phép và rõ ràng.',
            "style_peer": 'Sắc thái miền Trung: xưng "em", mở đầu "Dạ", giọng chân thành mộc mạc, gần gũi và rõ ràng.',
        },
        "nam": {
            "label": "Miền Nam",
            "keywords": [
                "nha",
                "nghen",
                "hen",
                "nè",
                "há",
                "hé",
                "giùm",
                "dùm",
                "xíu",
                "chút xíu",
                "hông",
                "hơm",
                "dzậy",
                "vậy á",
                "vậy nè",
                "quá trời",
                "luôn á",
                "ghê á",
                "coi giùm",
                "coi dùm",
                "coi thử",
                "xem giùm",
                "lấy giùm",
                "gửi giùm",
                "kiếm giùm",
                "mắc quá",
                "mắc vậy",
                "bữa nào",
                "bữa nay",
                "hồi nãy",
                "hổm rày",
                "trong nam",
                "trong này",
                "ship vô",
                "gửi vô",
                "kêu nhân viên",
                "con muốn",
                "con cần",
                "con hỏi",
                "con đặt",
                "con mua",
                "con xem",
                "con cảm ơn",
            ],
            "locations": [
                "sài gòn",
                "tp.hcm",
                "tphcm",
                "hồ chí minh",
                "bình dương",
                "đồng nai",
                "bà rịa",
                "vũng tàu",
                "bình phước",
                "tây ninh",
                "long an",
                "tiền giang",
                "bến tre",
                "trà vinh",
                "vĩnh long",
                "đồng tháp",
                "an giang",
                "kiên giang",
                "cần thơ",
                "hậu giang",
                "sóc trăng",
                "bạc liêu",
                "cà mau",
                "sai gon",
                "ho chi minh",
                "can tho",
                "binh duong",
                "dong nai",
                "vung tau",
            ],
            "style_elder": 'Sắc thái miền Nam: xưng "con" gọi "{pronoun}", mở đầu bằng "Dạ" (tránh "Vâng"), thêm tiểu từ nhẹ vừa đủ "nha / xíu / giùm con", ấm áp chân thành, không viết tắt và không kéo dài chữ quá đà.',
            "style_peer": 'Sắc thái miền Nam: xưng "em", mở đầu bằng "Dạ" (tránh "Vâng"), thêm tiểu từ nhẹ vừa đủ "nha / xíu / giùm em", ấm áp chân thành, không viết tắt và không kéo dài chữ quá đà.',
        },
    },
}


def _clean_term_list(items: Any, fallback: list[str]) -> list[str]:
    if not isinstance(items, list):
        items = fallback
    out: list[str] = []
    seen: set[str] = set()
    for raw in items:
        val = str(raw or "").strip()
        low = val.lower()
        if val and low not in seen:
            seen.add(low)
            out.append(low)
    return out


def _normalize_region_rules(raw: dict[str, Any] | None) -> dict[str, Any]:
    rules = copy.deepcopy(DEFAULT_REGION_RULES)
    if not isinstance(raw, dict):
        return rules
    if "enabled" in raw:
        rules["enabled"] = bool(raw["enabled"])
    if "noise_phrases" in raw:
        rules["noise_phrases"] = _clean_term_list(raw["noise_phrases"], rules["noise_phrases"])
    raw_regions = raw.get("regions") if isinstance(raw.get("regions"), dict) else {}
    for code, default_cfg in rules["regions"].items():
        override = raw_regions.get(code)
        if not isinstance(override, dict):
            continue
        if isinstance(override.get("label"), str) and override["label"].strip():
            default_cfg["label"] = override["label"].strip()
        if "keywords" in override:
            default_cfg["keywords"] = _clean_term_list(override["keywords"], default_cfg["keywords"])
        if "locations" in override:
            default_cfg["locations"] = _clean_term_list(override["locations"], default_cfg["locations"])
        if isinstance(override.get("style_elder"), str):
            default_cfg["style_elder"] = override["style_elder"].strip()
        if isinstance(override.get("style_peer"), str):
            default_cfg["style_peer"] = override["style_peer"].strip()
    return rules


def load_region_rules() -> dict[str, Any]:
    """Đọc cấu hình bộ nhận diện 3 vùng miền (cache theo mtime; mặc định sạch nếu chưa có file)."""
    path = DATA_DIR / "region_rules.json"
    return _load_cached_json(path, lambda: copy.deepcopy(DEFAULT_REGION_RULES), _normalize_region_rules)


def save_region_rules(payload: dict[str, Any]) -> dict[str, Any]:
    """Lưu cấu hình bộ nhận diện 3 vùng miền xuống DATA_DIR/region_rules.json."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    normalized = _normalize_region_rules(payload)
    path = DATA_DIR / "region_rules.json"
    _atomic_write_text(path, json.dumps(normalized, ensure_ascii=False, indent=2) + "\n")
    _JSON_FILE_CACHE.pop(str(path), None)
    llm_mod = sys.modules.get("app.llm_client")
    if llm_mod is not None and hasattr(llm_mod, "clear_llm_cache"):
        llm_mod.clear_llm_cache()
    return normalized


def reset_region_rules() -> dict[str, Any]:
    """Khôi phục bộ nhận diện 3 vùng miền về mặc định chuẩn."""
    path = DATA_DIR / "region_rules.json"
    if path.exists():
        path.unlink()
    _JSON_FILE_CACHE.pop(str(path), None)
    llm_mod = sys.modules.get("app.llm_client")
    if llm_mod is not None and hasattr(llm_mod, "clear_llm_cache"):
        llm_mod.clear_llm_cache()
    return copy.deepcopy(DEFAULT_REGION_RULES)


POLICY_ORDER: tuple[str, ...] = (
    "thanh_toan",
    "khieu_nai",
    "van_chuyen",
    "bao_mat",
    "chu_quan",
    "doi_tra",
    "bao_hanh",
    "kiem_hang",
)

DEFAULT_POLICIES: dict[str, dict[str, Any]] = {
    "thanh_toan": {
        "title": "Thanh toán & Chuyển khoản",
        "cues": "thanh toán, chuyển khoản, stk, số tài khoản, cod, tiền mặt, hợp đồng sỉ",
        "enabled": False,
        "content": "",
    },
    "khieu_nai": {
        "title": "Xử lý khiếu nại",
        "cues": "khiếu nại, phản ánh, thái độ, góp ý, đền bù, giải quyết bao lâu",
        "enabled": False,
        "content": "",
    },
    "van_chuyen": {
        "title": "Vận chuyển & Giao nhận",
        "cues": "vận chuyển, giao nhận, phí ship, giao hàng bao lâu, mấy ngày nhận, hóa đơn tài chính, phiếu xuất kho, chứng từ, nguyên đai nguyên kiện, hư hỏng khi vận chuyển, chậm giao",
        "enabled": False,
        "content": "",
    },
    "bao_mat": {
        "title": "Bảo mật thông tin khách hàng",
        "cues": "bảo mật, thông tin cá nhân, thu thập thông tin gì, lưu trữ bao lâu, xóa dữ liệu, chỉnh sửa thông tin, lộ sđt, chia sẻ bên thứ ba",
        "enabled": False,
        "content": "",
    },
    "chu_quan": {
        "title": "Thông tin chủ quản TMĐT",
        "cues": "chủ quản, bộ công thương, mã số thuế, mst, pháp nhân, giấy phép",
        "enabled": False,
        "content": "",
    },
    "doi_tra": {
        "title": "Đổi trả & Hoàn tiền",
        "cues": "đổi trả, hoàn tiền, trả hàng, gửi lại hàng",
        "enabled": False,
        "content": "",
    },
    "bao_hanh": {
        "title": "Chính sách bảo hành",
        "cues": "bảo hành, lỗi nhà sản xuất, điều kiện bảo hành",
        "enabled": False,
        "content": "",
    },
    "kiem_hang": {
        "title": "Kiểm hàng & Thử hàng",
        "cues": "kiểm hàng, đồng kiểm, bóc hộp, thử hàng, từ chối nhận",
        "enabled": False,
        "content": "",
    },
}


def normalize_policies_payload(
    data: dict[str, Any] | None, base: dict[str, Any] | None = None
) -> dict[str, Any]:
    """Chuẩn hóa payload 8 thẻ chính sách toàn văn, giữ thứ tự khóa cố định."""
    if data is not None and not isinstance(data, dict):
        raise ValueError("Cấu hình chính sách phải là JSON object.")

    src = data or {}
    in_map = src.get("policies") if isinstance(src.get("policies"), dict) else src
    base_map = (
        base.get("policies")
        if isinstance(base, dict) and isinstance(base.get("policies"), dict)
        else {}
    )

    out: dict[str, dict[str, Any]] = {}
    for key in POLICY_ORDER:
        default_item = DEFAULT_POLICIES[key]
        base_item = base_map.get(key) if isinstance(base_map.get(key), dict) else {}
        in_item = in_map.get(key) if isinstance(in_map.get(key), dict) else {}

        title = str(in_item.get("title") or base_item.get("title") or default_item["title"]).strip()
        cues = str(in_item.get("cues") or base_item.get("cues") or default_item["cues"]).strip()
        enabled = bool(
            in_item["enabled"]
            if "enabled" in in_item
            else base_item.get("enabled", default_item["enabled"])
        )
        content = str(
            in_item["content"]
            if "content" in in_item
            else base_item.get("content", default_item["content"])
        ).strip()

        out[key] = {
            "title": title or default_item["title"],
            "cues": cues or default_item["cues"],
            "enabled": enabled,
            "content": content,
        }
    return {"policies": out}


def load_policies() -> dict[str, Any]:
    """Đọc 8 mảng chính sách từ DATA_DIR/policies.json (cache theo mtime; trả vỏ rỗng sạch nếu chưa có)."""
    path = DATA_DIR / "policies.json"
    return _load_cached_json(path, lambda: normalize_policies_payload({}), normalize_policies_payload)


def save_policies(data: dict[str, Any]) -> dict[str, Any]:
    """Chuẩn hóa và lưu 8 mảng chính sách xuống DATA_DIR/policies.json."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    current = load_policies()
    normalized = normalize_policies_payload(data, base=current)
    path = DATA_DIR / "policies.json"
    _atomic_write_text(path, json.dumps(normalized, ensure_ascii=False, indent=2) + "\n")
    _JSON_FILE_CACHE.pop(str(path), None)
    notify_agent_data_changed()
    return normalized
