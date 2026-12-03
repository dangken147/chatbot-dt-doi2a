"""Cấu hình trung tâm cho Chatbot AI Siêu Thị DT."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
STATIC_DIR = BASE_DIR / "static"

load_dotenv(BASE_DIR / ".env")


class Settings:
    """Đọc cấu hình từ biến môi trường (.env)."""

    def __init__(self) -> None:
        self.reload()

    def reload(self) -> None:
        load_dotenv(BASE_DIR / ".env", override=True)
        self.llm_mode: str = os.getenv("LLM_MODE", "auto").strip().lower()
        self.llm_base_url: str = os.getenv("LLM_BASE_URL", "").strip().rstrip("/")
        self.llm_api_key: str = os.getenv("LLM_API_KEY", "").strip()
        self.llm_model: str = os.getenv("LLM_MODEL", "qwen-4b").strip()
        self.llm_timeout_sec: float = float(os.getenv("LLM_TIMEOUT_SEC", "8"))

        self.meta_verify_token: str = os.getenv(
            "META_VERIFY_TOKEN", "dt_doi2a_verify_2026"
        ).strip()
        self.meta_page_access_token: str = os.getenv(
            "META_PAGE_ACCESS_TOKEN", ""
        ).strip()

        self.gsheet_id: str = os.getenv("GSHEET_ID", "").strip()
        self.gsheet_creds_path: Path = BASE_DIR / os.getenv(
            "GSHEET_CREDS_PATH", "credentials.json"
        ).strip()

        self.app_host: str = os.getenv("APP_HOST", "127.0.0.1").strip()
        self.app_port: int = int(os.getenv("APP_PORT", "8000"))
        db_path_env = os.getenv("DB_PATH", "dt_chatbot.db").strip()
        self.db_path: Path = (
            Path(db_path_env) if Path(db_path_env).is_absolute() else BASE_DIR / db_path_env
        )
        self.prompt_version_file: Path = BASE_DIR / os.getenv(
            "PROMPT_VERSION_FILE", "data/prompts/system_prompt_v1_2026-12-04.txt"
        ).strip()

    @property
    def has_live_llm_config(self) -> bool:
        return bool(self.llm_base_url and self.llm_api_key)

    @property
    def has_gsheet_config(self) -> bool:
        return bool(self.gsheet_id and self.gsheet_creds_path.exists())


settings = Settings()


def load_system_prompt() -> str:
    """Đọc nội dung System Prompt theo phiên bản có ngày."""
    if settings.prompt_version_file.exists():
        return settings.prompt_version_file.read_text(encoding="utf-8").strip()
    return "Bạn là Trợ lý AI của Siêu Thị DT. Trả lời ngắn gọn 2-3 câu, đúng kho dữ liệu."


def load_company_profile() -> dict[str, Any]:
    """Đọc hồ sơ công ty chuẩn (bản 09/2025 + 5 GCN 2027-2028)."""
    path = DATA_DIR / "company_profile.json"
    return json.loads(path.read_text(encoding="utf-8"))


def load_promotions() -> dict[str, Any]:
    """Đọc cấu hình phí ship và khuyến mãi."""
    path = DATA_DIR / "promotions.json"
    return json.loads(path.read_text(encoding="utf-8"))
