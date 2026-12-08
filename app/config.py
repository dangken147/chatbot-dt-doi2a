"""Cấu hình trung tâm, đọc/lưu nóng .env, danh tính thương hiệu, Prompt phiên bản & Khuyến mãi."""

from __future__ import annotations

import copy
import json
import os
import re
from datetime import datetime
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
PROMPTS_DIR = DATA_DIR / "prompts"
STATIC_DIR = BASE_DIR / "static"
ENV_PATH = BASE_DIR / ".env"

load_dotenv(ENV_PATH)

ALLOWED_ENV_KEYS = {
    "LLM_MODE",
    "LLM_PRIMARY_PROVIDER",
    "LLM_FALLBACK_ENABLED",
    "LLM_BASE_URL",
    "LLM_API_KEY",
    "LLM_MODEL",
    "UPBASE_BASE_URL",
    "UPBASE_API_KEY",
    "VISION_MODEL",
    "LLM_TIMEOUT_SEC",
    "COMPACT_AFTER_MESSAGES",
    "COMPACT_KEEP_RECENT",
    "META_VERIFY_TOKEN",
    "META_PAGE_ACCESS_TOKEN",
    "GSHEET_ID",
    "GSHEET_CREDS_PATH",
    "PROMPT_VERSION_FILE",
}

SECRET_ENV_KEYS = {"LLM_API_KEY", "UPBASE_API_KEY", "META_PAGE_ACCESS_TOKEN"}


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
        self.upbase_base_url: str = (
            os.getenv("UPBASE_BASE_URL", "https://ai.upbase.vn/v1").strip()
            or "https://ai.upbase.vn/v1"
        ).rstrip("/")
        self.upbase_api_key: str = os.getenv("UPBASE_API_KEY", "").strip()
        self.vision_model: str = os.getenv("VISION_MODEL", "").strip()
        self.llm_timeout_sec: float = float(os.getenv("LLM_TIMEOUT_SEC", "8"))
        self.compact_after_messages: int = max(
            0, int(os.getenv("COMPACT_AFTER_MESSAGES", "6") or "6")
        )
        self.compact_keep_recent: int = max(
            2, int(os.getenv("COMPACT_KEEP_RECENT", "4") or "4")
        )

        self.meta_verify_token: str = os.getenv("META_VERIFY_TOKEN", "").strip()
        self.meta_page_access_token: str = os.getenv(
            "META_PAGE_ACCESS_TOKEN", ""
        ).strip()
        self.admin_password: str = os.getenv("ADMIN_PASSWORD", "").strip()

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
        prompt_env = os.getenv("PROMPT_VERSION_FILE", "").strip()
        self.prompt_version_file: Path | None = (BASE_DIR / prompt_env) if prompt_env else None

    @property
    def has_openai_config(self) -> bool:
        return bool(self.llm_base_url and self.llm_api_key)

    @property
    def has_upbase_config(self) -> bool:
        return bool(self.upbase_base_url and self.upbase_api_key)

    @property
    def has_live_llm_config(self) -> bool:
        return self.has_openai_config or self.has_upbase_config

    def active_provider_order(self) -> list[str]:
        """Trả thứ tự provider đủ cấu hình theo Primary và tùy chọn Dự phòng."""
        secondary = "upbase" if self.llm_primary_provider == "openai" else "openai"
        candidates = [self.llm_primary_provider]
        if self.llm_fallback_enabled:
            candidates.append(secondary)
        return [
            p
            for p in candidates
            if (p == "openai" and self.has_openai_config)
            or (p == "upbase" and self.has_upbase_config)
        ]

    @property
    def effective_vision_model(self) -> str:
        if self.vision_model:
            return self.vision_model
        if "groq.com" in self.llm_base_url.lower():
            return "meta-llama/llama-4-scout-17b-16e-instruct"
        return ""

    @property
    def has_meta_token(self) -> bool:
        return bool(self.meta_page_access_token)

    @property
    def has_gsheet_config(self) -> bool:
        return bool(self.gsheet_id and self.gsheet_creds_path.exists())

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
            "UPBASE_BASE_URL": self.upbase_base_url,
            "UPBASE_API_KEY": mask_secret(self.upbase_api_key),
            "UPBASE_API_KEY_SET": bool(self.upbase_api_key),
            "VISION_MODEL": self.vision_model,
            "EFFECTIVE_VISION_MODEL": self.effective_vision_model,
            "LLM_TIMEOUT_SEC": self.llm_timeout_sec,
            "COMPACT_AFTER_MESSAGES": self.compact_after_messages,
            "COMPACT_KEEP_RECENT": self.compact_keep_recent,
            "META_VERIFY_TOKEN": self.meta_verify_token,
            "META_PAGE_ACCESS_TOKEN": mask_secret(self.meta_page_access_token),
            "META_PAGE_ACCESS_TOKEN_SET": bool(self.meta_page_access_token),
            "GSHEET_ID": self.gsheet_id,
            "GSHEET_CREDS_PATH": str(self.gsheet_creds_path.relative_to(BASE_DIR))
            if str(self.gsheet_creds_path).startswith(str(BASE_DIR))
            else str(self.gsheet_creds_path),
            "GSHEET_CONFIGURED": self.has_gsheet_config,
            "PROMPT_VERSION_FILE": (
                str(self.prompt_version_file.relative_to(BASE_DIR)).replace("\\", "/")
                if self.prompt_version_file and str(self.prompt_version_file).startswith(str(BASE_DIR))
                else (str(self.prompt_version_file) if self.prompt_version_file else "")
            ),
            "APP_PORT": self.app_port,
        }


settings = Settings()


def save_env_settings(updates: dict[str, Any]) -> dict[str, Any]:
    """
    Cập nhật an toàn các khóa được phép vào file .env local rồi nạp lại nóng.
    Không ghi đè khóa bí mật nếu người dùng giữ nguyên chuỗi che (••••) hoặc bỏ trống khi chưa yêu cầu xóa.
    """
    existing_lines: list[str] = []
    if ENV_PATH.exists():
        existing_lines = ENV_PATH.read_text(encoding="utf-8").splitlines()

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
        filtered[k] = val_str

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

    ENV_PATH.write_text("\n".join(new_lines).rstrip() + "\n", encoding="utf-8")
    for key, val in filtered.items():
        os.environ[key] = val
    settings.reload()
    return settings.to_safe_dict()


def load_bot_identity() -> dict[str, Any]:
    """Đọc danh xưng thương hiệu và văn phong cấu hình nóng từ tab Context (mặc định trống)."""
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
    if not path.exists():
        return default_data
    try:
        loaded = json.loads(path.read_text(encoding="utf-8"))
        return {**default_data, **loaded}
    except Exception:
        return default_data


def save_bot_identity(data: dict[str, Any]) -> dict[str, Any]:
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
    path.write_text(json.dumps(current, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return current


def load_system_prompt() -> str:
    """Đọc nội dung System Prompt theo phiên bản đang kích hoạt (trống nếu chưa tạo)."""
    identity = load_bot_identity()
    if settings.prompt_version_file and settings.prompt_version_file.exists():
        raw = settings.prompt_version_file.read_text(encoding="utf-8").strip()
        if identity["brand_name"]:
            raw = raw.replace("{brand_name}", identity["brand_name"])
        return raw
    return ""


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
    target.write_text(content.strip() + "\n", encoding="utf-8")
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
    """Đọc hồ sơ công ty chuẩn (bản 09/2025 + 5 GCN 2027-2028)."""
    path = DATA_DIR / "company_profile.json"
    return json.loads(path.read_text(encoding="utf-8"))


def save_company_profile(data: dict[str, Any]) -> dict[str, Any]:
    """Lưu cập nhật hồ sơ công ty chuẩn."""
    path = DATA_DIR / "company_profile.json"
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return data


def load_promotions() -> dict[str, Any]:
    """Đọc cấu hình phí ship và khuyến mãi."""
    path = DATA_DIR / "promotions.json"
    return json.loads(path.read_text(encoding="utf-8"))


def save_promotions(data: dict[str, Any]) -> dict[str, Any]:
    """Lưu nóng cấu hình khuyến mãi và phí ship."""
    path = DATA_DIR / "promotions.json"
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return data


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
    """Đọc cấu hình bộ nhận diện 3 vùng miền (nếu chưa có file riêng thì dùng mặc định sạch)."""
    path = DATA_DIR / "region_rules.json"
    if not path.exists():
        return copy.deepcopy(DEFAULT_REGION_RULES)
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        raw = None
    return _normalize_region_rules(raw)


def save_region_rules(payload: dict[str, Any]) -> dict[str, Any]:
    """Lưu cấu hình bộ nhận diện 3 vùng miền xuống DATA_DIR/region_rules.json."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    normalized = _normalize_region_rules(payload)
    path = DATA_DIR / "region_rules.json"
    path.write_text(json.dumps(normalized, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return normalized


def reset_region_rules() -> dict[str, Any]:
    """Khôi phục bộ nhận diện 3 vùng miền về mặc định chuẩn."""
    path = DATA_DIR / "region_rules.json"
    if path.exists():
        path.unlink()
    return copy.deepcopy(DEFAULT_REGION_RULES)
