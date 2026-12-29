"""FastAPI Server cho Chatbot AI Đội 2A — Facebook Fanpage Webhook & Trang Quản Trị 5 Phân Hệ."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import hmac
import json
import logging
import re
import sqlite3
import sys
import time
from contextlib import asynccontextmanager
from typing import Any
from urllib.parse import urlparse

import httpx
from fastapi import BackgroundTasks, FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app.agent_core import clear_agent_cooldowns, get_agent_circuit_status
from app.config import (
    SEED_DATA_DIR,
    STATIC_DIR,
    resolve_state_dir,
    activate_prompt_version,
    export_promotions_csv,
    export_promotions_template_csv,
    import_promotions_csv,
    list_prompt_versions,
    load_bot_identity,
    load_company_profile,
    load_policies,
    load_promotions,
    load_region_rules,
    load_system_prompt,
    reset_region_rules,
    save_bot_identity,
    save_company_profile,
    save_env_settings,
    save_policies,
    save_promotions,
    save_prompt_version,
    save_region_rules,
    settings,
)
from app.database import BUG_CATEGORIES, BUG_STATUSES, Database
from app.dashboard import dashboard_summary
from app.debouncer import MessageDebouncer
from app.engine import ChatEngine, format_compact_summary
from app.guardrails import COMPACT_CHARS_PER_MSG
from app.llm_client import (
    MAX_AGENT_REPLY_CHARS,
    _unwrap_openai_payload,
    build_llm_payload,
    clear_llm_cache,
    close_llm_http_clients,
    extract_upbase_reply,
    get_llm_cache_stats,
    is_reasoning_model,
)
from app.pricing import VALID_SALES_CHANNELS, is_online_product
from app.product_images import (
    delete_custom_product_image,
    has_custom_product_image,
    product_image_path,
    product_image_url,
    save_custom_product_image,
)
from app.pronoun import VALID_PRONOUNS, VALID_REGIONS, inspect_region_signals
from app.sheets_sync import (
    get_last_sheet_sync_error,
    sync_order_to_sheet,
    sync_orders_batch,
    sync_support_to_sheet,
    sync_tickets_batch,
    test_gsheet_connection,
    update_order_status_in_sheet,
    update_ticket_status_in_sheet,
)
from app.vision import ALLOWED_IMAGE_MIMES, MAX_IMAGE_BYTES, extract_product_from_image
from app.zalo_bot import (
    ZaloBotError,
    build_simulated_update,
    get_me as zalo_get_me,
    normalize_update,
    safe_bot_name,
    send_photo as zalo_send_photo,
    send_photo_file as zalo_send_photo_file,
    send_text as zalo_send_text,
    set_webhook as zalo_set_webhook,
    verify_webhook_secret,
)

logger = logging.getLogger(__name__)

# Đảm bảo console Windows xuất tiếng Việt UTF-8 không lỗi
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

@asynccontextmanager
async def _lifespan(_app: FastAPI):
    try:
        yield
    finally:
        await _webhook_debouncer.flush_all()
        await close_llm_http_clients()


app = FastAPI(
    title="Chatbot Fanpage Admin — Đội 2A",
    version="2.1.0",
    description="Hệ thống Chatbot Facebook Fanpage (Meta Webhook) + Trang Quản Trị Dữ Liệu 5 Phân Hệ + API POST /api/chat.",
    lifespan=_lifespan,
)

PUBLIC_PATHS = {"/webhook", "/webhook/zalo", "/api/health"}
CHAT_API_PATHS = {"/api/chat", "/api/chat/image", "/api/reset"}
MAX_CSV_BYTES = 5 * 1024 * 1024
MAX_WEBHOOK_BYTES = 1 * 1024 * 1024
_TRUSTED_PROXY_HOSTS = frozenset({"127.0.0.1", "::1", "testclient"})

# Giữ tham chiếu hàm gốc để phân biệt "đang bị monkeypatch trong test" và chạy batch thật.
_ORIG_SYNC_ORDER = sync_order_to_sheet
_ORIG_SYNC_SUPPORT = sync_support_to_sheet
_sync_sheets_lock = asyncio.Lock()


class _SlidingWindowCounter:
    """Bộ đếm cửa sổ trượt nhẹ trong RAM để chặn dò mật khẩu và flood API."""

    def __init__(self, limit: int, window_sec: float) -> None:
        self.limit = limit
        self.window_sec = window_sec
        self._hits: dict[str, list[float]] = {}

    def _prune(self, key: str, now: float) -> list[float]:
        cutoff = now - self.window_sec
        vals = [t for t in self._hits.get(key, ()) if t > cutoff]
        if vals:
            self._hits[key] = vals
        else:
            self._hits.pop(key, None)
        if len(self._hits) > 1024:
            for k in list(self._hits.keys()):
                if not any(t > cutoff for t in self._hits.get(k, ())):
                    self._hits.pop(k, None)
            if len(self._hits) > 1024:
                overflow = len(self._hits) - 1024
                for k in list(self._hits.keys())[:overflow]:
                    self._hits.pop(k, None)
        return vals

    def is_blocked(self, key: str) -> bool:
        return len(self._prune(key, time.monotonic())) >= self.limit

    def record(self, key: str) -> int:
        now = time.monotonic()
        vals = self._prune(key, now)
        vals.append(now)
        self._hits[key] = vals
        return len(vals)

    def allow(self, key: str) -> bool:
        now = time.monotonic()
        vals = self._prune(key, now)
        if len(vals) >= self.limit:
            return False
        vals.append(now)
        self._hits[key] = vals
        return True


class _WebhookDeduper:
    """Bộ nhớ đệm TTL chống xử lý trùng sự kiện Meta (mid) / Zalo (message_id)."""

    _IGNORED_IDS = frozenset({"", "m_simulated_local", "zalo_simulated_local"})

    def __init__(self, ttl_sec: float = 600.0, max_items: int = 2000) -> None:
        self.ttl_sec = ttl_sec
        self.max_items = max_items
        self._seen: dict[str, float] = {}

    def seen_or_mark(self, key: str, raw_id: str) -> bool:
        if raw_id in self._IGNORED_IDS:
            return False
        now = time.monotonic()
        if len(self._seen) >= self.max_items:
            expired = [k for k, exp in self._seen.items() if exp <= now]
            for k in expired:
                self._seen.pop(k, None)
            if len(self._seen) >= self.max_items:
                for k in list(self._seen.keys())[: self.max_items // 2]:
                    self._seen.pop(k, None)
        exp = self._seen.get(key, 0.0)
        if exp > now:
            return True
        self._seen[key] = now + self.ttl_sec
        return False


_auth_fail_limiter = _SlidingWindowCounter(limit=15, window_sec=300.0)
_chat_rate_limiter = _SlidingWindowCounter(limit=240, window_sec=60.0)
_webhook_deduper = _WebhookDeduper(ttl_sec=600.0, max_items=2000)
_webhook_debouncer = MessageDebouncer(
    idle_sec=settings.webhook_debounce_sec,
    max_wait_sec=settings.webhook_debounce_max_sec,
)


def _get_client_ip(request: Request) -> str:
    """Lấy IP thực sau tunnel cục bộ (ngrok/cloudflared): ưu tiên phần tử cuối X-Forwarded-For do proxy gắn."""
    host = (request.client.host if request.client else "") or "unknown"
    if host in _TRUSTED_PROXY_HOSTS:
        xff = (request.headers.get("x-forwarded-for") or "").strip()
        if xff:
            rightmost = xff.rsplit(",", 1)[-1].strip()
            if rightmost:
                return rightmost[:64]
        cf_ip = (request.headers.get("cf-connecting-ip") or "").strip()
        if cf_ip:
            return cf_ip[:64]
    return host


async def _read_bounded_body(request: Request, max_bytes: int) -> bytes:
    """Đọc body theo stream có giới hạn cứng để tránh phình RAM trước khi trả 413."""
    cl = (request.headers.get("content-length") or "").strip()
    if cl.isdigit() and int(cl) > max_bytes:
        raise HTTPException(status_code=413, detail="Payload webhook vượt quá giới hạn 1MB.")
    chunks: list[bytes] = []
    total = 0
    async for chunk in request.stream():
        if not chunk:
            continue
        total += len(chunk)
        if total > max_bytes:
            raise HTTPException(status_code=413, detail="Payload webhook vượt quá giới hạn 1MB.")
        chunks.append(chunk)
    return b"".join(chunks)


def _is_admin_basic_authorized(request: Request) -> bool:
    expected = settings.admin_password
    if not expected:
        return True
    auth_header = request.headers.get("authorization", "")
    if not auth_header.lower().startswith("basic "):
        return False
    try:
        decoded = base64.b64decode(auth_header[6:].strip()).decode("utf-8")
        _, password = decoded.split(":", 1)
        return hmac.compare_digest(password, expected)
    except Exception:
        return False


def _attach_chat_cors(response, path: str):
    if path in CHAT_API_PATHS:
        response.headers["Access-Control-Allow-Origin"] = "*"
        response.headers["Access-Control-Allow-Methods"] = "POST, OPTIONS"
        response.headers["Access-Control-Allow-Headers"] = "Content-Type, Authorization, X-Chat-Api-Key"
    return response


async def _call_next_with_chat_cors(request: Request, call_next, path: str):
    if path not in CHAT_API_PATHS:
        return await call_next(request)
    try:
        resp = await call_next(request)
    except Exception:
        logger.exception("Unhandled error on chat endpoint %s", path)
        resp = PlainTextResponse(content="Internal Server Error", status_code=500)
    return _attach_chat_cors(resp, path)


@app.middleware("http")
async def admin_basic_auth(request: Request, call_next):
    """Khóa Trang Quản Trị bằng ADMIN_PASSWORD; chỉ mở CORS wildcard và CHAT_API_KEY cho nhóm /api/chat."""
    path = request.url.path
    if request.method == "OPTIONS" and path in CHAT_API_PATHS:
        return _attach_chat_cors(PlainTextResponse(content="", status_code=204), path)
    if path in PUBLIC_PATHS or path.startswith("/product-images/"):
        return await call_next(request)

    client_ip = _get_client_ip(request)
    if path in CHAT_API_PATHS and not _chat_rate_limiter.allow(client_ip):
        return _attach_chat_cors(PlainTextResponse(content="Too Many Requests", status_code=429), path)

    expected = settings.admin_password
    if not expected:
        return await _call_next_with_chat_cors(request, call_next, path)

    if _auth_fail_limiter.is_blocked(client_ip):
        return _attach_chat_cors(PlainTextResponse(content="Too Many Requests", status_code=429), path)

    # Phân quyền riêng cho Website tích hợp: CHAT_API_KEY chỉ mở 3 endpoint chat, không vào Admin
    if path in CHAT_API_PATHS and settings.chat_api_key:
        chat_key = (request.headers.get("x-chat-api-key") or "").strip()
        auth_h = request.headers.get("authorization", "")
        if not chat_key and auth_h.lower().startswith("bearer "):
            chat_key = auth_h[7:].strip()
        if chat_key:
            if hmac.compare_digest(chat_key, settings.chat_api_key):
                return await _call_next_with_chat_cors(request, call_next, path)
            _auth_fail_limiter.record(client_ip)
            return _attach_chat_cors(
                PlainTextResponse(
                    content="Unauthorized",
                    status_code=401,
                    headers={"WWW-Authenticate": 'Basic realm="Chatbot DT Doi 2A Admin"'},
                ),
                path,
            )

    auth_header = request.headers.get("authorization", "")
    if auth_header.lower().startswith("basic "):
        if _is_admin_basic_authorized(request):
            return await _call_next_with_chat_cors(request, call_next, path)
        _auth_fail_limiter.record(client_ip)

    return _attach_chat_cors(
        PlainTextResponse(
            content="Unauthorized",
            status_code=401,
            headers={"WWW-Authenticate": 'Basic realm="Chatbot DT Doi 2A Admin"'},
        ),
        path,
    )

db = Database()
if resolve_state_dir() is not None:
    db.seed_from_json_if_empty(
        SEED_DATA_DIR / "seed_products.json",
        SEED_DATA_DIR / "seed_qa.json",
    )
engine = ChatEngine(db)

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


# =========================================================================
# PYDANTIC MODELS
# =========================================================================
class ChatRequest(BaseModel):
    user_id: str = Field("fb_test_user", max_length=128)
    message: str = Field("", max_length=1500)
    channel: str = Field("messenger", max_length=32)
    dry_run: bool = False
    customer_name: str = Field("", max_length=128)
    image_url: str = Field("", max_length=6_000_000)


class OperatorMessage(BaseModel):
    message: str = Field(..., min_length=1, max_length=1500)


class ConversationModeUpdate(BaseModel):
    mode: str


class ResetRequest(BaseModel):
    user_id: str = "fb_test_user"


class IdentityUpdate(BaseModel):
    brand_name: str | None = None
    short_name: str | None = None
    hotline: str | None = None
    website: str | None = None
    tone_style: str | None = None
    persona_rules: str | None = None
    greeting_text: str | None = None


class PromptCreate(BaseModel):
    content: str
    label: str = "edit"


class PromptActivate(BaseModel):
    filename: str


class QAUpsert(BaseModel):
    id: str = ""
    category: str = "gia"
    question: str
    exact_keywords: str = ""
    expanded_keywords: str = ""
    related_tags: str = ""
    answer: str
    is_trap: bool = False
    expected_behavior: str = ""


class ProductUpsert(BaseModel):
    sku: str
    stt: int = 0
    barcode: str = ""
    name: str
    brand: str = ""
    category: str = ""
    retail_price: int = Field(..., ge=0)
    retail_price_no_vat: int = 0
    target_users: list[str] = Field(default_factory=list)
    synonyms: list[str] = Field(default_factory=list)
    buy_url: str = ""
    notes: str = ""
    sales_channel: str = "online"


class SettingsUpdate(BaseModel):
    LLM_MODE: str | None = None
    LLM_PRIMARY_PROVIDER: str | None = None
    LLM_FALLBACK_ENABLED: bool | str | None = None
    LLM_BASE_URL: str | None = None
    LLM_API_KEY: str | None = None
    LLM_MODEL: str | None = None
    LLM_BACKUP_BASE_URL: str | None = None
    LLM_BACKUP_API_KEY: str | None = None
    LLM_BACKUP_MODEL: str | None = None
    LLM_AGENT_MODEL: str | None = None
    LLM_FALLBACK_MODEL: str | None = None
    LLM_AGENT_PRIMARY_TIMEOUT_SEC: str | float | None = None
    LLM_AGENT_FALLBACK_TIMEOUT_SEC: str | float | None = None
    WEBHOOK_DEBOUNCE_SEC: str | float | None = None
    WEBHOOK_DEBOUNCE_MAX_SEC: str | float | None = None
    UPBASE_BASE_URL: str | None = None
    UPBASE_API_KEY: str | None = None
    VISION_PROVIDER: str | None = None
    VISION_MODEL: str | None = None
    VISION_BASE_URL: str | None = None
    VISION_API_KEY: str | None = None
    LLM_TIMEOUT_SEC: str | float | None = None
    LLM_CACHE_TTL_SEC: str | int | None = None
    COMPACT_AFTER_MESSAGES: str | int | None = None
    COMPACT_KEEP_RECENT: str | int | None = None
    META_VERIFY_TOKEN: str | None = None
    META_PAGE_ACCESS_TOKEN: str | None = None
    META_APP_SECRET: str | None = None
    ZALO_BOT_TOKEN: str | None = None
    ZALO_BOT_WEBHOOK_SECRET: str | None = None
    ZALO_BOT_WEBHOOK_URL: str | None = None
    GSHEET_ID: str | None = None
    GSHEET_CREDS_PATH: str | None = None
    CHAT_API_KEY: str | None = None


class WebhookSimulateRequest(BaseModel):
    sender_id: str = ""
    text: str = ""
    is_echo: bool = False
    image_url: str = ""
    is_sticker: bool = False


class ZaloSimulateRequest(BaseModel):
    chat_id: str = ""
    text: str = ""
    image_url: str = ""


class StatusUpdate(BaseModel):
    status: str


class RegionTestRequest(BaseModel):
    message: str
    customer_name: str = ""


class SessionProfileUpdate(BaseModel):
    customer_pronoun: str | None = None
    customer_region: str | None = None


class BugReportCreate(BaseModel):
    source: str = "conversation"
    message_id: int | None = None
    user_id: str = ""
    channel: str = "web"
    category: str = "misunderstood"
    reporter: str = ""
    user_message: str = ""
    bot_reply: str = ""
    expected_reply: str = ""
    manual_transcript: str = ""


class BugReportUpdate(BaseModel):
    status: str | None = None
    category: str | None = None
    expected_reply: str | None = None
    resolution_note: str | None = None


# =========================================================================
# ADMIN FRONTEND & HEALTH
# =========================================================================
@app.get("/", include_in_schema=False)
async def serve_dashboard():
    index_path = STATIC_DIR / "index.html"
    if not index_path.exists():
        return PlainTextResponse("Không tìm thấy static/index.html", status_code=404)
    return FileResponse(str(index_path))


@app.get("/customer-sim", include_in_schema=False)
async def serve_customer_simulator():
    page_path = STATIC_DIR / "customer_sim.html"
    if not page_path.exists():
        return PlainTextResponse("Không tìm thấy static/customer_sim.html", status_code=404)
    return FileResponse(str(page_path))


@app.api_route("/product-images/{sku}", methods=["GET", "HEAD"], include_in_schema=False)
async def serve_product_image(sku: str):
    image_path = product_image_path(sku)
    if image_path is None:
        raise HTTPException(status_code=404, detail="Chưa có ảnh cho sản phẩm này")
    return FileResponse(str(image_path), headers={"Cache-Control": "public, max-age=3600"})


@app.get("/graph", include_in_schema=False)
async def serve_graph():
    graph_path = STATIC_DIR / "graph.html"
    if not graph_path.exists():
        return PlainTextResponse("Không tìm thấy static/graph.html", status_code=404)
    return FileResponse(str(graph_path), headers={"Cache-Control": "no-store, no-cache, must-revalidate"})


@app.get("/api/ai-topology")
async def api_ai_topology() -> dict[str, Any]:
    """Trả cấu trúc trực quan hóa AI + dữ liệu tri thức đang cấu hình (đã che 100% khóa bí mật)."""
    safe = settings.to_safe_dict()
    identity = load_bot_identity()
    company_profile = load_company_profile()
    prompt_text = load_system_prompt()
    versions = list_prompt_versions()
    promotions = load_promotions()
    policies_cfg = load_policies()
    policies_map = policies_cfg.get("policies") or {}
    policies_on = sum(
        1 for item in policies_map.values() if item.get("enabled") and (item.get("content") or "").strip()
    )
    region_rules = load_region_rules()
    products = db.get_all_products()
    qas = db.get_all_qa()
    convs = db.list_conversations()
    orders = db.list_orders()
    tickets = db.list_support_tickets()

    provider_host = urlparse(settings.llm_base_url).netloc if settings.llm_base_url else ""
    upbase_host = urlparse(settings.upbase_base_url).netloc if settings.upbase_base_url else ""
    eff_chat_model = settings.llm_agent_model or settings.llm_model
    is_reasoning = is_reasoning_model(eff_chat_model)
    with_barcode = sum(1 for p in products if (p.get("barcode") or "").strip())
    online_products_cnt = sum(1 for p in products if is_online_product(p))
    offline_products_cnt = len(products) - online_products_cnt
    traps = sum(1 for q in qas if q.get("is_trap"))

    promo_rules = promotions.get("promo_rules_demo") or {}
    bxy_enabled = bool((promo_rules.get("buy_x_get_y") or {}).get("enabled", False))
    otd_enabled = bool((promo_rules.get("order_threshold_discount") or {}).get("enabled", False))
    sku_promos_active = sum(
        1 for item in (promotions.get("sku_promos") or []) if isinstance(item, dict) and item.get("enabled")
    )
    allow_stacking = bool(promotions.get("allow_stacking", False))
    active_promo_count = int(bxy_enabled) + int(otd_enabled) + sku_promos_active

    reg_enabled = bool(region_rules.get("enabled", True))
    regs = region_rules.get("regions") or {}
    reg_counts = {
        code: {
            "keywords": len((regs.get(code) or {}).get("keywords") or []),
            "locations": len((regs.get(code) or {}).get("locations") or []),
        }
        for code in ("bac", "trung", "nam")
    }

    eff_vision = settings.effective_vision_model
    is_vision_auto = bool(not settings.vision_model and eff_vision)
    is_offline_mode = settings.llm_mode == "offline"
    openai_ready = bool(settings.has_openai_config and eff_chat_model)
    backup_ready = bool(settings.has_backup_openai_config and settings.llm_backup_models)
    upbase_ready = bool(settings.has_upbase_config)
    primary_ready = upbase_ready if settings.llm_primary_provider == "upbase" else openai_ready
    chat_status = (
        "off"
        if is_offline_mode
        else (
            "active"
            if (primary_ready or (settings.llm_fallback_enabled and (openai_ready or backup_ready or upbase_ready)))
            else "warn"
        )
    )
    upbase_status = "off" if is_offline_mode else ("active" if upbase_ready else "warn")
    vision_configured = bool(eff_vision and settings.has_vision_config)
    vision_status = (
        "off"
        if is_offline_mode
        else ("active" if vision_configured else "warn")
    )

    health_warnings: list[dict[str, str]] = []
    if is_offline_mode:
        health_warnings.append(
            {
                "level": "info",
                "message": "LLM_MODE=offline — Chatbot chạy Offline Hybrid (không gọi API AI).",
                "target_tab": "api",
                "target_subtab": "",
            }
        )
    elif chat_status == "warn":
        health_warnings.append(
            {
                "level": "warn",
                "message": "Chưa đủ cấu hình LLM (OpenAI/Groq hoặc Upbase AI) — đang rơi về Offline Hybrid.",
                "target_tab": "api",
                "target_subtab": "",
            }
        )
    if not is_offline_mode and not eff_vision:
        health_warnings.append(
            {
                "level": "warn",
                "message": "Chưa có Vision Model — ảnh sản phẩm sẽ tự chuyển nhân viên (Hướng 1).",
                "target_tab": "api",
                "target_subtab": "",
            }
        )
    if not prompt_text:
        health_warnings.append(
            {
                "level": "warn",
                "message": "Chưa kích hoạt System Prompt ở Tab Context — AI dùng chỉ dẫn mặc định tối thiểu.",
                "target_tab": "context",
                "target_subtab": "prompt",
            }
        )
    if products and with_barcode < len(products):
        health_warnings.append(
            {
                "level": "info",
                "message": f"{len(products) - with_barcode}/{len(products)} SKU chưa có mã Barcode (Vision OCR sẽ đối chiếu theo tên).",
                "target_tab": "sku",
                "target_subtab": "",
            }
        )
    if not settings.has_meta_token:
        health_warnings.append(
            {
                "level": "info",
                "message": "Chưa gắn META_PAGE_ACCESS_TOKEN — đang chạy chế độ test nội bộ / giả lập Webhook.",
                "target_tab": "api",
                "target_subtab": "",
            }
        )

    return {
        "ingress": {
            "meta_webhook": {
                "status": "active" if settings.has_meta_token else "warn",
                "token_masked": safe["META_PAGE_ACCESS_TOKEN"],
                "verify_token_set": bool(settings.meta_verify_token),
            },
            "zalo_bot": {
                "status": "active" if settings.has_zalo_bot_config else "warn",
                "token_masked": safe["ZALO_BOT_TOKEN"],
                "webhook_secret_set": bool(settings.zalo_bot_webhook_secret),
                "webhook_ready": settings.has_zalo_webhook_config,
                "webhook_path": "/webhook/zalo",
            },
            "web_api": {
                "status": "active",
                "admin_auth": bool(settings.admin_password),
            },
        },
        "knowledge": {
            "identity": {
                "brand_name": identity.get("brand_name", ""),
                "short_name": identity.get("short_name", ""),
                "hotline": identity.get("hotline", ""),
                "greeting_set": bool((identity.get("greeting_text") or "").strip()),
                "status": "active"
                if (identity.get("brand_name") and identity.get("hotline"))
                else "warn",
            },
            "company_profile": {
                "fields_count": len(company_profile),
                "status": "active" if company_profile else "warn",
            },
            "system_prompt": {
                "active_file": safe["PROMPT_VERSION_FILE"],
                "chars": len(prompt_text),
                "versions_count": len(versions),
                "status": "active" if prompt_text else "warn",
            },
            "qa": {
                "total": len(qas),
                "traps": traps,
                "status": "active" if qas else "warn",
            },
            "products": {
                "total": len(products),
                "online": online_products_cnt,
                "offline_only": offline_products_cnt,
                "with_barcode": with_barcode,
                "status": "active" if products else "warn",
            },
            "promotions": {
                "bxy_enabled": bxy_enabled,
                "otd_enabled": otd_enabled,
                "sku_promos_active": sku_promos_active,
                "allow_stacking": allow_stacking,
                "active_rules": active_promo_count,
                "status": "active" if active_promo_count > 0 else "off",
            },
            "policies": {
                "total": len(policies_map),
                "enabled": policies_on,
                "status": "active" if policies_on > 0 else "off",
            },
            "regions": {
                "enabled": reg_enabled,
                "counts": reg_counts,
                "status": "active" if reg_enabled else "off",
            },
        },
        "ai_core": {
            "llm_mode": settings.llm_mode,
            "primary_provider": settings.llm_primary_provider,
            "fallback_enabled": settings.llm_fallback_enabled,
            "provider_order": settings.active_provider_order(),
            "provider_host": provider_host,
            "chat_llm": {
                "model": eff_chat_model,
                "fallback_models": settings.llm_fallback_models,
                "provider_host": provider_host,
                "api_key_set": bool(settings.llm_api_key),
                "api_key_masked": safe["LLM_API_KEY"],
                "primary_provider": settings.llm_primary_provider,
                "fallback_enabled": settings.llm_fallback_enabled,
                "is_reasoning": is_reasoning,
                "temperature": 0.2,
                "max_tokens": 768 if is_reasoning else 512,
                "timeout_sec": settings.llm_agent_primary_timeout_sec,
                "status": chat_status,
            },
            "upbase_llm": {
                "base_url": settings.upbase_base_url,
                "provider_host": upbase_host,
                "api_key_set": bool(settings.upbase_api_key),
                "api_key_masked": safe["UPBASE_API_KEY"],
                "status": upbase_status,
            },
            "vision_llm": {
                "provider": settings.effective_vision_provider,
                "configured_model": settings.vision_model,
                "effective_model": eff_vision,
                "api_key_set": (
                    bool(settings.vision_api_key)
                    if settings.effective_vision_provider == "gemini"
                    else bool(settings.llm_api_key)
                ),
                "api_key_masked": (
                    safe["VISION_API_KEY"]
                    if settings.effective_vision_provider == "gemini"
                    else safe["LLM_API_KEY"]
                ),
                "base_url": (
                    settings.vision_base_url
                    if settings.effective_vision_provider == "gemini"
                    else settings.llm_base_url
                ),
                "is_auto_default": is_vision_auto,
                "max_mb": 4,
                "ssrf_guard": True,
                "status": vision_status,
            },
            "memory_compact": {
                "enabled": settings.compact_after_messages > 0,
                "threshold_messages": settings.compact_after_messages,
                "keep_recent": settings.compact_keep_recent,
                "sessions_count": len(convs),
                "status": "active" if settings.compact_after_messages > 0 else "off",
            },
        },
        "guardrails_and_outputs": {
            "output_verifier": {
                "max_chars": MAX_AGENT_REPLY_CHARS,
                "reminder_injection": True,
                "blocks": [
                    "Bịa giá / số liệu ngoài nguồn",
                    "Cam kết chữa bệnh",
                    "Freeship / khuyến mãi không có",
                    f"Trả lời dài quá {MAX_AGENT_REPLY_CHARS} ký tự",
                ],
                "status": "active",
            },
            "pronoun_engine": {
                "tiers": 3,
                "two_way_elder": True,
                "status": "active",
            },
            "sqlite_store": {
                "orders": len(orders),
                "tickets": len(tickets),
                "status": "active",
            },
            "gsheet_sync": {
                "configured": settings.has_gsheet_config,
                "sheet_id_set": bool(settings.gsheet_id),
                "status": "active" if settings.has_gsheet_config else "warn",
            },
        },
        "health_warnings": health_warnings,
    }


@app.get("/api/health")
async def health_check(request: Request) -> dict[str, Any]:
    if settings.admin_password:
        auth_header = request.headers.get("authorization", "")
        if not auth_header.lower().startswith("basic "):
            return {"status": "ok"}
        client_ip = _get_client_ip(request)
        if _auth_fail_limiter.is_blocked(client_ip):
            return {"status": "ok"}
        if not _is_admin_basic_authorized(request):
            _auth_fail_limiter.record(client_ip)
            return {"status": "ok"}
    identity = load_bot_identity()
    return {
        "status": "ok",
        "brand_name": identity["brand_name"],
        "short_name": identity.get("short_name", ""),
        "llm_mode": settings.llm_mode,
        "llm_configured": settings.has_live_llm_config,
        "llm_model": settings.llm_agent_model or settings.llm_model,
        "backup_llm_configured": settings.has_backup_openai_config,
        "llm_backup_model": (
            settings.llm_backup_models[0]
            if settings.llm_backup_models
            else settings.llm_backup_model
        ),
        "meta_configured": settings.has_meta_token,
        "zalo_bot_configured": settings.has_zalo_bot_config,
        "zalo_webhook_ready": settings.has_zalo_webhook_config,
        "gsheet_configured": settings.has_gsheet_config,
        "products_count": db.count_products(),
        "qa_count": db.count_qa(),
        "conversations_count": db.count_conversations(),
        "orders_count": db.count_orders(),
        "support_count": db.count_support_tickets(),
        "agent_circuit": get_agent_circuit_status(),
        "llm_cache": get_llm_cache_stats(),
    }


# =========================================================================
# CHAT API (Headless API cho Nhóm 1 & Kiểm thử nội bộ)
# =========================================================================
async def _record_human_mode_inbound(user_id: str, channel: str, message: str) -> None:
    """Lưu tin nhắn khách khi nhân viên đang tiếp quản hội thoại (không kích hoạt bot)."""
    async with engine._get_user_lock(user_id):
        session = db.get_session(user_id)
        history = session.get("history") or []
        history.append({"role": "user", "content": message})
        db.save_session(
            user_id, history, session.get("order_state") or {},
            session.get("last_products") or [], session.get("compact_state") or {},
            customer_pronoun=session.get("customer_pronoun") or "",
            customer_region=session.get("customer_region") or "",
        )
        db.append_chat_message(user_id, channel, "user", message, mode_used="human_handoff")


@app.post("/api/chat")
async def api_chat(req: ChatRequest, background_tasks: BackgroundTasks) -> dict[str, Any]:
    img = (req.image_url or "").strip()
    if not req.dry_run and db.get_conversation_mode(req.user_id) == "human":
        if img:
            raise HTTPException(status_code=409, detail="Nhân viên đang tiếp quản hội thoại; gửi ảnh chưa hỗ trợ trong chế độ này.")
        message = req.message.strip()
        if not message:
            raise HTTPException(status_code=400, detail="Tin nhắn không được để trống.")
        await _record_human_mode_inbound(req.user_id, req.channel, message)
        return {"reply": "", "intent": "human_handoff", "mode_used": "human_handoff", "support_saved": None}
    return await engine.chat(
        user_id=req.user_id,
        message=req.message,
        channel=req.channel,
        dry_run=req.dry_run,
        customer_name=req.customer_name,
        image_urls=[img] if img else None,
        background_tasks=background_tasks,
    )


def _sniff_upload_image_mime(data: bytes) -> str | None:
    """Xác định định dạng ảnh từ chữ ký nhị phân, không tin filename/content-type đơn lẻ."""
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if data.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    return None


@app.post("/api/chat/image")
async def api_chat_image(
    background_tasks: BackgroundTasks,
    image: UploadFile = File(...),
    user_id: str = Form("fb_test_user"),
    message: str = Form(""),
    channel: str = Form("messenger"),
    dry_run: bool = Form(False),
    customer_name: str = Form(""),
) -> dict[str, Any]:
    """Nhận ảnh multipart trực tiếp; file chỉ ở bộ nhớ/spool request, không lưu vào DB/thư mục dự án."""
    if not dry_run and db.get_conversation_mode(user_id) == "human":
        raise HTTPException(status_code=409, detail="Nhân viên đang tiếp quản hội thoại; gửi ảnh chưa hỗ trợ trong chế độ này.")
    try:
        raw = await image.read(MAX_IMAGE_BYTES + 1)
    finally:
        await image.close()

    if not raw:
        raise HTTPException(status_code=400, detail="Ảnh tải lên đang trống.")
    if len(raw) > MAX_IMAGE_BYTES:
        raise HTTPException(status_code=413, detail="Ảnh vượt quá giới hạn 4 MB.")

    actual_mime = _sniff_upload_image_mime(raw)
    if not actual_mime or actual_mime not in ALLOWED_IMAGE_MIMES:
        raise HTTPException(status_code=415, detail="Chỉ hỗ trợ ảnh JPEG, PNG hoặc WebP hợp lệ.")
    declared_mime = (image.content_type or "").split(";", 1)[0].strip().lower()
    if declared_mime == "image/jpg":
        declared_mime = "image/jpeg"
    if declared_mime and declared_mime != actual_mime:
        raise HTTPException(status_code=415, detail="Định dạng ảnh không khớp với nội dung file.")

    image_data_url = f"data:{actual_mime};base64,{base64.b64encode(raw).decode('ascii')}"
    return await engine.chat(
        user_id=(user_id or "fb_test_user").strip(),
        message=message or "",
        channel=(channel or "messenger").strip(),
        dry_run=dry_run,
        customer_name=customer_name or "",
        image_urls=[image_data_url],
        background_tasks=background_tasks,
    )


@app.post("/api/reset")
async def api_reset(req: ResetRequest) -> dict[str, Any]:
    async with engine._get_user_lock(req.user_id):
        db.reset_session(req.user_id)
    return {"status": "reset", "user_id": req.user_id}


# =========================================================================
# PHÂN HỆ 1: CONTEXT TÀI LIỆU (Danh tính, Hồ sơ công ty, System Prompt, Q&A)
# =========================================================================
@app.get("/api/context/identity")
async def api_get_identity() -> dict[str, Any]:
    return load_bot_identity()


@app.put("/api/context/identity")
async def api_update_identity(body: IdentityUpdate) -> dict[str, Any]:
    return save_bot_identity(body.model_dump(exclude_none=True))


@app.get("/api/context/company")
async def api_get_company() -> dict[str, Any]:
    return load_company_profile()


@app.put("/api/context/company")
async def api_update_company(request: Request) -> dict[str, Any]:
    try:
        data = await request.json()
    except (ValueError, json.JSONDecodeError):
        raise HTTPException(status_code=400, detail="Payload JSON không hợp lệ.") from None
    if not isinstance(data, dict):
        raise HTTPException(status_code=400, detail="Hồ sơ công ty phải là đối tượng JSON hợp lệ.")
    return save_company_profile(data)


@app.get("/api/context/prompts")
async def api_list_prompts() -> dict[str, Any]:
    versions = list_prompt_versions()
    return {"total": len(versions), "items": versions}


@app.post("/api/context/prompts")
async def api_create_prompt(body: PromptCreate) -> dict[str, Any]:
    if not body.content.strip():
        raise HTTPException(status_code=400, detail="Nội dung System Prompt không được để trống.")
    saved = save_prompt_version(body.content, label=body.label)
    return {"status": "ok", **saved, "items": list_prompt_versions()}


@app.post("/api/context/prompts/activate")
async def api_activate_prompt(body: PromptActivate) -> dict[str, Any]:
    try:
        res = activate_prompt_version(body.filename)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return {"status": "ok", **res, "items": list_prompt_versions()}


@app.get("/api/qa")
async def api_qa(q: str = "", category: str = "", trap_only: bool = False) -> dict[str, Any]:
    items = db.get_all_qa()
    if category.strip() and category != "all":
        items = [x for x in items if x["category"] == category.strip()]
    if trap_only:
        items = [x for x in items if x["is_trap"]]
    if q.strip():
        needle = q.strip().lower()
        items = [
            x
            for x in items
            if needle in x["id"].lower()
            or needle in x["question"].lower()
            or needle in x["answer"].lower()
            or needle in (x.get("exact_keywords") or "").lower()
            or needle in (x.get("expanded_keywords") or "").lower()
            or needle in (x.get("related_tags") or "").lower()
            or needle in (x.get("expected_behavior") or "").lower()
        ]
    return {"total": len(items), "items": items}


@app.post("/api/qa/{qid}/test")
async def api_test_single_qa(qid: str) -> dict[str, Any]:
    qa = db.get_qa_by_id(qid)
    if not qa:
        raise HTTPException(status_code=404, detail=f"Không tìm thấy Q&A mã {qid}")
    return await engine.eval_single_qa(qa)


@app.post("/api/qa")
async def api_create_qa(body: QAUpsert) -> dict[str, Any]:
    saved = db.upsert_qa(body.model_dump())
    return {"status": "ok", "item": saved, "total": len(db.get_all_qa())}


@app.put("/api/qa/{qid}")
async def api_update_qa(qid: str, body: QAUpsert) -> dict[str, Any]:
    payload = body.model_dump()
    payload["id"] = qid
    saved = db.upsert_qa(payload)
    return {"status": "ok", "item": saved, "total": len(db.get_all_qa())}


@app.delete("/api/qa/{qid}")
async def api_delete_qa(qid: str) -> dict[str, Any]:
    deleted = db.delete_qa(qid)
    if not deleted:
        raise HTTPException(status_code=404, detail=f"Không tìm thấy Q&A mã {qid}")
    return {"status": "deleted", "id": qid, "total": len(db.get_all_qa())}


@app.get("/api/qa/template-csv")
async def api_qa_template_csv():
    csv_text = db.export_qa_template_csv()
    return PlainTextResponse(
        content="\ufeff" + csv_text,
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": 'attachment; filename="mau_nhap_qa_doi2a.csv"'},
    )


@app.get("/api/qa/export-csv")
async def api_export_qa_csv():
    csv_text = db.export_qa_csv()
    return PlainTextResponse(
        content="\ufeff" + csv_text,
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": 'attachment; filename="qa_knowledge_dt_doi2a.csv"'},
    )


@app.post("/api/qa/import-csv")
async def api_import_qa_csv(
    file: UploadFile = File(...), replace: bool = Query(False)
) -> dict[str, Any]:
    try:
        raw = await file.read(MAX_CSV_BYTES + 1)
    finally:
        await file.close()
    if len(raw) > MAX_CSV_BYTES:
        raise HTTPException(status_code=413, detail="File CSV vượt quá giới hạn 5 MB.")
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = raw.decode("cp1258", errors="replace")
    try:
        result = db.import_qa_csv(text, replace=replace)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"status": "ok", **result, "total_now": db.count_qa()}


# =========================================================================
# PHÂN HỆ 2: QUẢN LÝ 43 SKU
# =========================================================================
def _with_product_image_meta(product: dict[str, Any]) -> dict[str, Any]:
    sku = str(product.get("sku") or "")
    url = product_image_url(sku)
    return {
        **product,
        "image_url": url,
        "has_image": bool(url),
        "has_custom_image": has_custom_product_image(sku),
    }


@app.get("/api/products")
async def api_products(q: str = "", category: str = "", sales_channel: str = "") -> dict[str, Any]:
    items = db.get_all_products()
    if category.strip() and category != "all":
        items = [p for p in items if p["category"] == category.strip()]
    if sales_channel.strip() and sales_channel != "all":
        want_ch = sales_channel.strip().lower()
        items = [p for p in items if (p.get("sales_channel") or "online") == want_ch]
    if q.strip():
        needle = q.strip().lower()
        items = [
            p
            for p in items
            if needle in p["sku"].lower()
            or needle in (p.get("barcode") or "").lower()
            or needle in p["name"].lower()
            or needle in p["category"].lower()
            or needle in (p.get("brand") or "").lower()
        ]
    enriched = [_with_product_image_meta(p) for p in items]
    return {"total": len(enriched), "items": enriched}


@app.get("/api/products/export-csv")
async def api_export_products_csv():
    csv_text = db.export_products_csv()
    return PlainTextResponse(
        content="\ufeff" + csv_text,
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": 'attachment; filename="products_sku_dt_food.csv"'},
    )


@app.post("/api/products")
async def api_create_product(body: ProductUpsert) -> dict[str, Any]:
    if body.sales_channel not in VALID_SALES_CHANNELS:
        raise HTTPException(status_code=400, detail="sales_channel chỉ nhận 'online' hoặc 'offline_only'.")
    saved = db.upsert_product(body.model_dump())
    return {"status": "ok", "item": _with_product_image_meta(saved), "total": len(db.get_all_products())}


@app.put("/api/products/{sku}")
async def api_update_product(sku: str, body: ProductUpsert) -> dict[str, Any]:
    if body.sales_channel not in VALID_SALES_CHANNELS:
        raise HTTPException(status_code=400, detail="sales_channel chỉ nhận 'online' hoặc 'offline_only'.")
    payload = body.model_dump()
    payload["sku"] = sku
    saved = db.upsert_product(payload)
    return {"status": "ok", "item": _with_product_image_meta(saved), "total": len(db.get_all_products())}


@app.post("/api/products/{sku}/image")
async def api_upload_product_image(sku: str, image: UploadFile = File(...)) -> dict[str, Any]:
    """Tải hoặc thay ảnh đại diện riêng cho 1 SKU (JPEG/PNG/WebP <= 4 MB)."""
    product = db.get_product_by_sku(sku)
    if not product:
        raise HTTPException(status_code=404, detail=f"Không tìm thấy SKU {sku}")
    try:
        raw = await image.read(MAX_IMAGE_BYTES + 1)
    finally:
        await image.close()
    if not raw:
        raise HTTPException(status_code=400, detail="Ảnh tải lên đang trống.")
    if len(raw) > MAX_IMAGE_BYTES:
        raise HTTPException(status_code=413, detail="Ảnh vượt quá giới hạn 4 MB.")
    actual_mime = _sniff_upload_image_mime(raw)
    if not actual_mime or actual_mime not in ALLOWED_IMAGE_MIMES:
        raise HTTPException(status_code=415, detail="Chỉ hỗ trợ ảnh JPEG, PNG hoặc WebP hợp lệ.")
    declared_mime = (image.content_type or "").split(";", 1)[0].strip().lower()
    if declared_mime == "image/jpg":
        declared_mime = "image/jpeg"
    if declared_mime and declared_mime != actual_mime:
        raise HTTPException(status_code=415, detail="Định dạng ảnh không khớp với nội dung file.")
    try:
        save_custom_product_image(product["sku"], raw, actual_mime)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    meta = _with_product_image_meta(product)
    return {
        "status": "ok",
        "sku": meta["sku"],
        "image_url": meta["image_url"],
        "has_image": meta["has_image"],
        "has_custom_image": meta["has_custom_image"],
    }


@app.delete("/api/products/{sku}/image")
async def api_delete_product_image(sku: str) -> dict[str, Any]:
    """Xóa ảnh tải riêng của SKU (tự quay lại ảnh gốc nếu SKU có ảnh trong gói)."""
    product = db.get_product_by_sku(sku)
    if not product:
        raise HTTPException(status_code=404, detail=f"Không tìm thấy SKU {sku}")
    removed = delete_custom_product_image(product["sku"])
    meta = _with_product_image_meta(product)
    return {
        "status": "ok",
        "sku": meta["sku"],
        "removed": removed,
        "image_url": meta["image_url"],
        "has_image": meta["has_image"],
        "has_custom_image": meta["has_custom_image"],
    }


@app.delete("/api/products/{sku}")
async def api_delete_product(sku: str) -> dict[str, Any]:
    deleted = db.delete_product(sku)
    if not deleted:
        raise HTTPException(status_code=404, detail=f"Không tìm thấy SKU {sku}")
    delete_custom_product_image(sku)
    return {"status": "deleted", "sku": sku, "total": len(db.get_all_products())}


# =========================================================================
# PHÂN HỆ 3: QUẢN LÝ KHUYẾN MÃI & CHÍNH SÁCH SHIP
# =========================================================================
@app.get("/api/promotions")
async def api_get_promotions() -> dict[str, Any]:
    return load_promotions()


@app.put("/api/promotions")
async def api_update_promotions(request: Request) -> dict[str, Any]:
    try:
        data = await request.json()
    except (ValueError, json.JSONDecodeError):
        raise HTTPException(status_code=400, detail="Payload JSON không hợp lệ.") from None
    if not isinstance(data, dict):
        raise HTTPException(status_code=400, detail="Cấu hình khuyến mãi phải là JSON hợp lệ.")
    try:
        return save_promotions(data)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/promotions/template-csv")
async def api_promotions_template_csv():
    csv_text = export_promotions_template_csv()
    return PlainTextResponse(
        content="\ufeff" + csv_text,
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": 'attachment; filename="mau_khuyen_mai_doi2a.csv"'},
    )


@app.get("/api/promotions/export-csv")
async def api_export_promotions_csv():
    csv_text = export_promotions_csv(load_promotions())
    return PlainTextResponse(
        content="\ufeff" + csv_text,
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": 'attachment; filename="khuyen_mai_dt_doi2a.csv"'},
    )


@app.post("/api/promotions/import-csv")
async def api_import_promotions_csv(file: UploadFile = File(...)) -> dict[str, Any]:
    try:
        raw = await file.read(MAX_CSV_BYTES + 1)
    finally:
        await file.close()
    if len(raw) > MAX_CSV_BYTES:
        raise HTTPException(status_code=413, detail="File CSV vượt quá giới hạn 5 MB.")
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = raw.decode("cp1258", errors="replace")
    try:
        parsed = import_promotions_csv(text, current=load_promotions())
        saved = save_promotions(parsed)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"status": "ok", "promotions": saved}


# =========================================================================
# PHÂN HỆ 3B: QUẢN LÝ CHÍNH SÁCH (1 TẦNG TOÀN VĂN)
# =========================================================================
@app.get("/api/policies")
async def api_get_policies() -> dict[str, Any]:
    return load_policies()


@app.put("/api/policies")
async def api_update_policies(request: Request) -> dict[str, Any]:
    try:
        data = await request.json()
    except (ValueError, json.JSONDecodeError):
        raise HTTPException(status_code=400, detail="Payload JSON không hợp lệ.") from None
    if not isinstance(data, dict):
        raise HTTPException(status_code=400, detail="Cấu hình chính sách phải là JSON hợp lệ.")
    try:
        saved = save_policies(data)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    ship_item = (saved.get("policies") or {}).get("van_chuyen") or {}
    if ship_item.get("enabled") and (ship_item.get("content") or "").strip():
        try:
            promo = load_promotions()
        except FileNotFoundError:
            promo = None
        if promo is not None:
            compact_lines = [
                ln.strip()
                for ln in re.split(r"\n+", ship_item["content"])
                if ln.strip() and not re.match(r"^[a-e]\)\s", ln.strip().lower())
            ]
            # Ưu tiên giữ các dòng có thời gian/phí ship (24h, 3-5 ngày, phí) nếu nằm ở đoạn đầu-giữa
            ship_priority = [ln for ln in compact_lines if any(k in ln.lower() for k in ("24h", "3-5", "phí", "ship"))]
            ordered_lines = ship_priority + [ln for ln in compact_lines if ln not in ship_priority]
            note_src = re.sub(r"\s+", " ", " ".join(ordered_lines) or ship_item["content"].strip()).strip()
            note = (
                note_src[:277].rsplit(" ", 1)[0] + "..."
                if len(note_src) > 280
                else note_src
            )
            promo.setdefault("shipping_policy", {})
            promo["shipping_policy"]["status"] = "active"
            promo["shipping_policy"]["note"] = note
            save_promotions(promo)

    return saved


# =========================================================================
# PHÂN HỆ 4: API & KẾT NỐI (Model 4B, Meta Fanpage Webhook, Google Sheets)
# =========================================================================
@app.get("/api/settings")
async def api_get_settings() -> dict[str, Any]:
    return settings.to_safe_dict()


@app.put("/api/settings")
async def api_update_settings(body: SettingsUpdate) -> dict[str, Any]:
    try:
        return save_env_settings(body.model_dump(exclude_none=True))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/llm-cache/stats")
async def api_llm_cache_stats() -> dict[str, Any]:
    return get_llm_cache_stats()


@app.post("/api/llm-cache/clear")
async def api_llm_cache_clear() -> dict[str, Any]:
    clear_llm_cache()
    return {"ok": True, "stats": get_llm_cache_stats()}


@app.post("/api/llm/circuit/reset")
async def api_llm_circuit_reset() -> dict[str, Any]:
    clear_agent_cooldowns()
    return {"ok": True, "agent_circuit": get_agent_circuit_status()}


async def _probe_openai_conn() -> dict[str, Any]:
    if not settings.has_openai_config:
        return {
            "ok": False,
            "provider": "openai",
            "mode": "offline_hybrid",
            "message": "Chưa cấu hình LLM_BASE_URL hoặc LLM_API_KEY (FPT/OpenAI/Groq).",
        }
    endpoint = f"{settings.llm_base_url}/chat/completions"
    headers = {
        "Authorization": f"Bearer {settings.llm_api_key}",
        "Content-Type": "application/json",
    }
    probe_model = settings.llm_agent_model or settings.llm_model
    payload = build_llm_payload(
        model=probe_model,
        messages=[{"role": "user", "content": "Chào bạn, trả lời đúng 1 chữ: OK"}],
        max_tokens=64,
        temperature=0.0,
        base_url=settings.llm_base_url,
    )
    try:
        async with httpx.AsyncClient(timeout=settings.llm_timeout_sec) as client:
            resp = await client.post(endpoint, headers=headers, json=payload)
            if resp.status_code == 200:
                data = _unwrap_openai_payload(resp.json())
                sample = (
                    data.get("choices", [{}])[0].get("message", {}).get("content", "").strip()
                )
                return {
                    "ok": True,
                    "provider": "openai",
                    "mode": "live_llm",
                    "message": f"Kết nối Model {probe_model} thành công! Phản hồi thử: {sample or 'OK'}",
                }
            return {
                "ok": False,
                "provider": "openai",
                "mode": "live_llm",
                "message": f"Server LLM trả mã {resp.status_code}: {resp.text[:200]}",
            }
    except Exception as exc:
        return {
            "ok": False,
            "provider": "openai",
            "mode": "offline_hybrid",
            "message": f"Không kết nối được tới {endpoint} ({exc}). Bot sẽ tự rơi êm về dự phòng/Offline.",
        }


async def _probe_backup_openai_conn() -> dict[str, Any]:
    if not settings.has_backup_openai_config:
        return {
            "ok": False,
            "provider": "openai_backup",
            "mode": "offline_hybrid",
            "message": "Chưa cấu hình LLM_BACKUP_BASE_URL hoặc LLM_BACKUP_API_KEY.",
        }
    probe_model = (
        settings.llm_backup_models[0]
        if settings.llm_backup_models
        else settings.llm_backup_model
    )
    if not probe_model:
        return {
            "ok": False,
            "provider": "openai_backup",
            "mode": "offline_hybrid",
            "message": "Chưa đặt LLM_BACKUP_MODEL cho AI Dự phòng.",
        }
    endpoint = f"{settings.llm_backup_base_url}/chat/completions"
    headers = {
        "Authorization": f"Bearer {settings.llm_backup_api_key}",
        "Content-Type": "application/json",
    }
    payload = build_llm_payload(
        model=probe_model,
        messages=[{"role": "user", "content": "Chào bạn, trả lời đúng 1 chữ: OK"}],
        max_tokens=64,
        temperature=0.0,
        base_url=settings.llm_backup_base_url,
    )
    try:
        async with httpx.AsyncClient(timeout=settings.llm_timeout_sec) as client:
            resp = await client.post(endpoint, headers=headers, json=payload)
            if resp.status_code == 200:
                data = _unwrap_openai_payload(resp.json())
                sample = (
                    data.get("choices", [{}])[0].get("message", {}).get("content", "").strip()
                )
                return {
                    "ok": True,
                    "provider": "openai_backup",
                    "mode": "live_llm_fallback",
                    "message": f"Kết nối AI Dự phòng ({probe_model}) thành công! Phản hồi thử: {sample or 'OK'}",
                }
            return {
                "ok": False,
                "provider": "openai_backup",
                "mode": "live_llm_fallback",
                "message": f"AI Dự phòng trả mã {resp.status_code}: {resp.text[:200]}",
            }
    except Exception as exc:
        return {
            "ok": False,
            "provider": "openai_backup",
            "mode": "offline_hybrid",
            "message": f"Không kết nối được AI Dự phòng tới {endpoint} ({exc}).",
        }


async def _probe_upbase_conn() -> dict[str, Any]:
    if not settings.has_upbase_config:
        return {
            "ok": False,
            "provider": "upbase",
            "mode": "offline_hybrid",
            "message": "Chưa cấu hình UPBASE_BASE_URL hoặc UPBASE_API_KEY.",
        }
    endpoint = f"{settings.upbase_base_url}/chat/completions"
    headers = {
        "Authorization": f"Bearer {settings.upbase_api_key}",
        "Content-Type": "application/json",
    }
    try:
        async with httpx.AsyncClient(timeout=settings.llm_timeout_sec) as client:
            resp = await client.post(
                endpoint,
                headers=headers,
                json={"question": "Chào bạn, trả lời ngắn gọn: OK"},
            )
            if resp.status_code == 200:
                data = resp.json()
                sample = extract_upbase_reply(data)
                detail = sample if sample else f"(schema raw: {str(data)[:200]})"
                return {
                    "ok": True,
                    "provider": "upbase",
                    "mode": "live_llm_upbase",
                    "message": f"Kết nối Upbase AI ({endpoint}) thành công! Phản hồi thử: {detail}",
                }
            return {
                "ok": False,
                "provider": "upbase",
                "mode": "live_llm_upbase",
                "message": f"Upbase AI trả mã {resp.status_code}: {resp.text[:200]}",
            }
    except Exception as exc:
        return {
            "ok": False,
            "provider": "upbase",
            "mode": "offline_hybrid",
            "message": f"Không kết nối được tới {endpoint} ({exc}). Bot sẽ tự rơi êm về dự phòng/Offline.",
        }


@app.post("/api/settings/test-llm")
async def api_test_llm(provider: str = Query("primary")) -> dict[str, Any]:
    if settings.llm_mode == "offline" or not settings.has_live_llm_config:
        return {
            "ok": True,
            "mode": "offline_hybrid",
            "message": "Đang chạy Offline Hybrid (chưa cấu hình AI hoặc đang khóa offline). Bot vẫn trả lời 100% đúng bằng dữ liệu cục bộ.",
        }
    target = (provider or "primary").strip().lower()
    if target == "all":
        r_open = await _probe_openai_conn()
        r_backup = await _probe_backup_openai_conn()
        r_up = await _probe_upbase_conn()
        return {
            "ok": bool(r_open["ok"] or r_backup["ok"] or r_up["ok"]),
            "mode": "dual_probe",
            "results": {"openai": r_open, "openai_backup": r_backup, "upbase": r_up},
            "message": (
                f"AI Chính: {r_open['message']} | "
                f"AI Dự phòng: {r_backup['message']} | "
                f"Upbase AI: {r_up['message']}"
            ),
        }
    if target in {"openai_backup", "backup"}:
        return await _probe_backup_openai_conn()
    if target == "upbase" or (target == "primary" and settings.llm_primary_provider == "upbase"):
        return await _probe_upbase_conn()
    return await _probe_openai_conn()


def _vision_probe_png_data_url() -> str:
    """Tạo ảnh PNG trắng 64x64 trong RAM, đủ mức tối thiểu của các API Vision."""
    import struct
    import zlib

    def chunk(kind: bytes, payload: bytes) -> bytes:
        return (
            struct.pack(">I", len(payload))
            + kind
            + payload
            + struct.pack(">I", zlib.crc32(kind + payload) & 0xFFFFFFFF)
        )

    width = height = 64
    scanlines = b"".join(b"\x00" + b"\xff\xff\xff" * width for _ in range(height))
    png = (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(scanlines))
        + chunk(b"IEND", b"")
    )
    return "data:image/png;base64," + base64.b64encode(png).decode("ascii")


@app.post("/api/settings/test-vision")
async def api_test_vision() -> dict[str, Any]:
    """Kiểm tra Vision bằng ảnh PNG mẫu 64x64 tạo trong RAM; không lưu ảnh/OCR."""
    if settings.llm_mode == "offline":
        return {"ok": False, "provider": "vision", "message": "LLM_MODE=offline đang khóa mọi kết nối AI."}
    if not settings.effective_vision_model:
        return {"ok": False, "provider": "vision", "message": "Chưa cấu hình Vision Model."}
    if not settings.has_vision_config:
        return {"ok": False, "provider": "vision", "message": "Chưa đủ cấu hình cho Vision provider đã chọn."}

    probe_png = _vision_probe_png_data_url()
    result = await extract_product_from_image(probe_png, "Kiểm tra kết nối Vision")
    if result.get("ok"):
        provider = settings.effective_vision_provider
        return {
            "ok": True,
            "provider": provider,
            "model": settings.effective_vision_model,
            "message": f"Kết nối Vision thành công ({provider}, {settings.effective_vision_model}).",
        }
    reason = str(result.get("reason") or "vision_api_failed")
    return {
        "ok": False,
        "provider": settings.effective_vision_provider,
        "model": settings.effective_vision_model,
        "message": f"Kiểm tra Vision thất bại ({reason}). Kiểm tra model, API key và quyền truy cập.",
    }


@app.post("/api/settings/test-meta")
async def api_test_meta() -> dict[str, Any]:
    if not settings.has_meta_token:
        return {
            "ok": False,
            "message": "Chưa điền META_PAGE_ACCESS_TOKEN. Bạn vẫn có thể test bằng công cụ Giả lập Webhook Meta bên dưới.",
        }
    url = "https://graph.facebook.com/v21.0/me"
    try:
        async with httpx.AsyncClient(timeout=8.0) as client:
            resp = await client.get(
                url, params={"fields": "id,name", "access_token": settings.meta_page_access_token}
            )
            if resp.status_code == 200:
                info = resp.json()
                return {
                    "ok": True,
                    "page_id": info.get("id"),
                    "page_name": info.get("name"),
                    "message": f"Kết nối Facebook Fanpage thành công: {info.get('name')} (ID: {info.get('id')})",
                }
            return {
                "ok": False,
                "message": f"Meta Graph API trả mã {resp.status_code}: {resp.text[:220]}",
            }
    except Exception as exc:
        return {"ok": False, "message": f"Lỗi mạng khi gọi Meta Graph API: {exc}"}


@app.post("/api/settings/test-zalo")
async def api_test_zalo() -> dict[str, Any]:
    if not settings.has_zalo_bot_config:
        return {
            "ok": False,
            "message": "Chưa điền ZALO_BOT_TOKEN. Bạn vẫn có thể test bằng Giả lập Zalo bên dưới.",
        }
    try:
        data = await zalo_get_me()
    except ZaloBotError as exc:
        return {"ok": False, "message": str(exc)}
    bot_id, bot_name = safe_bot_name(data)
    label = bot_name or bot_id or "Zalo Bot"
    return {
        "ok": True,
        "bot_id": bot_id,
        "bot_name": bot_name,
        "webhook_ready": settings.has_zalo_webhook_config,
        "message": f"Kết nối Zalo Bot thành công: {label}.",
    }


@app.post("/api/settings/test-gsheet")
async def api_test_gsheet() -> dict[str, Any]:
    return await asyncio.to_thread(test_gsheet_connection)


@app.post("/api/settings/zalo/set-webhook")
async def api_set_zalo_webhook() -> dict[str, Any]:
    if not settings.has_zalo_webhook_config:
        return {
            "ok": False,
            "message": "Cần đủ ZALO_BOT_TOKEN và ZALO_BOT_WEBHOOK_SECRET trước khi đăng ký webhook.",
        }
    url = settings.zalo_bot_webhook_url
    if not url:
        return {
            "ok": False,
            "message": "Chưa điền ZALO_BOT_WEBHOOK_URL (link HTTPS công khai kết thúc bằng /webhook/zalo).",
        }
    if not url.startswith("https://"):
        return {"ok": False, "message": "ZALO_BOT_WEBHOOK_URL phải bắt đầu bằng https://."}
    try:
        await zalo_set_webhook(url, settings.zalo_bot_webhook_secret)
    except ZaloBotError as exc:
        return {"ok": False, "message": str(exc)}
    return {"ok": True, "webhook_url": url, "message": "Đã đăng ký webhook Zalo Bot thành công."}


# =========================================================================
# PHÂN HỆ 5: LỊCH SỬ CHAT, ĐƠN HÀNG, HỖ TRỢ & AUTO-EVAL
# =========================================================================
@app.get("/api/conversations")
async def api_conversations(channel: str = "all") -> dict[str, Any]:
    items = db.list_conversations(channel=channel)
    return {"total": len(items), "items": items}


def _build_context_meter(session: dict[str, Any]) -> dict[str, Any]:
    """Tính độ đầy ngữ cảnh hội thoại từ session (dùng chung cho detail & updates)."""
    history = session.get("history") or []
    compact_state = session.get("compact_state") or {}
    threshold = settings.compact_after_messages
    active_messages = len(history)
    active_chars = sum(len(m.get("content") or "") for m in history)
    char_limit = threshold * COMPACT_CHARS_PER_MSG if threshold > 0 else 0
    usage_pct = (
        min(100, round(max(active_messages / threshold, active_chars / char_limit) * 100))
        if threshold > 0
        else 0
    )
    return {
        "active_messages": active_messages,
        "threshold_messages": threshold,
        "keep_recent": settings.compact_keep_recent,
        "active_chars": active_chars,
        "char_limit": char_limit,
        "compacted_count": int(compact_state.get("compacted_count") or 0),
        "usage_pct": usage_pct,
        "enabled": threshold > 0,
    }


@app.get("/api/conversations/{user_id}")
async def api_conversation_detail(user_id: str) -> dict[str, Any]:
    messages = db.get_conversation_messages(user_id)
    total = db.count_conversation_messages(user_id)
    session = db.get_session(user_id)
    compact_state = session.get("compact_state") or {}
    last_id = int(messages[-1]["id"]) if messages else db.get_last_message_id(user_id)
    return {
        "user_id": user_id,
        "conversation_mode": db.get_conversation_mode(user_id),
        "total": total,
        "order_active": bool(
            session.get("order_state", {}).get("active")
            or session.get("order_state", {}).get("draft_order")
        ),
        "customer_pronoun": session.get("customer_pronoun") or "anh/chị",
        "customer_region": session.get("customer_region") or "neutral",
        "compact_state": compact_state,
        "compact_summary": format_compact_summary(compact_state),
        "context_meter": _build_context_meter(session),
        "messages": messages,
        "last_id": last_id,
        "reported_messages": {
            str(k): v for k, v in db.get_reported_message_map(user_id).items()
        },
    }


@app.patch("/api/conversations/{user_id}/mode")
async def api_update_conversation_mode(user_id: str, body: ConversationModeUpdate) -> dict[str, Any]:
    if body.mode not in {"bot", "human"}:
        raise HTTPException(status_code=400, detail="mode chỉ nhận bot hoặc human")
    db.set_conversation_mode(user_id, body.mode)
    return {"user_id": user_id, "conversation_mode": body.mode}


@app.post("/api/conversations/{user_id}/messages")
async def api_operator_message(user_id: str, body: OperatorMessage) -> dict[str, Any]:
    message = body.message.strip()
    if not message:
        raise HTTPException(status_code=400, detail="Tin nhắn không được để trống.")
    async with engine._get_user_lock(user_id):
        if db.get_conversation_mode(user_id) != "human":
            raise HTTPException(status_code=409, detail="Hãy nhận xử lý hội thoại trước khi gửi tin.")
        messages = db.get_conversation_messages(user_id, limit=1)
        channel = str(messages[-1].get("channel") or "web") if messages else "web"
        session = db.get_session(user_id)
        history = session.get("history") or []
        history.append({"role": "assistant", "content": message})
        db.save_session(
            user_id, history, session.get("order_state") or {},
            session.get("last_products") or [], session.get("compact_state") or {},
            customer_pronoun=session.get("customer_pronoun") or "",
            customer_region=session.get("customer_region") or "",
        )
        message_id = db.append_chat_message(
            user_id, channel, "agent", message, intent="human_handoff", mode_used="operator"
        )
    delivered_external = False
    send_error = ""
    if channel == "messenger" and user_id.startswith("fb_") and settings.has_meta_token:
        delivered_external = await _send_meta_message(user_id[3:], message)
        if not delivered_external:
            send_error = "Không gửi được tin nhắn qua Meta Graph API."
    elif channel == "zalo" and user_id.startswith("zalo_") and settings.has_zalo_bot_config:
        try:
            await zalo_send_text(user_id[5:], message)
            delivered_external = True
        except ZaloBotError as exc:
            send_error = str(exc)
    return {
        "id": message_id,
        "user_id": user_id,
        "message": message,
        "channel": channel,
        "delivered_external": delivered_external,
        "send_error": send_error,
    }


@app.get("/api/conversations/{user_id}/updates")
async def api_conversation_updates(user_id: str, after_id: int = 0) -> dict[str, Any]:
    """Cập nhật tăng dần cho poller: dùng 1 kết nối SQLite trả tin mới hơn `after_id` + trạng thái phiên."""
    if after_id < 0:
        raise HTTPException(status_code=400, detail="after_id phải >= 0")
    bundle = db.get_conversation_updates_bundle(user_id, after_id)
    session = bundle["session"]
    return {
        "user_id": user_id,
        "messages": bundle["messages"],
        "conversation_mode": bundle["conversation_mode"],
        "last_id": bundle["last_id"],
        "total": bundle["total"],
        "order_active": bool(
            session.get("order_state", {}).get("active")
            or session.get("order_state", {}).get("draft_order")
        ),
        "customer_pronoun": session.get("customer_pronoun") or "anh/chị",
        "customer_region": session.get("customer_region") or "neutral",
        "compact_summary": format_compact_summary(session.get("compact_state") or {}),
        "context_meter": _build_context_meter(session),
        "reported_messages": {
            str(k): v for k, v in bundle["reported_messages"].items()
        },
    }


@app.patch("/api/conversations/{user_id}/profile")
async def api_update_conversation_profile(user_id: str, body: SessionProfileUpdate) -> dict[str, Any]:
    pronoun: str | None = None
    if body.customer_pronoun is not None:
        raw_p = body.customer_pronoun.strip().lower()
        if raw_p in {"", "anh/chị", "anh/chi", "default"}:
            pronoun = ""
        elif raw_p in VALID_PRONOUNS:
            pronoun = raw_p
        else:
            raise HTTPException(status_code=400, detail="Xưng hô không hợp lệ.")

    region: str | None = None
    if body.customer_region is not None:
        raw_r = body.customer_region.strip().lower()
        if raw_r in {"", "neutral", "toan_quoc"}:
            region = ""
        elif raw_r in VALID_REGIONS:
            region = raw_r
        else:
            raise HTTPException(status_code=400, detail="Vùng miền không hợp lệ.")

    async with engine._get_user_lock(user_id):
        return db.update_session_profile(user_id, customer_pronoun=pronoun, customer_region=region)


@app.get("/api/regions")
async def api_get_regions() -> dict[str, Any]:
    rules = load_region_rules()
    convs = db.list_conversations()
    stats = {"total": len(convs), "bac": 0, "trung": 0, "nam": 0, "neutral": 0}
    sessions_out: list[dict[str, Any]] = []
    for c in convs:
        reg = (c.get("customer_region") or "").strip().lower()
        if reg in VALID_REGIONS:
            stats[reg] += 1
        else:
            stats["neutral"] += 1
        sessions_out.append(
            {
                **c,
                "customer_pronoun": c.get("customer_pronoun") or "anh/chị",
                "customer_region": reg or "neutral",
            }
        )
    return {"rules": rules, "stats": stats, "sessions": sessions_out}


@app.put("/api/regions")
async def api_save_regions(body: dict[str, Any]) -> dict[str, Any]:
    rules = save_region_rules(body)
    return {"status": "saved", "rules": rules}


@app.post("/api/regions/reset")
async def api_reset_regions() -> dict[str, Any]:
    rules = reset_region_rules()
    return {"status": "reset", "rules": rules}


@app.post("/api/regions/test")
async def api_test_region_signals(req: RegionTestRequest) -> dict[str, Any]:
    return inspect_region_signals(req.message, req.customer_name)


@app.delete("/api/conversations/{user_id}")
async def api_delete_conversation(user_id: str) -> dict[str, Any]:
    async with engine._get_user_lock(user_id):
        removed = db.delete_conversation(user_id)
    return {"status": "deleted", "user_id": user_id, "removed_messages": removed}


@app.get("/api/dashboard")
async def api_dashboard(
    days: int = Query(7),
    exclude_test: bool = Query(False),
) -> dict[str, Any]:
    if days not in (1, 7, 30):
        raise HTTPException(status_code=400, detail="Chỉ hỗ trợ 1, 7 hoặc 30 ngày")
    return dashboard_summary(db, days, exclude_test=exclude_test)


@app.get("/api/orders")
async def api_orders() -> dict[str, Any]:
    items = db.list_orders()
    return {
        "total": db.count_orders(),
        "items": items,
        "unsynced_count": db.count_unsynced_orders(),
        "last_sheet_error": get_last_sheet_sync_error(),
    }


@app.patch("/api/orders/{order_id}")
async def api_update_order(
    order_id: int, body: StatusUpdate, background_tasks: BackgroundTasks
) -> dict[str, Any]:
    ok = db.update_order_status(order_id, body.status)
    if not ok:
        raise HTTPException(status_code=404, detail=f"Không tìm thấy đơn #{order_id}")
    if settings.has_gsheet_config:
        background_tasks.add_task(update_order_status_in_sheet, order_id, body.status)
    return {"status": "ok", "id": order_id, "order_status": body.status}


@app.delete("/api/orders/{order_id}")
async def api_delete_order(order_id: int) -> dict[str, Any]:
    ok = db.delete_order(order_id)
    if not ok:
        raise HTTPException(status_code=404, detail=f"Không tìm thấy đơn #{order_id}")
    return {"status": "deleted", "id": order_id}


@app.get("/api/support")
async def api_support() -> dict[str, Any]:
    items = db.list_support_tickets()
    return {
        "total": db.count_support_tickets(),
        "items": items,
        "unsynced_count": db.count_unsynced_tickets(),
    }


@app.patch("/api/support/{ticket_id}")
async def api_update_support(
    ticket_id: int, body: StatusUpdate, background_tasks: BackgroundTasks
) -> dict[str, Any]:
    ok = db.update_ticket_status(ticket_id, body.status)
    if not ok:
        raise HTTPException(status_code=404, detail=f"Không tìm thấy ticket #{ticket_id}")
    if settings.has_gsheet_config:
        background_tasks.add_task(update_ticket_status_in_sheet, ticket_id, body.status)
    return {"status": "ok", "id": ticket_id, "ticket_status": body.status}


@app.delete("/api/support/{ticket_id}")
async def api_delete_support(ticket_id: int) -> dict[str, Any]:
    ok = db.delete_support_ticket(ticket_id)
    if not ok:
        raise HTTPException(status_code=404, detail=f"Không tìm thấy phiếu hỗ trợ #{ticket_id}")
    return {"status": "deleted", "id": ticket_id}


@app.post("/api/orders/sync-sheets")
async def api_sync_sheets(scope: str = "all") -> dict[str, Any]:
    if scope not in {"all", "orders", "support"}:
        raise HTTPException(
            status_code=400,
            detail="scope phải là một trong: all, orders, support.",
        )
    if not settings.has_gsheet_config:
        return {
            "ok": False,
            "synced_orders": 0,
            "synced_tickets": 0,
            "failed": 0,
            "errors": [],
            "message": "Chưa đủ cấu hình Google Sheets (cần GSHEET_ID và tệp credentials.json).",
        }
    synced_orders = 0
    synced_tickets = 0
    failed = 0
    errors: list[str] = []
    async with _sync_sheets_lock:
        if scope in {"all", "orders"}:
            pending_orders = db.list_unsynced_orders()
            if pending_orders and sync_order_to_sheet is _ORIG_SYNC_ORDER:
                batch_res = await asyncio.to_thread(sync_orders_batch, pending_orders)
                if batch_res.get("ok"):
                    done_ids = list(batch_res.get("synced_ids") or []) + list(
                        batch_res.get("skipped_ids") or []
                    )
                    db.mark_orders_synced(done_ids)
                    synced_orders += len(done_ids)
                else:
                    failed += len(pending_orders)
                    if len(errors) < 5:
                        errors.append(batch_res.get("detail") or "Lỗi đồng bộ đơn hàng")
            else:
                for row in pending_orders:
                    res = await asyncio.to_thread(sync_order_to_sheet, row)
                    if res.get("synced"):
                        db.mark_order_synced(row["id"])
                        synced_orders += 1
                    else:
                        failed += 1
                        if len(errors) < 5:
                            errors.append(f"Đơn #{row['id']}: {res.get('detail', 'Lỗi')}")
        if scope in {"all", "support"}:
            pending_tickets = db.list_unsynced_tickets()
            if pending_tickets and sync_support_to_sheet is _ORIG_SYNC_SUPPORT:
                batch_res = await asyncio.to_thread(sync_tickets_batch, pending_tickets)
                if batch_res.get("ok"):
                    done_ids = list(batch_res.get("synced_ids") or []) + list(
                        batch_res.get("skipped_ids") or []
                    )
                    db.mark_tickets_synced(done_ids)
                    synced_tickets += len(done_ids)
                else:
                    failed += len(pending_tickets)
                    if len(errors) < 5:
                        errors.append(batch_res.get("detail") or "Lỗi đồng bộ hỗ trợ")
            else:
                for row in pending_tickets:
                    res = await asyncio.to_thread(sync_support_to_sheet, row)
                    if res.get("synced"):
                        db.mark_ticket_synced(row["id"])
                        synced_tickets += 1
                    else:
                        failed += 1
                        if len(errors) < 5:
                            errors.append(f"Hỗ trợ #{row['id']}: {res.get('detail', 'Lỗi')}")
    if synced_orders == 0 and synced_tickets == 0 and failed == 0:
        ok = True
        message = "Tất cả đơn hàng và yêu cầu hỗ trợ đã đồng bộ Google Sheets."
    elif failed == 0:
        ok = True
        message = f"Đã đồng bộ {synced_orders} đơn hàng và {synced_tickets} yêu cầu hỗ trợ lên Google Sheets."
    else:
        ok = False
        message = f"Đã đồng bộ {synced_orders} đơn, {synced_tickets} hỗ trợ; lỗi {failed} mục: {errors[0]}"
    return {
        "ok": ok,
        "synced_orders": synced_orders,
        "synced_tickets": synced_tickets,
        "failed": failed,
        "errors": errors,
        "message": message,
    }


@app.post("/api/eval/run")
async def api_eval_run() -> dict[str, Any]:
    return await engine.run_auto_eval()


# =========================================================================
# CHAT BUG CASES (Case lỗi hội thoại)
# =========================================================================
def _parse_bug_ids(raw: str) -> list[int] | None:
    raw = (raw or "").strip()
    if not raw:
        return None
    out: list[int] = []
    for part in raw.split(","):
        part = part.strip()
        if not part:
            continue
        if not part.isdigit():
            raise HTTPException(status_code=400, detail=f"ID không hợp lệ: {part}")
        out.append(int(part))
    return out or None


@app.get("/api/bug-cases")
async def api_bug_cases(
    status: str = "all",
    category: str = "all",
    q: str = "",
    ids: str = "",
) -> dict[str, Any]:
    items = db.list_bug_reports(
        status=status, category=category, query=q, ids=_parse_bug_ids(ids)
    )
    return {
        "total": len(items),
        "open_count": db.count_open_bug_reports(),
        "items": items,
    }


@app.get("/api/bug-cases/export")
async def api_bug_cases_export(
    format: str = "md",
    status: str = "all",
    category: str = "all",
    q: str = "",
    ids: str = "",
) -> PlainTextResponse:
    items = db.list_bug_reports(
        status=status,
        category=category,
        query=q,
        ids=_parse_bug_ids(ids),
        limit=2000,
    )
    fmt = (format or "md").strip().lower()
    if fmt == "csv":
        content = db.export_bug_reports_csv(items)
        media_type = "text/csv; charset=utf-8"
        filename = "chat-bug-cases.csv"
    elif fmt == "md":
        content = db.format_bug_reports_markdown(items)
        media_type = "text/markdown; charset=utf-8"
        filename = "chat-bug-cases.md"
    else:
        raise HTTPException(status_code=400, detail="format chỉ hỗ trợ md hoặc csv")
    return PlainTextResponse(
        content=content,
        media_type=media_type,
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@app.post("/api/bug-cases")
async def api_create_bug_case(body: BugReportCreate) -> dict[str, Any]:
    if body.category not in BUG_CATEGORIES:
        raise HTTPException(status_code=400, detail="Loại lỗi không hợp lệ.")
    if body.message_id is not None:
        existing = db.find_bug_report_by_message_id(body.message_id)
        if existing:
            raise HTTPException(
                status_code=409,
                detail=f"Tin nhắn này đã được ghi nhận tại Case #{existing['id']}.",
            )
        ctx = db.get_message_context(body.message_id, context_limit=12)
        if ctx is None:
            raise HTTPException(status_code=404, detail="Không tìm thấy tin nhắn gốc.")
        try:
            item = db.create_bug_report(
                {
                    "source": "conversation",
                    "message_id": body.message_id,
                    "user_id": ctx["user_id"],
                    "channel": ctx["channel"],
                    "category": body.category,
                    "reporter": body.reporter,
                    "user_message": ctx["user_message"],
                    "bot_reply": ctx["bot_reply"],
                    "expected_reply": body.expected_reply,
                    "transcript": ctx["transcript"],
                    "session_snapshot": ctx["session_snapshot"],
                }
            )
        except sqlite3.IntegrityError:
            dup = db.find_bug_report_by_message_id(body.message_id)
            dup_label = f"Case #{dup['id']}" if dup else "hệ thống"
            raise HTTPException(
                status_code=409,
                detail=f"Tin nhắn này đã được ghi nhận tại {dup_label}.",
            ) from None
    else:
        manual = (body.manual_transcript or "").strip()
        if not manual and not body.user_message.strip() and not body.bot_reply.strip():
            raise HTTPException(
                status_code=400,
                detail="Case thủ công cần ít nhất nội dung hội thoại.",
            )
        if manual:
            transcript = [
                {"role": "user", "message": line.strip()}
                for line in manual.splitlines()
                if line.strip()
            ]
        else:
            transcript = [
                {"role": "user", "message": body.user_message.strip()},
                {"role": "assistant", "message": body.bot_reply.strip()},
            ]
        item = db.create_bug_report(
            {
                "source": "manual",
                "user_id": body.user_id,
                "channel": body.channel,
                "category": body.category,
                "reporter": body.reporter,
                "user_message": body.user_message,
                "bot_reply": body.bot_reply,
                "expected_reply": body.expected_reply,
                "transcript": transcript,
                "session_snapshot": {},
            }
        )
    return {"item": item, "open_count": db.count_open_bug_reports()}


@app.patch("/api/bug-cases/{bug_id}")
async def api_update_bug_case(bug_id: int, body: BugReportUpdate) -> dict[str, Any]:
    if body.status is not None and body.status not in BUG_STATUSES:
        raise HTTPException(status_code=400, detail="Trạng thái không hợp lệ.")
    if body.category is not None and body.category not in BUG_CATEGORIES:
        raise HTTPException(status_code=400, detail="Loại lỗi không hợp lệ.")
    item = db.update_bug_report(
        bug_id,
        status=body.status,
        category=body.category,
        expected_reply=body.expected_reply,
        resolution_note=body.resolution_note,
    )
    if item is None:
        raise HTTPException(status_code=404, detail=f"Không tìm thấy case #{bug_id}")
    return {"item": item, "open_count": db.count_open_bug_reports()}


@app.delete("/api/bug-cases/{bug_id}")
async def api_delete_bug_case(bug_id: int) -> dict[str, Any]:
    if not db.delete_bug_report(bug_id):
        raise HTTPException(status_code=404, detail=f"Không tìm thấy case #{bug_id}")
    return {
        "status": "deleted",
        "id": bug_id,
        "open_count": db.count_open_bug_reports(),
    }


# =========================================================================
# META MESSENGER WEBHOOK (GET Verify + POST + If bỏ is_echo)
# =========================================================================
@app.get("/webhook")
async def meta_webhook_verify(
    hub_mode: str | None = Query(None, alias="hub.mode"),
    hub_verify_token: str | None = Query(None, alias="hub.verify_token"),
    hub_challenge: str | None = Query(None, alias="hub.challenge"),
):
    """Xác minh kết nối Meta Webhook (Respond to Webhook — GET)."""
    if (
        hub_mode == "subscribe"
        and settings.meta_verify_token
        and hmac.compare_digest(hub_verify_token or "", settings.meta_verify_token)
    ):
        return PlainTextResponse(content=hub_challenge or "", status_code=200)
    raise HTTPException(status_code=403, detail="Sai hoặc chưa cấu hình META_VERIFY_TOKEN")


async def _send_meta_typing_on(recipient_id: str) -> None:
    """Gửi hiệu ứng đang gõ phím (typing_on) ngay khi gom tin nhắn rời trên Messenger."""
    if not settings.meta_page_access_token:
        return
    url = "https://graph.facebook.com/v21.0/me/messages"
    params = {"access_token": settings.meta_page_access_token}
    payload = {"recipient": {"id": recipient_id}, "sender_action": "typing_on"}
    try:
        async with httpx.AsyncClient(timeout=2.0) as client:
            await client.post(url, params=params, json=payload)
    except Exception:
        pass


_LOCAL_WEBHOOK_HOSTS = frozenset({"127.0.0.1", "localhost", "0.0.0.0", "::1", "testserver"})


def _extract_public_base_url(request: Request) -> str:
    """Suy ra origin công khai (hỗ trợ Cloudflare Tunnel / reverse proxy) để Messenger & Zalo tải được ảnh sản phẩm."""
    public_base_url = str(request.base_url).rstrip("/")
    forwarded_host = (request.headers.get("x-forwarded-host") or "").split(",", 1)[0].strip()
    forwarded_proto = (request.headers.get("x-forwarded-proto") or "").split(",", 1)[0].strip().lower()
    if not forwarded_proto:
        forwarded_proto = (
            "https"
            if request.headers.get("cf-ray")
            or '"scheme":"https"' in request.headers.get("cf-visitor", "")
            else request.url.scheme
        )
    if forwarded_host:
        return f"{forwarded_proto}://{forwarded_host}".rstrip("/")
    if forwarded_proto != request.url.scheme:
        return f"{forwarded_proto}://{request.url.netloc}".rstrip("/")
    return public_base_url


def _resolve_public_image_urls(
    cards: list[dict[str, Any]] | None,
    public_base_url: str,
    *,
    require_https: bool = False,
) -> list[tuple[dict[str, Any], str]]:
    """Lọc tối đa 3 thẻ có ảnh nội bộ /product-images/ và ghép thành URL tuyệt đối công khai (bỏ qua localhost/loopback)."""
    base = (public_base_url or "").strip().rstrip("/")
    if not base:
        return []
    parsed = urlparse(base)
    host = (parsed.hostname or "").strip().lower()
    allowed_schemes = {"https"} if require_https else {"http", "https"}
    if parsed.scheme not in allowed_schemes or not host or host in _LOCAL_WEBHOOK_HOSTS:
        return []
    resolved: list[tuple[dict[str, Any], str]] = []
    for card in (cards or []):
        if not isinstance(card, dict):
            continue
        raw_url = str(card.get("image_url") or "").strip()
        if not raw_url or not raw_url.startswith("/product-images/"):
            continue
        full_url = f"{base}/{raw_url.lstrip('/')}"
        resolved.append((card, full_url))
        if len(resolved) >= 3:
            break
    return resolved


async def _send_meta_message(recipient_id: str, reply_text: str = "", image_url: str = "") -> bool:
    """Bắn HTTP POST về Graph API /me/messages nếu đã cấu hình META_PAGE_ACCESS_TOKEN."""
    if not settings.meta_page_access_token:
        return False
    url = "https://graph.facebook.com/v21.0/me/messages"
    params = {"access_token": settings.meta_page_access_token}
    message: dict[str, Any]
    if image_url:
        message = {"attachment": {"type": "image", "payload": {"url": image_url, "is_reusable": True}}}
    else:
        message = {"text": reply_text}
    payload = {"recipient": {"id": recipient_id}, "message": message}
    try:
        async with httpx.AsyncClient(timeout=8.0) as client:
            resp = await client.post(url, params=params, json=payload)
            if resp.status_code != 200:
                logger.warning("Meta Graph send failed for %s: HTTP %s", recipient_id, resp.status_code)
                return False
            return True
    except Exception as exc:
        logger.warning("Meta Graph send error for %s: %s", recipient_id, type(exc).__name__)
        return False


async def _send_meta_reply_with_images(
    recipient_id: str,
    reply_text: str,
    cards: list[dict[str, Any]] | None,
    public_base_url: str,
) -> bool:
    """Gửi tin nhắn chữ trước, sau đó gửi tối đa 3 ảnh sản phẩm (lỗi từng ảnh không hủy kết quả gửi chữ)."""
    sent_text = await _send_meta_message(recipient_id, reply_text) if reply_text else False
    if sent_text:
        for _card, full_url in _resolve_public_image_urls(cards, public_base_url):
            try:
                ok_img = await _send_meta_message(recipient_id, image_url=full_url)
                if not ok_img:
                    logger.warning("Meta image attachment send returned non-200 for recipient %s", recipient_id)
            except Exception:
                logger.warning("Meta image attachment send failed for recipient %s", recipient_id)
    return sent_text


async def _send_zalo_reply_with_images(
    chat_id: str,
    reply_text: str,
    cards: list[dict[str, Any]] | None,
    public_base_url: str,
) -> None:
    """Gửi chữ qua Zalo trước, rồi gửi tối đa 3 ảnh qua sendPhoto (chỉ HTTPS công khai; lỗi ảnh được cô lập)."""
    await zalo_send_text(chat_id, reply_text)
    for card, full_url in _resolve_public_image_urls(cards, public_base_url, require_https=True):
        name = str(card.get("name") or card.get("sku") or "").strip()
        price = str(card.get("price_formatted") or card.get("price_display") or "").strip()
        caption = f"{name} · {price}" if (name and price) else name
        try:
            await zalo_send_photo(chat_id, full_url, caption)
        except ZaloBotError as exc:
            err_txt = str(exc)
            sku = str(card.get("sku") or "").strip()
            local_img = product_image_path(sku) if sku else None
            if local_img is not None and ("424" in err_txt or "photo url" in err_txt.lower()):
                try:
                    await zalo_send_photo_file(chat_id, local_img, caption)
                    continue
                except ZaloBotError as exc_up:
                    logger.warning("Zalo sendPhoto multipart fallback failed for chat %s: %s", chat_id, exc_up)
            logger.warning("Zalo sendPhoto failed for chat %s: %s", chat_id, exc)


async def _process_meta_webhook_body(
    body: dict[str, Any], send_live: bool = True, public_base_url: str = ""
) -> dict[str, Any]:
    processed: list[dict[str, Any]] = []
    skipped_echo = 0
    skipped_duplicate = 0

    for entry in body.get("entry", []):
        for event in entry.get("messaging", []):
            msg = event.get("message") or {}
            # CHỐT CHẶN IF: Bỏ tin của Page (is_echo) để không tự trả lời chính mình
            if msg.get("is_echo") is True:
                skipped_echo += 1
                continue

            mid = str(msg.get("mid") or "").strip()
            if send_live and _webhook_deduper.seen_or_mark(f"meta:{mid}", mid):
                skipped_duplicate += 1
                continue

            sender_id = (event.get("sender") or {}).get("id")
            text = (msg.get("text") or "").strip()
            attachments = msg.get("attachments") or []
            image_urls = [
                str((att.get("payload") or {}).get("url") or "").strip()
                for att in attachments
                if isinstance(att, dict)
                and att.get("type") == "image"
                and (att.get("payload") or {}).get("url")
            ]
            is_sticker = bool(msg.get("sticker_id"))
            if not sender_id or (not text and not image_urls and not is_sticker):
                continue

            fb_user_id = f"fb_{sender_id}"
            if db.get_conversation_mode(fb_user_id) == "human":
                inbound_label = text or ("[Khách gửi hình ảnh]" if image_urls else "[Nhãn dán]")
                await _record_human_mode_inbound(fb_user_id, "messenger", inbound_label)
                processed.append(
                    {
                        "sender_id": sender_id,
                        "user_id": fb_user_id,
                        "reply": "",
                        "intent": "human_handoff",
                        "mode_used": "human_handoff",
                        "latency_ms": 0,
                        "sent_to_meta": False,
                    }
                )
                continue

            if send_live and settings.has_meta_token and settings.webhook_debounce_sec > 0:
                _webhook_debouncer.configure(
                    settings.webhook_debounce_sec, settings.webhook_debounce_max_sec
                )

                async def _meta_debounced_cb(
                    merged_text: str,
                    merged_imgs: list[str],
                    merged_sticker: bool,
                    _sid: str = sender_id,
                    _uid: str = fb_user_id,
                    _base_url: str = public_base_url,
                ) -> None:
                    # Kiểm tra lại human takeover ngay lúc timer nổ để không cướp lời nhân viên
                    if db.get_conversation_mode(_uid) == "human":
                        inbound_label = merged_text or ("[Khách gửi hình ảnh]" if merged_imgs else "[Nhãn dán]")
                        await _record_human_mode_inbound(_uid, "messenger", inbound_label)
                        return
                    r_deb = await engine.chat(
                        user_id=_uid,
                        message=merged_text,
                        channel="messenger",
                        image_urls=merged_imgs or None,
                        is_sticker=merged_sticker,
                    )
                    if r_deb.get("reply"):
                        ok_meta = await _send_meta_reply_with_images(
                            _sid, r_deb["reply"], r_deb.get("cards"), _base_url
                        )
                        if not ok_meta:
                            logger.warning("Meta debounced reply failed for %s", _sid)

                is_new_bucket = await _webhook_debouncer.enqueue(
                    fb_user_id,
                    text,
                    images=image_urls or None,
                    is_sticker=is_sticker,
                    callback=_meta_debounced_cb,
                )
                if is_new_bucket:
                    asyncio.create_task(_send_meta_typing_on(sender_id))
                processed.append(
                    {
                        "sender_id": sender_id,
                        "user_id": fb_user_id,
                        "reply": "",
                        "intent": "debounced",
                        "mode_used": "debounced",
                        "latency_ms": 0,
                        "sent_to_meta": False,
                    }
                )
                continue

            res = await engine.chat(
                user_id=fb_user_id,
                message=text,
                channel="messenger",
                image_urls=image_urls or None,
                is_sticker=is_sticker,
            )
            sent_to_meta = (
                await _send_meta_reply_with_images(
                    sender_id, res["reply"], res.get("cards"), public_base_url
                )
                if send_live
                else False
            )
            processed.append(
                {
                    "sender_id": sender_id,
                    "user_id": f"fb_{sender_id}",
                    "reply": res["reply"],
                    "intent": res["intent"],
                    "mode_used": res["mode_used"],
                    "latency_ms": res["latency_ms"],
                    "sent_to_meta": sent_to_meta,
                }
            )

    return {
        "status": "EVENT_RECEIVED",
        "processed_count": len(processed),
        "skipped_echo": skipped_echo,
        "skipped_duplicate": skipped_duplicate,
        "processed": processed,
    }


@app.post("/webhook")
async def meta_webhook_receive(request: Request, background_tasks: BackgroundTasks) -> dict[str, Any]:
    """Nhận sự kiện Messenger thực tế từ Facebook Fanpage (POST); fail-closed khi bật Fanpage hoặc ADMIN_PASSWORD."""
    if (settings.has_meta_token or settings.admin_password) and not settings.meta_app_secret:
        raise HTTPException(
            status_code=403,
            detail="Thiếu META_APP_SECRET: bắt buộc cấu hình chữ ký webhook khi kết nối Fanpage hoặc bật ADMIN_PASSWORD.",
        )
    raw_body = await _read_bounded_body(request, MAX_WEBHOOK_BYTES)
    if settings.meta_app_secret:
        sig = (request.headers.get("x-hub-signature-256") or "").strip()
        expected_sig = "sha256=" + hmac.new(
            settings.meta_app_secret.encode("utf-8"), raw_body, hashlib.sha256
        ).hexdigest()
        if not sig or not hmac.compare_digest(sig, expected_sig):
            raise HTTPException(status_code=403, detail="Sai hoặc thiếu X-Hub-Signature-256")
    try:
        body = json.loads(raw_body.decode("utf-8"))
    except Exception:
        raise HTTPException(status_code=400, detail="Payload JSON không hợp lệ") from None
    public_base_url = _extract_public_base_url(request)
    if settings.has_meta_token:
        background_tasks.add_task(_process_meta_webhook_body, body, True, public_base_url)
        return {"status": "EVENT_RECEIVED", "queued": True}
    return await _process_meta_webhook_body(body, send_live=True, public_base_url=public_base_url)


@app.post("/api/webhook/simulate")
async def api_webhook_simulate(req: WebhookSimulateRequest) -> dict[str, Any]:
    """Đóng gói đúng payload chuẩn Meta Messenger Webhook và chạy kiểm chứng qua bộ lọc is_echo."""
    msg_obj: dict[str, Any] = {
        "mid": "m_simulated_local",
        "is_echo": req.is_echo,
    }
    if req.text:
        msg_obj["text"] = req.text
    if (req.image_url or "").strip():
        msg_obj["attachments"] = [
            {"type": "image", "payload": {"url": req.image_url.strip()}}
        ]
    if req.is_sticker:
        msg_obj["sticker_id"] = 369239263222822

    meta_payload = {
        "object": "page",
        "entry": [
            {
                "id": "PAGE_TEST",
                "messaging": [
                    {
                        "sender": {"id": req.sender_id.strip() or "test_psid_01"},
                        "recipient": {"id": "PAGE_TEST"},
                        "message": msg_obj,
                    }
                ],
            }
        ],
    }
    result = await _process_meta_webhook_body(meta_payload, send_live=False)
    return {"simulated_payload": meta_payload, **result}


# =========================================================================
# ZALO BOT WEBHOOK (bot-api.zaloplatforms.com)
# =========================================================================
async def _process_zalo_update(
    body: dict[str, Any], send_live: bool = True, public_base_url: str = ""
) -> dict[str, Any] | None:
    upd = normalize_update(body)
    if upd["is_bot"] or not upd["supported"]:
        return None
    mid = upd["message_id"]
    if send_live and _webhook_deduper.seen_or_mark(f"zalo:{mid}", mid):
        return None
    chat_id = upd["chat_id"] or upd["user_id"]
    if not chat_id or (not upd["text"] and not upd["image_urls"]):
        return None

    user_id = f"zalo_{chat_id}"
    if db.get_conversation_mode(user_id) == "human":
        inbound_label = upd["text"] or "[Khách gửi hình ảnh]"
        await _record_human_mode_inbound(user_id, "zalo", inbound_label)
        return {
            "chat_id": chat_id,
            "user_id": user_id,
            "display_name": upd["display_name"],
            "event_name": upd["event_name"],
            "reply": "",
            "intent": "human_handoff",
            "mode_used": "human_handoff",
            "latency_ms": 0,
            "sent_to_zalo": False,
            "send_error": "",
        }
    if send_live and settings.has_zalo_bot_config and settings.webhook_debounce_sec > 0:
        _webhook_debouncer.configure(
            settings.webhook_debounce_sec, settings.webhook_debounce_max_sec
        )

        async def _zalo_debounced_cb(
            merged_text: str,
            merged_imgs: list[str],
            _merged_sticker: bool,
            _cid: str = chat_id,
            _uid: str = user_id,
            _dname: str = upd["display_name"],
            _base_url: str = public_base_url,
        ) -> None:
            if db.get_conversation_mode(_uid) == "human":
                inbound_label = merged_text or "[Khách gửi hình ảnh]"
                await _record_human_mode_inbound(_uid, "zalo", inbound_label)
                return
            r_deb = await engine.chat(
                user_id=_uid,
                message=merged_text,
                channel="zalo",
                customer_name=_dname,
                image_urls=merged_imgs or None,
            )
            if r_deb.get("reply"):
                try:
                    await _send_zalo_reply_with_images(
                        _cid, r_deb["reply"], r_deb.get("cards"), _base_url
                    )
                except ZaloBotError as exc:
                    logger.warning("Zalo debounced reply failed for %s: %s", _cid, exc)

        await _webhook_debouncer.enqueue(
            user_id,
            upd["text"],
            images=upd["image_urls"] or None,
            callback=_zalo_debounced_cb,
        )
        return {
            "chat_id": chat_id,
            "user_id": user_id,
            "display_name": upd["display_name"],
            "event_name": upd["event_name"],
            "reply": "",
            "intent": "debounced",
            "mode_used": "debounced",
            "latency_ms": 0,
            "sent_to_zalo": False,
            "send_error": "",
        }

    res = await engine.chat(
        user_id=user_id,
        message=upd["text"],
        channel="zalo",
        customer_name=upd["display_name"],
        image_urls=upd["image_urls"] or None,
    )
    sent_to_zalo = False
    send_error = ""
    if send_live:
        try:
            await _send_zalo_reply_with_images(
                chat_id, res["reply"], res.get("cards"), public_base_url
            )
            sent_to_zalo = True
        except ZaloBotError as exc:
            send_error = str(exc)
    return {
        "chat_id": chat_id,
        "user_id": user_id,
        "display_name": upd["display_name"],
        "event_name": upd["event_name"],
        "reply": res["reply"],
        "intent": res["intent"],
        "mode_used": res["mode_used"],
        "latency_ms": res["latency_ms"],
        "sent_to_zalo": sent_to_zalo,
        "send_error": send_error,
    }


async def _process_zalo_body(
    body: Any, send_live: bool = True, public_base_url: str = ""
) -> dict[str, Any]:
    updates: list[Any]
    if isinstance(body, list):
        updates = body
    elif isinstance(body, dict) and isinstance(body.get("result"), list):
        updates = body["result"]
    elif isinstance(body, dict):
        updates = [body]
    else:
        updates = []

    processed: list[dict[str, Any]] = []
    skipped = 0
    for upd in updates:
        if not isinstance(upd, dict):
            skipped += 1
            continue
        item = await _process_zalo_update(upd, send_live=send_live, public_base_url=public_base_url)
        if item is None:
            skipped += 1
        else:
            processed.append(item)
    return {
        "status": "EVENT_RECEIVED",
        "processed_count": len(processed),
        "skipped_count": skipped,
        "processed": processed,
    }


@app.post("/webhook/zalo")
async def zalo_webhook_receive(request: Request, background_tasks: BackgroundTasks) -> dict[str, Any]:
    """Nhận update từ Zalo Bot; fail-closed khi bật ZALO_BOT_TOKEN hoặc ADMIN_PASSWORD."""
    if settings.zalo_bot_webhook_secret or settings.has_zalo_bot_config or settings.admin_password:
        if not settings.zalo_bot_webhook_secret:
            raise HTTPException(
                status_code=403,
                detail="Thiếu ZALO_BOT_WEBHOOK_SECRET: bắt buộc cấu hình secret khi kết nối Zalo Bot hoặc bật ADMIN_PASSWORD.",
            )
        if not verify_webhook_secret(request.headers.get("x-bot-api-secret-token")):
            raise HTTPException(status_code=403, detail="Sai hoặc thiếu X-Bot-Api-Secret-Token")
    raw_body = await _read_bounded_body(request, MAX_WEBHOOK_BYTES)
    try:
        body = json.loads(raw_body.decode("utf-8"))
    except Exception:
        raise HTTPException(status_code=400, detail="Payload JSON không hợp lệ") from None
    public_base_url = _extract_public_base_url(request)
    if settings.has_zalo_bot_config:
        background_tasks.add_task(_process_zalo_body, body, True, public_base_url)
        return {"status": "EVENT_RECEIVED", "queued": True}
    return await _process_zalo_body(body, send_live=True, public_base_url=public_base_url)


@app.post("/api/webhook/zalo/simulate")
async def api_zalo_webhook_simulate(req: ZaloSimulateRequest) -> dict[str, Any]:
    """Giả lập update Zalo Bot (không gửi tin thật) để kiểm chứng luồng xử lý."""
    payload = build_simulated_update(req.chat_id, req.text, req.image_url)
    result = await _process_zalo_body(payload, send_live=False)
    return {"simulated_payload": payload, **result}
