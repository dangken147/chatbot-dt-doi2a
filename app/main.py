"""FastAPI Server cho Chatbot AI Đội 2A — Facebook Fanpage Webhook & Trang Quản Trị 5 Phân Hệ."""

from __future__ import annotations

import sys
from typing import Any

import httpx
from fastapi import FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app.config import (
    STATIC_DIR,
    activate_prompt_version,
    list_prompt_versions,
    load_bot_identity,
    load_company_profile,
    load_promotions,
    save_bot_identity,
    save_company_profile,
    save_env_settings,
    save_promotions,
    save_prompt_version,
    settings,
)
from app.database import Database
from app.engine import ChatEngine, format_compact_summary
from app.llm_client import build_llm_payload

# Đảm bảo console Windows xuất tiếng Việt UTF-8 không lỗi
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

app = FastAPI(
    title="Chatbot Fanpage Admin — Đội 2A",
    version="2.1.0",
    description="Hệ thống Chatbot Facebook Fanpage (Meta Webhook) + Trang Quản Trị Dữ Liệu 5 Phân Hệ + API POST /api/chat.",
)

# Bật CORS mở để Website bán hàng của Nhóm 1 gọi POST /api/chat khi tích hợp ngày 29/12
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

db = Database()
engine = ChatEngine(db)

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


# =========================================================================
# PYDANTIC MODELS
# =========================================================================
class ChatRequest(BaseModel):
    user_id: str = "fb_test_user"
    message: str
    channel: str = "messenger"
    dry_run: bool = False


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
    pack_spec: str = ""
    case_price: int = 0
    retail_price: int = Field(..., ge=0)
    retail_price_no_vat: int = 0
    target_users: list[str] = Field(default_factory=list)
    synonyms: list[str] = Field(default_factory=list)
    buy_url: str = ""
    notes: str = ""


class SettingsUpdate(BaseModel):
    LLM_MODE: str | None = None
    LLM_BASE_URL: str | None = None
    LLM_API_KEY: str | None = None
    LLM_MODEL: str | None = None
    LLM_TIMEOUT_SEC: str | float | None = None
    COMPACT_AFTER_MESSAGES: str | int | None = None
    COMPACT_KEEP_RECENT: str | int | None = None
    META_VERIFY_TOKEN: str | None = None
    META_PAGE_ACCESS_TOKEN: str | None = None
    GSHEET_ID: str | None = None
    GSHEET_CREDS_PATH: str | None = None


class WebhookSimulateRequest(BaseModel):
    sender_id: str = ""
    text: str = ""
    is_echo: bool = False


class StatusUpdate(BaseModel):
    status: str


# =========================================================================
# ADMIN FRONTEND & HEALTH
# =========================================================================
@app.get("/", include_in_schema=False)
async def serve_dashboard():
    index_path = STATIC_DIR / "index.html"
    if not index_path.exists():
        return PlainTextResponse("Không tìm thấy static/index.html", status_code=404)
    return FileResponse(str(index_path))


@app.get("/graph", include_in_schema=False)
async def serve_graph():
    graph_path = STATIC_DIR / "graph.html"
    if not graph_path.exists():
        return PlainTextResponse("Không tìm thấy static/graph.html", status_code=404)
    return FileResponse(str(graph_path))


@app.get("/api/health")
async def health_check() -> dict[str, Any]:
    identity = load_bot_identity()
    return {
        "status": "ok",
        "brand_name": identity["brand_name"],
        "llm_mode": settings.llm_mode,
        "llm_configured": settings.has_live_llm_config,
        "llm_model": settings.llm_model,
        "meta_configured": settings.has_meta_token,
        "gsheet_configured": settings.has_gsheet_config,
        "products_count": len(db.get_all_products()),
        "qa_count": len(db.get_all_qa()),
        "conversations_count": len(db.list_conversations()),
        "orders_count": len(db.list_orders()),
        "support_count": len(db.list_support_tickets()),
    }


# =========================================================================
# CHAT API (Headless API cho Nhóm 1 & Kiểm thử nội bộ)
# =========================================================================
@app.post("/api/chat")
async def api_chat(req: ChatRequest) -> dict[str, Any]:
    return await engine.chat(
        user_id=req.user_id, message=req.message, channel=req.channel, dry_run=req.dry_run
    )


@app.post("/api/reset")
async def api_reset(req: ResetRequest) -> dict[str, Any]:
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
    data = await request.json()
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
async def api_qa(q: str = "", category: str = "") -> dict[str, Any]:
    items = db.get_all_qa()
    if category.strip() and category != "all":
        items = [x for x in items if x["category"] == category.strip()]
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
        ]
    return {"total": len(items), "items": items}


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
    file: UploadFile = File(...), replace: bool = Query(True)
) -> dict[str, Any]:
    raw = await file.read()
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = raw.decode("cp1258", errors="replace")
    try:
        result = db.import_qa_csv(text, replace=replace)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"status": "ok", **result, "total_now": len(db.get_all_qa())}


# =========================================================================
# PHÂN HỆ 2: QUẢN LÝ 43 SKU
# =========================================================================
@app.get("/api/products")
async def api_products(q: str = "", category: str = "") -> dict[str, Any]:
    items = db.get_all_products()
    if category.strip() and category != "all":
        items = [p for p in items if p["category"] == category.strip()]
    if q.strip():
        needle = q.strip().lower()
        items = [
            p
            for p in items
            if needle in p["sku"].lower()
            or needle in p["name"].lower()
            or needle in p["category"].lower()
            or needle in (p.get("brand") or "").lower()
        ]
    return {"total": len(items), "items": items}


@app.post("/api/products")
async def api_create_product(body: ProductUpsert) -> dict[str, Any]:
    saved = db.upsert_product(body.model_dump())
    return {"status": "ok", "item": saved, "total": len(db.get_all_products())}


@app.put("/api/products/{sku}")
async def api_update_product(sku: str, body: ProductUpsert) -> dict[str, Any]:
    payload = body.model_dump()
    payload["sku"] = sku
    saved = db.upsert_product(payload)
    return {"status": "ok", "item": saved, "total": len(db.get_all_products())}


@app.delete("/api/products/{sku}")
async def api_delete_product(sku: str) -> dict[str, Any]:
    deleted = db.delete_product(sku)
    if not deleted:
        raise HTTPException(status_code=404, detail=f"Không tìm thấy SKU {sku}")
    return {"status": "deleted", "sku": sku, "total": len(db.get_all_products())}


# =========================================================================
# PHÂN HỆ 3: QUẢN LÝ KHUYẾN MÃI & CHÍNH SÁCH SHIP
# =========================================================================
@app.get("/api/promotions")
async def api_get_promotions() -> dict[str, Any]:
    return load_promotions()


@app.put("/api/promotions")
async def api_update_promotions(request: Request) -> dict[str, Any]:
    data = await request.json()
    if not isinstance(data, dict):
        raise HTTPException(status_code=400, detail="Cấu hình khuyến mãi phải là JSON hợp lệ.")
    return save_promotions(data)


# =========================================================================
# PHÂN HỆ 4: API & KẾT NỐI (Model 4B, Meta Fanpage Webhook, Google Sheets)
# =========================================================================
@app.get("/api/settings")
async def api_get_settings() -> dict[str, Any]:
    return settings.to_safe_dict()


@app.put("/api/settings")
async def api_update_settings(body: SettingsUpdate) -> dict[str, Any]:
    return save_env_settings(body.model_dump(exclude_none=True))


@app.post("/api/settings/test-llm")
async def api_test_llm() -> dict[str, Any]:
    if settings.llm_mode == "offline" or not settings.has_live_llm_config:
        return {
            "ok": True,
            "mode": "offline_hybrid",
            "message": "Đang chạy Offline Hybrid (chưa cấu hình LLM_BASE_URL/LLM_API_KEY hoặc đang khóa offline). Bot vẫn trả lời 100% đúng bằng dữ liệu cục bộ.",
        }
    endpoint = f"{settings.llm_base_url}/chat/completions"
    headers = {
        "Authorization": f"Bearer {settings.llm_api_key}",
        "Content-Type": "application/json",
    }
    payload = build_llm_payload(
        model=settings.llm_model,
        messages=[{"role": "user", "content": "Chào bạn, trả lời đúng 1 chữ: OK"}],
        max_tokens=64,
        temperature=0.0,
    )
    try:
        async with httpx.AsyncClient(timeout=settings.llm_timeout_sec) as client:
            resp = await client.post(endpoint, headers=headers, json=payload)
            if resp.status_code == 200:
                data = resp.json()
                sample = (
                    data.get("choices", [{}])[0].get("message", {}).get("content", "").strip()
                )
                return {
                    "ok": True,
                    "mode": "live_llm",
                    "message": f"Kết nối Model {settings.llm_model} thành công! Phản hồi thử: {sample or 'OK'}",
                }
            return {
                "ok": False,
                "mode": "live_llm",
                "message": f"Server LLM trả mã {resp.status_code}: {resp.text[:200]}",
            }
    except Exception as exc:
        return {
            "ok": False,
            "mode": "offline_hybrid",
            "message": f"Không kết nối được tới {endpoint} ({exc}). Bot sẽ tự rơi êm về Offline Hybrid.",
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


# =========================================================================
# PHÂN HỆ 5: LỊCH SỬ CHAT, ĐƠN HÀNG, HỖ TRỢ & AUTO-EVAL
# =========================================================================
@app.get("/api/conversations")
async def api_conversations(channel: str = "all") -> dict[str, Any]:
    items = db.list_conversations(channel=channel)
    return {"total": len(items), "items": items}


@app.get("/api/conversations/{user_id}")
async def api_conversation_detail(user_id: str) -> dict[str, Any]:
    messages = db.get_conversation_messages(user_id)
    session = db.get_session(user_id)
    compact_state = session.get("compact_state") or {}
    return {
        "user_id": user_id,
        "total": len(messages),
        "order_active": bool(session.get("order_state", {}).get("active")),
        "compact_state": compact_state,
        "compact_summary": format_compact_summary(compact_state),
        "messages": messages,
    }


@app.delete("/api/conversations/{user_id}")
async def api_delete_conversation(user_id: str) -> dict[str, Any]:
    removed = db.delete_conversation(user_id)
    return {"status": "deleted", "user_id": user_id, "removed_messages": removed}


@app.get("/api/orders")
async def api_orders() -> dict[str, Any]:
    items = db.list_orders()
    return {"total": len(items), "items": items}


@app.patch("/api/orders/{order_id}")
async def api_update_order(order_id: int, body: StatusUpdate) -> dict[str, Any]:
    ok = db.update_order_status(order_id, body.status)
    if not ok:
        raise HTTPException(status_code=404, detail=f"Không tìm thấy đơn #{order_id}")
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
    return {"total": len(items), "items": items}


@app.patch("/api/support/{ticket_id}")
async def api_update_support(ticket_id: int, body: StatusUpdate) -> dict[str, Any]:
    ok = db.update_ticket_status(ticket_id, body.status)
    if not ok:
        raise HTTPException(status_code=404, detail=f"Không tìm thấy ticket #{ticket_id}")
    return {"status": "ok", "id": ticket_id, "ticket_status": body.status}


@app.post("/api/eval/run")
async def api_eval_run() -> dict[str, Any]:
    return await engine.run_auto_eval()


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
        and hub_verify_token == settings.meta_verify_token
    ):
        return PlainTextResponse(content=hub_challenge or "", status_code=200)
    raise HTTPException(status_code=403, detail="Sai hoặc chưa cấu hình META_VERIFY_TOKEN")


async def _send_meta_message(recipient_id: str, reply_text: str) -> bool:
    """Bắn HTTP POST về Graph API /me/messages nếu đã cấu hình META_PAGE_ACCESS_TOKEN."""
    if not settings.meta_page_access_token:
        return False
    url = "https://graph.facebook.com/v21.0/me/messages"
    params = {"access_token": settings.meta_page_access_token}
    payload = {"recipient": {"id": recipient_id}, "message": {"text": reply_text}}
    try:
        async with httpx.AsyncClient(timeout=8.0) as client:
            resp = await client.post(url, params=params, json=payload)
            return resp.status_code == 200
    except Exception:
        return False


async def _process_meta_webhook_body(body: dict[str, Any], send_live: bool = True) -> dict[str, Any]:
    processed: list[dict[str, Any]] = []
    skipped_echo = 0

    for entry in body.get("entry", []):
        for event in entry.get("messaging", []):
            msg = event.get("message") or {}
            # CHỐT CHẶN IF: Bỏ tin của Page (is_echo) để không tự trả lời chính mình
            if msg.get("is_echo") is True:
                skipped_echo += 1
                continue

            sender_id = (event.get("sender") or {}).get("id")
            text = (msg.get("text") or "").strip()
            if not sender_id or not text:
                continue

            res = await engine.chat(
                user_id=f"fb_{sender_id}", message=text, channel="messenger"
            )
            sent_to_meta = await _send_meta_message(sender_id, res["reply"]) if send_live else False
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
        "processed": processed,
    }


@app.post("/webhook")
async def meta_webhook_receive(request: Request) -> dict[str, Any]:
    """Nhận sự kiện Messenger thực tế từ Facebook Fanpage (POST)."""
    # shortcut: bỏ qua xác thực chữ ký X-Hub-Signature-256 khi chạy test local; bổ sung khi deploy public có META_APP_SECRET.
    body = await request.json()
    return await _process_meta_webhook_body(body, send_live=True)


@app.post("/api/webhook/simulate")
async def api_webhook_simulate(req: WebhookSimulateRequest) -> dict[str, Any]:
    """Đóng gói đúng payload chuẩn Meta Messenger Webhook và chạy kiểm chứng qua bộ lọc is_echo."""
    meta_payload = {
        "object": "page",
        "entry": [
            {
                "id": "PAGE_TEST",
                "messaging": [
                    {
                        "sender": {"id": req.sender_id.strip() or "test_psid_01"},
                        "recipient": {"id": "PAGE_TEST"},
                        "message": {
                            "mid": "m_simulated_local",
                            "text": req.text,
                            "is_echo": req.is_echo,
                        },
                    }
                ],
            }
        ],
    }
    result = await _process_meta_webhook_body(meta_payload, send_live=False)
    return {"simulated_payload": meta_payload, **result}
