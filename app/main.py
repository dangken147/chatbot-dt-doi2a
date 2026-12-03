"""FastAPI Server cho Chatbot AI Siêu Thị DT — Web Demo, Widget Nhóm 1 & Meta Webhook."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import httpx
from fastapi import FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from app.config import STATIC_DIR, settings
from app.database import Database
from app.engine import ChatEngine

# Đảm bảo console Windows xuất tiếng Việt UTF-8 không lỗi
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

app = FastAPI(
    title="Chatbot AI Siêu Thị DT — Đội 2A (Upbase)",
    version="1.0.0",
    description="Hệ thống Chatbot tư vấn 43 SKU, nhận đơn 6 bước, Webhook Messenger và Widget nhúng Web Nhóm 1.",
)

# Bật CORS mở để Website bán hàng của Nhóm 1 gọi API trực tiếp không bị chặn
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


class ChatRequest(BaseModel):
    user_id: str = "demo_user"
    message: str
    channel: str = "web"


class ResetRequest(BaseModel):
    user_id: str = "demo_user"


@app.get("/", include_in_schema=False)
async def serve_dashboard():
    index_path = STATIC_DIR / "index.html"
    if not index_path.exists():
        return PlainTextResponse("Không tìm thấy static/index.html", status_code=404)
    return FileResponse(str(index_path))


@app.get("/shop-demo", include_in_schema=False)
async def serve_shop_demo():
    shop_path = STATIC_DIR / "shop_nhom1_demo.html"
    if not shop_path.exists():
        return PlainTextResponse("Không tìm thấy static/shop_nhom1_demo.html", status_code=404)
    return FileResponse(str(shop_path))


@app.get("/api/health")
async def health_check() -> dict[str, Any]:
    return {
        "status": "ok",
        "llm_mode": settings.llm_mode,
        "llm_configured": settings.has_live_llm_config,
        "llm_model": settings.llm_model,
        "gsheet_configured": settings.has_gsheet_config,
        "products_count": len(db.get_all_products()),
        "qa_count": len(db.get_all_qa()),
        "orders_count": len(db.list_orders()),
        "support_count": len(db.list_support_tickets()),
    }


@app.post("/api/chat")
async def api_chat(req: ChatRequest) -> dict[str, Any]:
    return await engine.chat(user_id=req.user_id, message=req.message, channel=req.channel)


@app.post("/api/reset")
async def api_reset(req: ResetRequest) -> dict[str, Any]:
    db.reset_session(req.user_id)
    return {"status": "reset", "user_id": req.user_id}


@app.get("/api/products")
async def api_products(q: str = "") -> dict[str, Any]:
    items = db.get_all_products()
    if q.strip():
        needle = q.strip().lower()
        items = [
            p
            for p in items
            if needle in p["sku"].lower()
            or needle in p["name"].lower()
            or needle in p["category"].lower()
        ]
    return {"total": len(items), "items": items}


@app.get("/api/qa")
async def api_qa() -> dict[str, Any]:
    items = db.get_all_qa()
    return {"total": len(items), "items": items}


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


@app.get("/api/orders")
async def api_orders() -> dict[str, Any]:
    items = db.list_orders()
    return {"total": len(items), "items": items}


@app.get("/api/support")
async def api_support() -> dict[str, Any]:
    items = db.list_support_tickets()
    return {"total": len(items), "items": items}


@app.post("/api/eval/run")
async def api_eval_run() -> dict[str, Any]:
    return await engine.run_auto_eval()


# =========================================================================
# META MESSENGER WEBHOOK (Đúng luồng n8n anh Nhật gửi: GET Verify + POST + If bỏ is_echo)
# =========================================================================
@app.get("/webhook")
async def meta_webhook_verify(
    hub_mode: str | None = Query(None, alias="hub.mode"),
    hub_verify_token: str | None = Query(None, alias="hub.verify_token"),
    hub_challenge: str | None = Query(None, alias="hub.challenge"),
):
    """Xác minh kết nối Meta Webhook (Respond to Webhook — GET)."""
    if hub_mode == "subscribe" and hub_verify_token == settings.meta_verify_token:
        return PlainTextResponse(content=hub_challenge or "", status_code=200)
    raise HTTPException(status_code=403, detail="Sai hub.verify_token")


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


@app.post("/webhook")
async def meta_webhook_receive(request: Request) -> dict[str, Any]:
    """
    Nhận sự kiện Messenger (POST):
    - Node If: Bỏ qua toàn bộ tin nhắn do chính Page gửi (is_echo = true) để chống lặp vô tận.
    - Edit Fields: Lấy sender.id và message.text -> gọi ChatEngine -> gửi phản hồi.
    """
    body = await request.json()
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
            sent_to_meta = await _send_meta_message(sender_id, res["reply"])
            processed.append(
                {
                    "sender_id": sender_id,
                    "reply": res["reply"],
                    "intent": res["intent"],
                    "sent_to_meta": sent_to_meta,
                }
            )

    return {
        "status": "EVENT_RECEIVED",
        "processed_count": len(processed),
        "skipped_echo": skipped_echo,
        "processed": processed,
    }
