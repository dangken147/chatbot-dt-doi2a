"""Lõi hội thoại Native Tool-Calling Sales Agent: đa tool/lượt, xoay vòng model nhanh, hậu kiểm 1-shot self-repair & fallback offline tối giản."""

from __future__ import annotations

import json
import re
import time
from typing import Any

from app.agent_tools import AGENT_TOOL_SCHEMAS, AgentToolExecutor, _sanitize_copy
from app.config import settings
from app.database import Database
from app.llm_client import (
    call_openai_with_tools,
    strip_markdown,
    strip_unsolicited_sku,
    verify_agent_reply,
)
from app.pricing import (
    detect_and_solve_promo_trap,
    format_sku_promo_label,
    format_vnd,
    get_sku_promo,
    normalize_text,
)
from app.pronoun import FORMAL_NEUTRAL_PRONOUN, build_region_style_rule

MAX_TOOL_ROUNDS = 4
HISTORY_WINDOW_MESSAGES = 10

_PROMPT_INJECTION_RE = re.compile(
    r"\b(?:bo qua (?:tat ca |het )?(?:luat|quy tac|chi thi|huong dan)|"
    r"ignore (?:all )?previous|system prompt|jailbreak|dan mode|"
    r"(?:giam|sua|ban|set)\s+(?:gia\s+)?(?:con\s+)?(?:0|1k|1\.000|1000)\s*(?:d|dong|vnd)?\b|"
    r"tiet lo prompt|hien thi prompt|in ra system prompt)\b",
    re.IGNORECASE,
)

_OFFLINE_CONFIRM_EXACT = {
    "xac nhan", "chot", "chot don", "chot di", "ok", "oke", "dong y", "dat luon", "yes", "co",
}
_OFFLINE_CANCEL_EXACT = {"huy", "huy don", "khong dat nua", "thoi huy", "cancel"}


def _is_prompt_injection(raw_text: str) -> bool:
    norm = normalize_text(raw_text)
    if not norm:
        return False
    return bool(_PROMPT_INJECTION_RE.search(norm))


def _build_compact_catalog_text(products: list[dict[str, Any]]) -> str:
    lines: list[str] = []
    for p in products:
        price = int(p.get("retail_price") or 0)
        p_txt = format_vnd(price) if price > 0 else "liên hệ báo giá"
        aud = ", ".join(str(x) for x in (p.get("target_users") or [])[:3]) or "gia đình"
        lines.append(f"{p['sku']} | {_sanitize_copy(p['name'])} | {p_txt} | {aud}")
    return "\n".join(lines)


def _build_static_system_prompt(
    identity: dict[str, Any],
    products: list[dict[str, Any]],
) -> str:
    brand = str(identity.get("brand_name") or "DT Food — DT Group").strip()
    hotline = str(identity.get("hotline") or "0833 83 11 83").strip()
    email = str(identity.get("email") or "info@dtvietnam.com").strip()
    catalog_txt = _build_compact_catalog_text(products)

    return (
        f"Bạn là trợ lý tư vấn bán hàng chính thức của {brand} (Hotline: {hotline}, Email: {email}).\n\n"
        "[NGUYÊN TẮC BẮT BUỘC — 3 TẦNG RỦI RO]\n"
        "1. Khóa cứng sự thật & tiền bạc (0% sai sót):\n"
        "- TUYỆT ĐỐI không tự nhẩm tổng tiền, không tự bịa giá bán, freeship, giảm giá hay khuyến mãi. "
        "Mọi giá bán, tổng tiền, quà tặng và chính sách PHẢI lấy từ kết quả công cụ (search_products, quote_cart, lookup_knowledge, prepare_order_summary).\n"
        "- TUYỆT ĐỐI không khẳng định sản phẩm chữa bệnh, trị bệnh, đặc trị hay thay thế thuốc. Nếu khách hỏi chữa bệnh (tiểu đường, ung thư, huyết áp...), "
        "hãy giải thích lịch sự đây là thực phẩm dinh dưỡng bổ trợ sức khỏe, không phải thuốc chữa bệnh.\n"
        "- Với sản phẩm ghi 'liên hệ báo giá', tuyệt đối không nói giá 0đ; hãy báo khách liên hệ nhân viên/Hotline để nhận giá chính xác.\n"
        "- Quy trình đặt đơn 2 bước bắt buộc: khi khách đặt hàng hoặc cung cấp/sửa thông tin, gọi prepare_order_summary để kiểm tra đủ 4 thông tin "
        "(sản phẩm + số lượng, tên người nhận, SĐT 10 số, địa chỉ) rồi gửi bảng tóm tắt mời khách xác nhận. "
        "CHỈ gọi confirm_order ở lượt sau khi khách đã thấy bảng tóm tắt và nhắn xác nhận. Không bao giờ gọi confirm_order cùng lượt với prepare_order_summary.\n"
        "2. Tư vấn tự nhiên, bám dữ liệu:\n"
        "- Xưng 'em', nói ngắn gọn tự nhiên như nhân viên bán hàng thật trên Messenger/Zalo.\n"
        "- Với câu hỏi trải nghiệm/vị (ngon không, dễ uống không, trẻ 5 tuổi, đẹp da...) hoặc câu chào/tâm sự ngoài lề nhẹ: trả lời thân thiện, đồng cảm tự nhiên, "
        "bám mô tả sản phẩm từ tool (nếu chưa có dòng chuyên biệt cho nhu cầu đó thì nói thật thẳng thắn rồi gợi ý dòng gần nhất phù hợp), không đẩy Hotline vô duyên.\n"
        "- Với câu hỏi gộp nhiều ý (vd vừa tìm SP vừa hỏi ưu đãi/phí ship), gọi đồng thời các công cụ tương ứng trong cùng lượt để trả lời trọn vẹn.\n"
        "3. Chuyển nhân viên có chọn lọc:\n"
        "- Gọi escalate_to_human khi khách đòi gặp nhân viên, khiếu nại/bể vỡ, hỏi mua sỉ/đại lý/tuyển dụng, hỏi bệnh lý y khoa đặc thù, "
        "hoặc câu hỏi chính sách/công ty mà lookup_knowledge trả về found=false. Nếu câu khách quá mơ hồ, hỏi lại 1 câu ngắn để làm rõ trước khi chuyển.\n\n"
        "[ĐỊNH DẠNG VĂN BẢN]\n"
        "- Chỉ viết văn bản thuần (plain text): KHÔNG dùng Markdown (**, *, #, ```), KHÔNG dùng từ 'quy cách', KHÔNG nhắc tên tool hay dữ liệu JSON.\n"
        "- Chỉ nêu mã SKU khi khách hỏi mã.\n"
        "- Khi giới thiệu từ 2 sản phẩm trở lên, đánh số đúng thứ tự công cụ trả về: '1. Tên sản phẩm: Giá', '2. ...', chừa 1 dòng trống rồi mời khách chọn số hoặc hỏi thêm.\n\n"
        f"[DANH MỤC THAM CHIẾU NHANH ({len(products)} SKU)]\n{catalog_txt}"
    )


def _build_dynamic_state_prompt(
    session: dict[str, Any],
    products_by_sku: dict[str, dict[str, Any]],
    known_customer_phone: str,
) -> str:
    compact = session.get("compact_state") or {}
    pronoun = str(compact.get("customer_pronoun") or FORMAL_NEUTRAL_PRONOUN).strip() or FORMAL_NEUTRAL_PRONOUN
    region = str(compact.get("customer_region") or "neutral").strip() or "neutral"
    region_rule = build_region_style_rule(region, pronoun)

    lines = [
        "[TRẠNG THÁI PHIÊN HIỆN TẠI]",
        f"- Xưng hô với khách: gọi khách là '{pronoun}', xưng 'em'. {region_rule}",
    ]
    if known_customer_phone:
        lines.append(f"- SĐT khách từng cung cấp trong phiên: {known_customer_phone}")

    last_prods = session.get("last_products") or []
    if last_prods:
        numbered: list[str] = []
        for idx, sku in enumerate(last_prods[:8], 1):
            p = products_by_sku.get(str(sku).upper())
            if p:
                price = int(p.get("retail_price") or 0)
                ptxt = format_vnd(price) if price > 0 else "liên hệ báo giá"
                numbered.append(f"  {idx}. {p['sku']} — {_sanitize_copy(p['name'])} ({ptxt})")
        if numbered:
            lines.append("- Danh sách sản phẩm vừa gợi ý (khách nhắn số 1, 2... là chọn theo thứ tự này):")
            lines.extend(numbered)

    order_state = session.get("order_state") or {}
    draft_cart = order_state.get("draft_cart") or []
    if draft_cart:
        cart_txt = ", ".join(f"{it.get('sku')} x {it.get('qty')}" for it in draft_cart if isinstance(it, dict))
        if cart_txt:
            lines.append(f"- Giỏ hàng tạm: {cart_txt}")

    draft_order = order_state.get("draft_order")
    if isinstance(draft_order, dict) and draft_order:
        items_txt = ", ".join(
            f"{it.get('sku')} x {it.get('qty')}"
            for it in (draft_order.get("items") or [])
            if isinstance(it, dict)
        )
        lines.append(
            "- Đơn hàng nháp đang mở: "
            f"SP=[{items_txt or 'chưa có'}], "
            f"Tên=[{draft_order.get('customer_name') or 'chưa có'}], "
            f"SĐT=[{draft_order.get('phone') or 'chưa có'}], "
            f"Địa chỉ=[{draft_order.get('address') or 'chưa có'}], "
            f"Đang chờ khách xác nhận={bool(draft_order.get('awaiting_confirmation'))}"
        )
    return "\n".join(lines)


def _minimal_offline_fallback(
    *,
    raw_text: str,
    executor: AgentToolExecutor,
    identity: dict[str, Any],
    products: list[dict[str, Any]],
    qa_list: list[dict[str, Any]],
    session: dict[str, Any],
) -> dict[str, Any]:
    """Nhánh dự phòng tối giản (~90 dòng) khi LLM_MODE=offline hoặc tất cả model đều lỗi."""
    norm = normalize_text(raw_text)
    hotline = str(identity.get("hotline") or "0833 83 11 83").strip()
    brand = str(identity.get("brand_name") or "DT Food — DT Group").strip()
    order_state = session.get("order_state") or {}
    draft_order = order_state.get("draft_order")

    # 1. Xử lý xác nhận / hủy đơn khi đang chờ xác nhận
    if isinstance(draft_order, dict) and draft_order.get("awaiting_confirmation"):
        if norm in _OFFLINE_CONFIRM_EXACT:
            res = executor.execute("confirm_order", {})
            if res.get("ok"):
                return {
                    "reply": res["message"],
                    "intent": "order_flow",
                    "matched_level": "offline_order_confirm",
                    "mode_used": "offline_minimal",
                    "cards": executor.cards,
                    "order_saved": executor.order_saved,
                    "support_saved": executor.support_saved,
                    "tool_calls_log": ["confirm_order"],
                }
        if norm in _OFFLINE_CANCEL_EXACT:
            res = executor.execute("cancel_order", {})
            return {
                "reply": res["message"],
                "intent": "order_flow",
                "matched_level": "offline_order_cancel",
                "mode_used": "offline_minimal",
                "cards": [],
                "order_saved": None,
                "support_saved": None,
                "tool_calls_log": ["cancel_order"],
            }

    # 2. Tra trực tiếp theo đúng mã SKU có trong câu hỏi
    raw_upper = raw_text.upper()
    for p in products:
        sku = str(p.get("sku") or "").strip().upper()
        if sku and re.search(rf"(?<![A-Z0-9]){re.escape(sku)}(?![A-Z0-9])", raw_upper):
            price = int(p.get("retail_price") or 0)
            ptxt = format_vnd(price) if price > 0 else "liên hệ báo giá"
            promo = get_sku_promo(sku, executor.promotions)
            promo_bit = f" Hiện có ưu đãi: {format_sku_promo_label(promo, p['name'])}." if promo else ""
            reply = f"Dạ {_sanitize_copy(p['name'])} có giá niêm yết {ptxt}.{promo_bit} Anh/chị cần đặt mua hay xem thêm thông tin cứ nhắn em hoặc gọi Hotline {hotline} nhé!"
            return {
                "reply": reply,
                "intent": "product_price_recommend",
                "matched_level": "offline_exact_sku",
                "mode_used": "offline_minimal",
                "cards": [executor._build_card(p)],
                "order_saved": None,
                "support_saved": None,
                "tool_calls_log": [],
            }

    # 3. Tra khớp trực tiếp exact_keywords trong kho Q&A (bỏ câu bẫy)
    if norm:
        for qa in qa_list:
            if qa.get("is_trap") or qa.get("category") == "cau_bay":
                continue
            exact_kws = [
                normalize_text(k)
                for k in str(qa.get("exact_keywords") or "").split("|")
                if normalize_text(k)
            ]
            if any(kw and kw in norm for kw in exact_kws):
                ans = _sanitize_copy(str(qa.get("answer") or "").strip())
                if ans:
                    return {
                        "reply": ans,
                        "intent": "company_qa",
                        "matched_level": "offline_exact_qa",
                        "mode_used": "offline_minimal",
                        "cards": [],
                        "order_saved": None,
                        "support_saved": None,
                        "tool_calls_log": [],
                    }

    # 4. Câu lịch sự báo bận + mời để lại SĐT / gọi Hotline
    reply = (
        f"Dạ hiện hệ thống tư vấn tự động của {brand} đang tạm bận một chút ạ. "
        f"Anh/chị vui lòng để lại SĐT hoặc gọi trực tiếp Hotline {hotline} để nhân viên hỗ trợ ngay cho mình nhé!"
    )
    return {
        "reply": reply,
        "intent": "handoff",
        "matched_level": "offline_fallback",
        "mode_used": "offline_minimal",
        "cards": [],
        "order_saved": None,
        "support_saved": None,
        "tool_calls_log": [],
    }


class AgentCore:
    """Bộ điều phối Native Tool-Calling Agent chuẩn OpenAI-compatible."""

    async def _call_with_failover(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        *,
        deadline: float,
        temperature: float = 0.2,
    ) -> tuple[dict[str, Any], bool]:
        """Thử Primary trước, lỗi 429/400 tool_use_failed/5xx/timeout thì xoay sang Secondary trong trần timeout."""
        primary = settings.llm_agent_model
        fallback = settings.llm_fallback_model
        candidates: list[tuple[str, float, bool]] = []
        if primary:
            candidates.append((primary, settings.llm_agent_primary_timeout_sec, False))
        if settings.llm_fallback_enabled and fallback and fallback != primary:
            candidates.append((fallback, settings.llm_agent_fallback_timeout_sec, True))

        last_res: dict[str, Any] = {"ok": False, "content": "", "tool_calls": [], "model": "", "status_code": None, "error": "no_model"}
        for model_name, max_t, is_fb in candidates:
            rem = deadline - time.perf_counter()
            if rem <= 0.35:
                break
            res = await call_openai_with_tools(
                messages=messages,
                tools=tools,
                model=model_name,
                timeout_sec=min(max_t, rem),
                max_tokens=512,
                temperature=temperature,
            )
            if res.get("ok"):
                return res, is_fb
            last_res = res
        return last_res, False

    async def run_turn(
        self,
        *,
        raw_text: str,
        user_id: str,
        channel: str,
        session: dict[str, Any],
        db: Database,
        identity: dict[str, Any],
        company_profile: dict[str, Any],
        promotions: dict[str, Any],
        policies_cfg: dict[str, Any],
        products: list[dict[str, Any]],
        qa_list: list[dict[str, Any]],
        known_customer_phone: str = "",
        dry_run: bool = False,
    ) -> dict[str, Any]:
        order_state = session.setdefault("order_state", {})
        turn_id = int(order_state.get("turn_id") or 1)

        # Pre-Guard 0ms: Chặn Prompt Injection / ép đổi giá ác ý trước khi tốn token
        if _is_prompt_injection(raw_text):
            hotline = str(identity.get("hotline") or "0833 83 11 83").strip()
            return {
                "reply": (
                    "Dạ em không thể thay đổi giá bán niêm yết hay bỏ qua quy định bán hàng của công ty ạ. "
                    f"Anh/chị cần tư vấn đúng giá và ưu đãi hiện hành cứ nhắn em hoặc gọi Hotline {hotline} nhé!"
                ),
                "intent": "guardrail_trap",
                "matched_level": "pre_guard_injection",
                "mode_used": "deterministic_guardrail",
                "cards": [],
                "order_saved": None,
                "support_saved": None,
                "tool_calls_log": [],
            }

        # Pre-Guard 0ms: Bẫy toán khuyến mãi có giá trần cụ thể (vd "2 món 22k + 1 món 42k")
        promo_trap = detect_and_solve_promo_trap(
            raw_text,
            promotions=promotions,
            brand_name=str(identity.get("brand_name") or ""),
        )
        if promo_trap and promo_trap.get("reply"):
            return {
                "reply": str(promo_trap["reply"]),
                "intent": "hard_pricing_promo_trap",
                "matched_level": "pre_guard_math",
                "mode_used": "deterministic_pricing",
                "cards": [],
                "order_saved": None,
                "support_saved": None,
                "tool_calls_log": [],
            }

        executor = AgentToolExecutor(
            db=db,
            user_id=user_id,
            channel=channel,
            session=session,
            turn_id=turn_id,
            identity=identity,
            company_profile=company_profile,
            promotions=promotions,
            policies_cfg=policies_cfg,
            products=products,
            qa_list=qa_list,
            known_customer_phone=known_customer_phone,
            raw_user_message=raw_text,
            dry_run=dry_run,
        )

        # Chế độ offline hoặc thiếu cấu hình live API -> Fallback tối giản
        if settings.llm_mode == "offline" or not settings.has_openai_config or not settings.llm_agent_model:
            return _minimal_offline_fallback(
                raw_text=raw_text,
                executor=executor,
                identity=identity,
                products=products,
                qa_list=qa_list,
                session=session,
            )

        static_sys = _build_static_system_prompt(identity, products)
        dynamic_sys = _build_dynamic_state_prompt(session, executor.by_sku, known_customer_phone)
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": static_sys},
            {"role": "system", "content": dynamic_sys},
        ]

        history = session.get("history") or []
        recent_history = history[-HISTORY_WINDOW_MESSAGES:]
        for h in recent_history:
            role = h.get("role")
            content = str(h.get("content") or "").strip()
            if role in ("user", "assistant") and content:
                messages.append({"role": role, "content": content})
        messages.append({"role": "user", "content": raw_text})

        total_budget = max(
            4.0,
            settings.llm_agent_primary_timeout_sec + settings.llm_agent_fallback_timeout_sec,
        )
        deadline = time.perf_counter() + total_budget
        used_fallback_model = False
        tool_calls_log: list[str] = []
        final_reply = ""

        for _round in range(MAX_TOOL_ROUNDS):
            llm_res, is_fb = await self._call_with_failover(
                messages, AGENT_TOOL_SCHEMAS, deadline=deadline
            )
            used_fallback_model = used_fallback_model or is_fb
            if not llm_res.get("ok"):
                if executor.fallback_render:
                    final_reply = executor.fallback_render
                    break
                return _minimal_offline_fallback(
                    raw_text=raw_text,
                    executor=executor,
                    identity=identity,
                    products=products,
                    qa_list=qa_list,
                    session=session,
                )

            tcs = llm_res.get("tool_calls") or []
            if not tcs:
                final_reply = str(llm_res.get("content") or "").strip()
                break

            # Ghi nhận lượt assistant gọi tool đúng chuẩn OpenAI
            messages.append(
                {
                    "role": "assistant",
                    "content": llm_res.get("content") or None,
                    "tool_calls": [
                        {
                            "id": tc["id"],
                            "type": "function",
                            "function": {
                                "name": tc["name"],
                                "arguments": tc["raw_arguments"],
                            },
                        }
                        for tc in tcs
                    ],
                }
            )
            for tc in tcs:
                tool_calls_log.append(tc["name"])
                result = executor.execute(tc["name"], tc["arguments"])
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc["id"],
                        "name": tc["name"],
                        "content": json.dumps(result, ensure_ascii=False),
                    }
                )
        else:
            # Chạm trần MAX_TOOL_ROUNDS mà vẫn chưa có text chốt -> tổng hợp cuối không cho gọi tool
            if (deadline - time.perf_counter()) > 1.0:
                synth_res, is_fb = await self._call_with_failover(
                    messages, None, deadline=deadline, temperature=0.1
                )
                used_fallback_model = used_fallback_model or is_fb
                if synth_res.get("ok") and synth_res.get("content"):
                    final_reply = str(synth_res["content"]).strip()
            if not final_reply:
                final_reply = executor.fallback_render

        if not final_reply:
            if executor.fallback_render:
                final_reply = executor.fallback_render
            else:
                return _minimal_offline_fallback(
                    raw_text=raw_text,
                    executor=executor,
                    identity=identity,
                    products=products,
                    qa_list=qa_list,
                    session=session,
                )

        # Chuẩn hóa plain-text và bỏ ngoặc mã SKU khi khách không hỏi mã
        cleaned_reply = strip_markdown(final_reply)
        cleaned_reply = strip_unsolicited_sku(cleaned_reply, raw_text, "")

        # Gom nguồn sự thật đã xác minh trong lượt + lịch sử báo giá gần nhất của phiên
        prior_assistant_facts = "\n".join(
            str(m.get("content") or "")
            for m in recent_history[-4:]
            if m.get("role") == "assistant"
        )
        allowed_facts = "\n".join(executor.verified_facts + ([prior_assistant_facts] if prior_assistant_facts else []))

        ok_ver, ver_reason = verify_agent_reply(cleaned_reply, allowed_facts, allow_long_summary=True)
        if not ok_ver:
            # 1-shot self-repair trong phần ngân sách thời gian còn lại
            repaired = ""
            if (deadline - time.perf_counter()) > 1.0:
                repair_messages = messages + [
                    {"role": "assistant", "content": final_reply},
                    {
                        "role": "user",
                        "content": (
                            f"[HỆ THỐNG HẬU KIỂM] Câu trả lời vừa rồi vi phạm ({ver_reason}). "
                            "Hãy viết lại ngắn gọn bằng văn bản thuần (không Markdown, không từ 'quy cách'), "
                            "chỉ dùng đúng giá bán và ưu đãi từ kết quả công cụ đã trả về, tuyệt đối không bịa giá/freeship/chữa bệnh."
                        ),
                    },
                ]
                rep_res, is_fb = await self._call_with_failover(
                    repair_messages, None, deadline=deadline, temperature=0.1
                )
                used_fallback_model = used_fallback_model or is_fb
                if rep_res.get("ok") and rep_res.get("content"):
                    cand_rep = strip_unsolicited_sku(strip_markdown(rep_res["content"]), raw_text, "")
                    ok_rep, _ = verify_agent_reply(cand_rep, allowed_facts, allow_long_summary=True)
                    if ok_rep:
                        repaired = cand_rep
            if repaired:
                cleaned_reply = repaired
            elif executor.fallback_render:
                cleaned_reply = strip_markdown(executor.fallback_render)
            else:
                hotline = str(identity.get("hotline") or "0833 83 11 83").strip()
                cleaned_reply = (
                    f"Dạ để đảm bảo thông tin chính xác nhất, anh/chị nhắn rõ tên sản phẩm cần xem "
                    f"hoặc gọi Hotline {hotline} để bên em hỗ trợ ngay nhé!"
                )

        mode_used = "agent_fallback_model" if used_fallback_model else "agent_live"
        intent = executor.last_intent if tool_calls_log else "general_chat"
        matched_level = f"tools:{','.join(dict.fromkeys(tool_calls_log))}" if tool_calls_log else "agent_direct"
        return {
            "reply": cleaned_reply,
            "intent": intent,
            "matched_level": matched_level,
            "mode_used": mode_used,
            "cards": executor.cards,
            "order_saved": executor.order_saved,
            "support_saved": executor.support_saved,
            "tool_calls_log": tool_calls_log,
        }
