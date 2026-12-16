"""Multimodal Gemini 2.5 Flash agent with RAG context and tool execution."""

from __future__ import annotations

import asyncio
import logging
import os
from collections import defaultdict, deque
from dataclasses import dataclass
from datetime import datetime
from functools import lru_cache
from typing import Any

import pytz
from google import genai
from google.genai import types

from app.rag import format_rag_context, load_client_prompt, query_knowledge_base
from app.state import append_turn_row, get_recent_turns, init_db
from app.tools import execute_tool_call, get_tool_declarations

logger = logging.getLogger(__name__)

MAX_TOOL_ITERATIONS = 6
DEFAULT_MODEL = "gemini-2.5-flash"
FALLBACK_ERROR_REPLY = (
    "معلش حصلت مشكلة تقنية بسيطة دلوقتي 🙏 ممكن تبعت رسالتك تاني بعد لحظات، "
    "أو فريقنا هيتواصل معاك في أقرب وقت."
)


@dataclass(slots=True)
class InboundAttachment:
    """Binary media item downloaded from WhatsApp (e.g. .ogg voice note or image)."""

    data: bytes
    mime_type: str
    caption: str = ""


class _SafeFormatDict(dict):
    """Leave unknown template placeholders intact instead of raising KeyError."""

    def __missing__(self, key: str) -> str:
        return "{" + key + "}"


class ConversationStore:
    """SQLite-backed sliding-window conversation history per (client_slug, customer_phone)."""

    def __init__(self, max_turns: int | None = None) -> None:
        self._max_turns = max_turns or int(os.getenv("MAX_HISTORY_TURNS", "12"))
        init_db()

    def get_history(self, client_slug: str, customer_phone: str) -> list[types.Content]:
        rows = get_recent_turns(client_slug, customer_phone, limit=self._max_turns * 2)
        return [
            types.Content(role=role, parts=[types.Part.from_text(text=text)])
            for role, text in rows
        ]

    def append_turn(
        self,
        client_slug: str,
        customer_phone: str,
        user_summary: str,
        model_reply: str,
        system_notes: list[str] | None = None,
    ) -> None:
        if user_summary.strip():
            append_turn_row(client_slug, customer_phone, "user", user_summary)
        for note in system_notes or []:
            if note.strip():
                append_turn_row(client_slug, customer_phone, "user", note)
        if model_reply.strip():
            append_turn_row(client_slug, customer_phone, "model", model_reply)


_conversation_store = ConversationStore()


def _format_tool_system_note(tool_name: str, result: dict[str, Any]) -> str:
    """Build a short [system] history line after booking/cancel/reschedule."""
    status = result.get("status", "")
    if tool_name == "book_appointment" and status == "confirmed":
        return (
            f"[system] booked {result.get('date', '')} {result.get('time', '')} "
            f"{result.get('service', '')} ({result.get('branch', '')})".strip()
        )
    if tool_name == "cancel_or_reschedule" and status == "cancelled":
        return (
            f"[system] cancelled {result.get('date', '')} {result.get('time', '')} "
            f"{result.get('service', '')}".strip()
        )
    if tool_name == "cancel_or_reschedule" and status == "rescheduled":
        return (
            f"[system] rescheduled to {result.get('new_date', '')} "
            f"{result.get('new_time', '')}".strip()
        )
    return ""


@lru_cache(maxsize=1)
def _get_genai_client() -> genai.Client:
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is not set in environment.")
    return genai.Client(api_key=api_key)


def _sanitize_profile_name(name: str) -> str:
    """Strip newlines/control chars and cap profile name length to 40 chars."""
    cleaned = " ".join(ch for ch in str(name or "").splitlines()).strip()
    cleaned = "".join(ch for ch in cleaned if ch.isprintable())
    return cleaned[:40] if cleaned else "غير معروف"


def _render_system_prompt(
    client_config: dict[str, Any],
    rag_context: str,
    customer_phone: str,
    customer_name: str,
) -> str:
    """Render the client's prompt.md template with live time, metadata, and RAG context."""
    client_slug = client_config["client_slug"]
    template = load_client_prompt(client_slug)

    tz_name = client_config.get("timezone", "Africa/Cairo")
    tz = pytz.timezone(tz_name)
    now_str = datetime.now(tz).strftime("%Y-%m-%d %H:%M (%A)")

    working_hours = client_config.get("working_hours", {})
    days_off = ", ".join(working_hours.get("days_off", [])) or "لا يوجد"

    rendered = template.format_map(
        _SafeFormatDict(
            business_name=client_config.get("business_name", client_slug),
            business_phone=client_config.get(
                "business_phone", client_config.get("staff_whatsapp", "")
            ),
            timezone=tz_name,
            current_datetime=now_str,
            working_hours_start=working_hours.get("start", "12:00"),
            working_hours_end=working_hours.get("end", "22:00"),
            days_off=days_off,
        )
    )

    customer_label = _sanitize_profile_name(customer_name)
    return (
        f"{rendered.strip()}\n\n"
        f"### بيانات العميل الحالي:\n"
        f"- اسم العميل (من واتساب): {customer_label}\n"
        f"- رقم الهاتف: {customer_phone}\n\n"
        f"### [KNOWLEDGE BASE]:\n{rag_context}"
    )


def _build_user_content(
    texts: list[str],
    attachments: list[InboundAttachment],
) -> tuple[types.Content, str]:
    """Assemble multimodal Content parts and a compact text summary for history."""
    parts: list[types.Part] = []
    summary_bits: list[str] = []

    combined_text = "\n".join(t.strip() for t in texts if t.strip())
    if combined_text:
        parts.append(types.Part.from_text(text=combined_text))
        summary_bits.append(combined_text)

    for att in attachments:
        parts.append(types.Part.from_bytes(data=att.data, mime_type=att.mime_type))
        if att.caption.strip():
            parts.append(types.Part.from_text(text=att.caption.strip()))
            summary_bits.append(att.caption.strip())
        summary_bits.append(f"[مرفق: {att.mime_type}]")

    if not parts:
        parts.append(types.Part.from_text(text="مرحباً"))
        summary_bits.append("مرحباً")

    return types.Content(role="user", parts=parts), " ".join(summary_bits)


def _extract_reply_text(response: types.GenerateContentResponse) -> str:
    """Safely extract text segments from a Gemini response."""
    if response.text:
        return response.text.strip()
    if not response.candidates:
        return ""
    content = response.candidates[0].content
    if not content or not content.parts:
        return ""
    texts = [p.text for p in content.parts if getattr(p, "text", None)]
    return "\n".join(texts).strip()


async def run_agent_turn(
    *,
    client_config: dict[str, Any],
    customer_phone: str,
    customer_name: str = "",
    texts: list[str] | None = None,
    attachments: list[InboundAttachment] | None = None,
) -> str:
    """Execute one conversational turn with RAG lookup and Gemini tool calling."""
    text_list = texts or []
    attachment_list = attachments or []
    client_slug = client_config["client_slug"]
    rag_query = " ".join(
        [t for t in text_list if t.strip()]
        + [a.caption for a in attachment_list if a.caption.strip()]
    ).strip()

    rag_hits: list[dict[str, Any]] = []
    if rag_query:
        try:
            top_k = int(client_config.get("rag_top_k", 4))
            rag_hits = await asyncio.to_thread(
                query_knowledge_base, client_slug, rag_query, top_k=top_k
            )
        except Exception as exc:
            logger.warning("RAG lookup failed for '%s': %s", client_slug, exc)

    rag_context = (
        format_rag_context(rag_hits)
        if rag_query
        else "العميل أرسل رسالة صوتية أو مرفق بدون نص؛ استخدم أداة search_knowledge_base لو احتجت معلومات من قاعدة المعرفة."
    )

    system_instruction = _render_system_prompt(
        client_config=client_config,
        rag_context=rag_context,
        customer_phone=customer_phone,
        customer_name=customer_name,
    )

    user_content, user_summary = _build_user_content(text_list, attachment_list)
    history = _conversation_store.get_history(client_slug, customer_phone)
    contents: list[types.Content] = [*history, user_content]

    model_name = os.getenv("GEMINI_MODEL", DEFAULT_MODEL).strip() or DEFAULT_MODEL
    genai_client = _get_genai_client()
    config = types.GenerateContentConfig(
        system_instruction=system_instruction,
        tools=get_tool_declarations(),
        temperature=0.3,
    )

    final_reply = ""
    system_notes: list[str] = []
    try:
        for iteration in range(MAX_TOOL_ITERATIONS):
            response = await genai_client.aio.models.generate_content(
                model=model_name,
                contents=contents,
                config=config,
            )

            function_calls = response.function_calls or []
            if not function_calls:
                final_reply = _extract_reply_text(response)
                break

            if response.candidates and response.candidates[0].content:
                contents.append(response.candidates[0].content)

            logger.info(
                "[%s] Iteration %d executing %d tool call(s): %s",
                client_slug,
                iteration + 1,
                len(function_calls),
                [fc.name for fc in function_calls],
            )

            results = []
            for fc in function_calls:
                res = await execute_tool_call(
                    fc.name or "",
                    dict(fc.args or {}),
                    client_config=client_config,
                    customer_phone=customer_phone,
                )
                results.append(res)
                note = _format_tool_system_note(fc.name or "", res)
                if note:
                    system_notes.append(note)

            tool_parts = [
                types.Part.from_function_response(
                    name=fc.name or "unknown",
                    response={"result": res},
                )
                for fc, res in zip(function_calls, results)
            ]
            contents.append(types.Content(role="user", parts=tool_parts))

        if not final_reply:
            final_reply = FALLBACK_ERROR_REPLY

    except Exception as exc:
        logger.exception("Gemini agent failed for %s: %s", customer_phone, exc)
        final_reply = FALLBACK_ERROR_REPLY

    _conversation_store.append_turn(
        client_slug=client_slug,
        customer_phone=customer_phone,
        user_summary=user_summary,
        model_reply="" if final_reply == FALLBACK_ERROR_REPLY else final_reply,
        system_notes=system_notes,
    )
    return final_reply
