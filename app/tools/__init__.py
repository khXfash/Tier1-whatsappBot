"""Tool declarations, Google Workspace auth helper, and async tool dispatcher."""

from __future__ import annotations

import asyncio
import logging
import os
from functools import lru_cache
from pathlib import Path
from typing import Any

from google.genai import types
from google.oauth2 import service_account
from googleapiclient.discovery import Resource, build

logger = logging.getLogger(__name__)

GOOGLE_SCOPES = [
    "https://www.googleapis.com/auth/calendar",
    "https://www.googleapis.com/auth/spreadsheets",
]


@lru_cache(maxsize=1)
def get_google_credentials() -> service_account.Credentials:
    """Load Google Service Account credentials from GOOGLE_SERVICE_ACCOUNT_FILE."""
    cred_path = os.getenv("GOOGLE_SERVICE_ACCOUNT_FILE", "").strip()
    if not cred_path:
        raise RuntimeError("GOOGLE_SERVICE_ACCOUNT_FILE is not set in environment.")
    resolved = Path(cred_path).expanduser().resolve()
    if not resolved.exists():
        raise FileNotFoundError(f"Google service account file not found: {resolved}")
    return service_account.Credentials.from_service_account_file(
        str(resolved), scopes=GOOGLE_SCOPES
    )


def build_google_service(api_name: str, version: str) -> Resource:
    """Build an authenticated Google API client resource."""
    creds = get_google_credentials()
    return build(api_name, version, credentials=creds, cache_discovery=False)


def get_tool_declarations() -> list[types.Tool]:
    """Return Gemini function declarations for Calendar, Sheets, and Escalation."""
    declarations = [
        types.FunctionDeclaration(
            name="check_available_slots",
            description=(
                "Check available appointment time slots on Google Calendar for a given date "
                "within the clinic/business working hours."
            ),
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "date_str": types.Schema(
                        type=types.Type.STRING,
                        description="Target date in YYYY-MM-DD format (e.g., 2026-12-10).",
                    ),
                    "branch": types.Schema(
                        type=types.Type.STRING,
                        description="Optional branch name requested by the customer.",
                    ),
                    "service": types.Schema(
                        type=types.Type.STRING,
                        description="Service name requested by the customer.",
                    ),
                },
                required=["date_str", "branch", "service"],
            ),
        ),
        types.FunctionDeclaration(
            name="book_appointment",
            description=(
                "Book a confirmed appointment on Google Calendar after verifying slot availability "
                "and collecting customer name, service, date, and time."
            ),
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "customer_name": types.Schema(
                        type=types.Type.STRING,
                        description="Customer's full name.",
                    ),
                    "service": types.Schema(
                        type=types.Type.STRING,
                        description="Requested service or specialty.",
                    ),
                    "date_str": types.Schema(
                        type=types.Type.STRING,
                        description="Appointment date in YYYY-MM-DD format.",
                    ),
                    "time_str": types.Schema(
                        type=types.Type.STRING,
                        description="Appointment start time in 24-hour HH:MM format (e.g., 14:30).",
                    ),
                    "branch": types.Schema(
                        type=types.Type.STRING,
                        description="Selected branch name.",
                    ),
                    "notes": types.Schema(
                        type=types.Type.STRING,
                        description="Any additional booking notes.",
                    ),
                },
                required=["customer_name", "service", "branch", "date_str", "time_str"],
            ),
        ),
        types.FunctionDeclaration(
            name="cancel_or_reschedule",
            description=(
                "Cancel an existing appointment or reschedule it to a new date and time "
                "on Google Calendar."
            ),
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "action": types.Schema(
                        type=types.Type.STRING,
                        description="Either 'cancel' or 'reschedule'.",
                    ),
                    "confirm": types.Schema(
                        type=types.Type.BOOLEAN,
                        description="For 'cancel': set true only after the customer explicitly confirms cancelling the specific appointment.",
                    ),
                    "branch": types.Schema(
                        type=types.Type.STRING,
                        description="Optional branch name if known.",
                    ),
                    "new_date_str": types.Schema(
                        type=types.Type.STRING,
                        description="New date in YYYY-MM-DD format (required for reschedule).",
                    ),
                    "new_time_str": types.Schema(
                        type=types.Type.STRING,
                        description="New time in 24-hour HH:MM format (required for reschedule).",
                    ),
                    "reason": types.Schema(
                        type=types.Type.STRING,
                        description="Optional reason for cancellation or reschedule.",
                    ),
                },
                required=["action"],
            ),
        ),
        types.FunctionDeclaration(
            name="log_lead_or_booking",
            description=(
                "Log a customer lead or general inquiry into the client's Google Sheet "
                "for CRM tracking (bookings, cancellations, and escalations are logged automatically)."
            ),
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "customer_name": types.Schema(
                        type=types.Type.STRING,
                        description="Customer name (or 'غير محدد' if unknown).",
                    ),
                    "intent": types.Schema(
                        type=types.Type.STRING,
                        description="Lead intent, e.g. 'booking', 'inquiry', 'reschedule', 'cancel', 'complaint'.",
                    ),
                    "service": types.Schema(
                        type=types.Type.STRING,
                        description="Service of interest.",
                    ),
                    "branch": types.Schema(
                        type=types.Type.STRING,
                        description="Branch of interest.",
                    ),
                    "appointment_datetime": types.Schema(
                        type=types.Type.STRING,
                        description="Appointment date/time string if applicable.",
                    ),
                    "status": types.Schema(
                        type=types.Type.STRING,
                        description="Record status, e.g. 'confirmed', 'lead', 'cancelled', 'escalated'.",
                    ),
                    "notes": types.Schema(
                        type=types.Type.STRING,
                        description="Summary or additional notes.",
                    ),
                },
                required=["customer_name", "intent"],
            ),
        ),
        types.FunctionDeclaration(
            name="escalate_to_human",
            description=(
                "Send an immediate WhatsApp summary notification to human staff/manager when "
                "the customer has a complaint, urgent medical issue, special request, or asks "
                "for information outside the knowledge base."
            ),
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "reason": types.Schema(
                        type=types.Type.STRING,
                        description="Short reason for escalation.",
                    ),
                    "summary": types.Schema(
                        type=types.Type.STRING,
                        description="Concise summary of the customer's request and context.",
                    ),
                    "customer_name": types.Schema(
                        type=types.Type.STRING,
                        description="Customer name if provided.",
                    ),
                    "urgency": types.Schema(
                        type=types.Type.STRING,
                        description="Urgency level: 'low', 'normal', or 'high'.",
                    ),
                },
                required=["reason", "summary"],
            ),
        ),
        types.FunctionDeclaration(
            name="search_knowledge_base",
            description=(
                "Search the client's knowledge base (services, prices, branches, FAQs, policies) "
                "for accurate answers—especially useful after listening to a voice note."
            ),
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "query": types.Schema(
                        type=types.Type.STRING,
                        description="Search query in Arabic or English.",
                    ),
                },
                required=["query"],
            ),
        ),
    ]
    return [types.Tool(function_declarations=declarations)]


_calendar_locks: dict[str, asyncio.Lock] = {}


def _get_calendar_lock(calendar_id: str) -> asyncio.Lock:
    """Return a per-calendar asyncio.Lock to serialize booking/reschedule in-process."""
    lock = _calendar_locks.get(calendar_id)
    if lock is None:
        lock = asyncio.Lock()
        _calendar_locks[calendar_id] = lock
    return lock


async def execute_tool_call(
    name: str,
    args: dict[str, Any],
    *,
    client_config: dict[str, Any],
    customer_phone: str,
) -> dict[str, Any]:
    """Execute a tool call by name and return a JSON-serializable result dict."""
    from app.tools.calendar_tool import (
        book_appointment,
        cancel_or_reschedule,
        check_available_slots,
    )
    from app.tools.escalate_tool import escalate_to_human
    from app.tools.sheets_tool import log_lead_or_booking

    clean_args = dict(args or {})

    try:
        if name == "check_available_slots":
            return await asyncio.to_thread(
                check_available_slots,
                date_str=clean_args.get("date_str", ""),
                branch=clean_args.get("branch", ""),
                service=clean_args.get("service", ""),
                client_config=client_config,
            )

        if name == "book_appointment":
            from app.tools.calendar_tool import resolve_branch_config

            cal_id, _, _ = resolve_branch_config(client_config, clean_args.get("branch", ""))
            async with _get_calendar_lock(cal_id):
                return await asyncio.to_thread(
                    book_appointment,
                    customer_name=clean_args.get("customer_name", "عميل واتساب"),
                    customer_phone=customer_phone,
                    service=clean_args.get("service", ""),
                    date_str=clean_args.get("date_str", ""),
                    time_str=clean_args.get("time_str", ""),
                    branch=clean_args.get("branch", ""),
                    notes=clean_args.get("notes", ""),
                    client_config=client_config,
                )

        if name == "cancel_or_reschedule":
            from app.tools.calendar_tool import resolve_branch_config

            cal_id, _, _ = resolve_branch_config(client_config, clean_args.get("branch", ""))
            async with _get_calendar_lock(cal_id):
                return await asyncio.to_thread(
                    cancel_or_reschedule,
                    action=clean_args.get("action", ""),
                    customer_phone=customer_phone,
                    confirm=bool(clean_args.get("confirm", False)),
                    branch=clean_args.get("branch", ""),
                    new_date_str=clean_args.get("new_date_str", ""),
                    new_time_str=clean_args.get("new_time_str", ""),
                    reason=clean_args.get("reason", ""),
                    client_config=client_config,
                )

        if name == "log_lead_or_booking":
            return await asyncio.to_thread(
                log_lead_or_booking,
                customer_name=clean_args.get("customer_name", "غير محدد"),
                customer_phone=customer_phone,
                intent=clean_args.get("intent", "inquiry"),
                service=clean_args.get("service", ""),
                branch=clean_args.get("branch", ""),
                appointment_datetime=clean_args.get("appointment_datetime", ""),
                status=clean_args.get("status", "new"),
                notes=clean_args.get("notes", ""),
                client_config=client_config,
            )

        if name == "escalate_to_human":
            return await escalate_to_human(
                customer_phone=customer_phone,
                reason=clean_args.get("reason", "طلب مساعدة بشرية"),
                summary=clean_args.get("summary", ""),
                customer_name=clean_args.get("customer_name", ""),
                urgency=clean_args.get("urgency", "normal"),
                client_config=client_config,
            )

        if name == "search_knowledge_base":
            from app.rag import format_rag_context, query_knowledge_base

            slug = client_config.get("client_slug", "")
            top_k = int(client_config.get("rag_top_k", 4))
            hits = await asyncio.to_thread(
                query_knowledge_base,
                slug,
                clean_args.get("query", ""),
                top_k=top_k,
            )
            return {
                "status": "ok",
                "results_count": len(hits),
                "context": format_rag_context(hits),
            }

        return {"status": "error", "error": f"Unknown tool: {name}"}

    except Exception as exc:
        logger.exception("Tool '%s' failed: %s", name, exc)
        return {"status": "error", "error": str(exc)}
