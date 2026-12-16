"""Human handoff tool: escalate_to_human via WhatsApp alert to staff."""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Any

import httpx

from app.media import (
    resolve_client_access_token,
    send_whatsapp_template,
    send_whatsapp_text,
)
from app.state import set_handoff
from app.tools.sheets_tool import log_lead_or_booking

logger = logging.getLogger(__name__)


def _is_outside_24h_window(exc: Exception) -> bool:
    """Return True if Meta rejected the free-form message due to the 24h window."""
    if not isinstance(exc, httpx.HTTPStatusError):
        return False
    body = exc.response.text if exc.response is not None else ""
    return "131047" in body or "re-engagement" in body.lower()


async def escalate_to_human(
    customer_phone: str,
    reason: str,
    summary: str,
    customer_name: str = "",
    urgency: str = "normal",
    *,
    client_config: dict[str, Any],
) -> dict[str, Any]:
    """Send a WhatsApp summary to staff; fall back to template if 24h window closed."""
    staff_whatsapp = str(client_config.get("staff_whatsapp", "")).strip()
    phone_number_id = str(client_config.get("phone_number_id", "")).strip()
    client_slug = str(client_config.get("client_slug", "")).strip()

    if not staff_whatsapp or not phone_number_id:
        return {
            "status": "error",
            "error": "staff_whatsapp or phone_number_id is missing in client config.",
        }

    business_name = client_config.get("business_name", client_slug)
    urgency_label = {
        "high": "🔴 عاجل",
        "normal": "🟡 متابعة مطلوبة",
        "low": "🟢 عادي",
    }.get(urgency.lower().strip(), "🟡 متابعة مطلوبة")

    alert_lines = [
        f"🚨 *تحويل لخدمة العملاء — {business_name}*",
        f"*الأولوية:* {urgency_label}",
        f"*رقم العميل:* +{customer_phone.lstrip('+')}",
    ]
    if customer_name:
        alert_lines.append(f"*اسم العميل:* {customer_name}")
    alert_lines.extend(
        [
            f"*سبب التحويل:* {reason}",
            f"*ملخص المحادثة:*\n{summary}",
        ]
    )
    alert_text = "\n".join(alert_lines)

    delivered = False
    last_error = ""

    access_token = resolve_client_access_token(client_config)
    try:
        await send_whatsapp_text(
            phone_number_id=phone_number_id,
            to=staff_whatsapp,
            text=alert_text,
            access_token=access_token,
        )
        delivered = True
    except Exception as exc:
        last_error = str(exc)
        if _is_outside_24h_window(exc):
            template_name = str(client_config.get("escalation_template_name", "")).strip()
            template_lang = str(client_config.get("escalation_template_lang", "ar")).strip() or "ar"
            if template_name:
                # TODO: Create and approve the escalation WhatsApp template in Meta Business Manager.
                try:
                    await send_whatsapp_template(
                        phone_number_id=phone_number_id,
                        to=staff_whatsapp,
                        template_name=template_name,
                        language_code=template_lang,
                        parameters=[
                            customer_name or "عميل واتساب",
                            customer_phone,
                            reason,
                        ],
                        access_token=access_token,
                    )
                    delivered = True
                except Exception as tmpl_exc:
                    last_error = str(tmpl_exc)

    if not delivered:
        logger.error(
            "Failed to escalate customer %s to staff %s: %s",
            customer_phone,
            staff_whatsapp,
            last_error,
        )
        try:
            await asyncio.to_thread(
                log_lead_or_booking,
                customer_name=customer_name or "غير محدد",
                customer_phone=customer_phone,
                intent="escalation",
                status="escalation_failed",
                notes=f"{reason} | {summary}",
                client_config=client_config,
            )
        except Exception as sheet_exc:
            logger.error("Failed logging failed escalation to sheet: %s", sheet_exc)
        return {"status": "error", "error": last_error or "Failed to notify staff."}

    handoff_hours = float(client_config.get("handoff_hours", 12))
    set_handoff(client_slug, customer_phone, time.time() + handoff_hours * 3600)
    try:
        await asyncio.to_thread(
            log_lead_or_booking,
            customer_name=customer_name or "غير محدد",
            customer_phone=customer_phone,
            intent="escalation",
            status="escalated",
            notes=f"{reason} | {summary}",
            client_config=client_config,
        )
    except Exception as sheet_exc:
        logger.warning("Non-fatal sheet log failure after escalation: %s", sheet_exc)
    logger.info(
        "Escalated customer %s to staff %s (handoff %.1fh, reason=%s)",
        customer_phone,
        staff_whatsapp,
        handoff_hours,
        reason,
    )
    return {
        "status": "escalated",
        "notified_staff": staff_whatsapp,
        "urgency": urgency,
        "reason": reason,
    }
