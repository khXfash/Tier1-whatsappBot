"""Human handoff tool: escalate_to_human via WhatsApp alert to staff."""

from __future__ import annotations

import logging
from typing import Any

from app.media import send_whatsapp_text

logger = logging.getLogger(__name__)


async def escalate_to_human(
    customer_phone: str,
    reason: str,
    summary: str,
    customer_name: str = "",
    urgency: str = "normal",
    *,
    client_config: dict[str, Any],
) -> dict[str, Any]:
    """Send an immediate WhatsApp summary message to the client's staff/manager."""
    staff_whatsapp = str(client_config.get("staff_whatsapp", "")).strip()
    phone_number_id = str(client_config.get("phone_number_id", "")).strip()

    if not staff_whatsapp or not phone_number_id:
        return {
            "status": "error",
            "error": "staff_whatsapp or phone_number_id is missing in client config.",
        }

    business_name = client_config.get("business_name", client_config.get("client_slug", ""))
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

    await send_whatsapp_text(
        phone_number_id=phone_number_id,
        to=staff_whatsapp,
        text=alert_text,
    )
    logger.info(
        "Escalated customer %s to staff %s (reason=%s)",
        customer_phone,
        staff_whatsapp,
        reason,
    )

    return {
        "status": "escalated",
        "notified_staff": staff_whatsapp,
        "urgency": urgency,
        "reason": reason,
    }
