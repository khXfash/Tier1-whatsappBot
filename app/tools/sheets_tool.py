"""Google Sheets CRM logging tool: log_lead_or_booking."""

from __future__ import annotations

import logging
from datetime import datetime
from typing import Any

import pytz

from app.tools import build_google_service

logger = logging.getLogger(__name__)

SHEET_HEADERS = [
    "Timestamp",
    "Client",
    "Customer Name",
    "Phone",
    "Intent",
    "Service",
    "Branch",
    "Appointment",
    "Status",
    "Notes",
]


def _format_range(tab_name: str, cells: str) -> str:
    """Safely quote a sheet tab name for Google Sheets A1 range notation."""
    escaped = tab_name.replace("'", "''")
    return f"'{escaped}'!{cells}"


def _ensure_header_row(sheets_api: Any, sheet_id: str, tab_name: str) -> None:
    """Write the header row if row 1 of the target sheet tab is empty."""
    range_name = _format_range(tab_name, "A1:J1")
    existing = (
        sheets_api.spreadsheets()
        .values()
        .get(spreadsheetId=sheet_id, range=range_name)
        .execute()
    )
    if existing.get("values"):
        return

    sheets_api.spreadsheets().values().update(
        spreadsheetId=sheet_id,
        range=range_name,
        valueInputOption="RAW",
        body={"values": [SHEET_HEADERS]},
    ).execute()


def log_lead_or_booking(
    customer_name: str,
    customer_phone: str,
    intent: str,
    service: str = "",
    branch: str = "",
    appointment_datetime: str = "",
    status: str = "new",
    notes: str = "",
    *,
    client_config: dict[str, Any],
) -> dict[str, Any]:
    """Append a lead or booking row to the client's configured Google Sheet."""
    sheet_id = client_config.get("sheet_id", "").strip()
    if not sheet_id:
        return {"status": "error", "error": "sheet_id is not configured for this client."}

    tab_name = client_config.get("sheet_tab", "Leads_Bookings").strip() or "Leads_Bookings"
    tz = pytz.timezone(client_config.get("timezone", "Africa/Cairo"))
    timestamp = datetime.now(tz).strftime("%Y-%m-%d %H:%M:%S")

    sheets_api = build_google_service("sheets", "v4")
    _ensure_header_row(sheets_api, sheet_id, tab_name)

    row = [
        timestamp,
        client_config.get("client_slug", ""),
        customer_name,
        customer_phone,
        intent,
        service,
        branch,
        appointment_datetime,
        status,
        notes,
    ]

    result = (
        sheets_api.spreadsheets()
        .values()
        .append(
            spreadsheetId=sheet_id,
            range=_format_range(tab_name, "A:J"),
            valueInputOption="USER_ENTERED",
            insertDataOption="INSERT_ROWS",
            body={"values": [row]},
        )
        .execute()
    )
    updated_range = result.get("updates", {}).get("updatedRange", "")
    logger.info("Logged lead/booking to %s (%s)", sheet_id, updated_range)

    return {
        "status": "logged",
        "sheet_id": sheet_id,
        "updated_range": updated_range,
        "timestamp": timestamp,
    }
