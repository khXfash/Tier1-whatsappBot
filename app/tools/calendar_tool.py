"""Google Calendar tools: check_available_slots, book_appointment, cancel_or_reschedule."""

from __future__ import annotations

import logging
from datetime import datetime, time, timedelta
from typing import Any

import pytz

from app.tools import build_google_service

logger = logging.getLogger(__name__)


def _get_timezone(client_config: dict[str, Any]) -> pytz.BaseTzInfo:
    tz_name = client_config.get("timezone", "Africa/Cairo")
    return pytz.timezone(tz_name)


def _parse_hhmm(value: str) -> time:
    hour_str, minute_str = value.strip().split(":", 1)
    return time(int(hour_str), int(minute_str))


def _parse_iso_datetime(value: str, tz: pytz.BaseTzInfo) -> datetime:
    """Parse an ISO-8601 timestamp (including trailing 'Z' on Python <3.11)."""
    normalized = value.strip()
    if normalized.endswith("Z"):
        normalized = normalized[:-1] + "+00:00"
    dt = datetime.fromisoformat(normalized)
    if dt.tzinfo is None:
        return tz.localize(dt)
    return dt.astimezone(tz)


def _parse_event_bounds(
    event: dict[str, Any], tz: pytz.BaseTzInfo
) -> tuple[datetime, datetime] | None:
    """Parse Google Calendar event start/end into timezone-aware datetimes."""
    start_raw = event.get("start", {})
    end_raw = event.get("end", {})

    if "dateTime" in start_raw and "dateTime" in end_raw:
        return (
            _parse_iso_datetime(start_raw["dateTime"], tz),
            _parse_iso_datetime(end_raw["dateTime"], tz),
        )

    if "date" in start_raw and "date" in end_raw:
        start_d = datetime.strptime(start_raw["date"], "%Y-%m-%d").date()
        end_d = datetime.strptime(end_raw["date"], "%Y-%m-%d").date()
        return (
            tz.localize(datetime.combine(start_d, time.min)),
            tz.localize(datetime.combine(end_d, time.min)),
        )
    return None


def _list_busy_intervals(
    service: Any,
    calendar_id: str,
    day_start: datetime,
    day_end: datetime,
    tz: pytz.BaseTzInfo,
) -> list[tuple[datetime, datetime]]:
    """Fetch confirmed events within [day_start, day_end] as busy intervals."""
    resp = (
        service.events()
        .list(
            calendarId=calendar_id,
            timeMin=day_start.isoformat(),
            timeMax=day_end.isoformat(),
            singleEvents=True,
            orderBy="startTime",
        )
        .execute()
    )
    busy: list[tuple[datetime, datetime]] = []
    for ev in resp.get("items", []):
        if ev.get("status") == "cancelled":
            continue
        if ev.get("transparency") == "transparent":
            continue
        bounds = _parse_event_bounds(ev, tz)
        if bounds:
            busy.append(bounds)
    return busy


def _overlaps(
    slot_start: datetime,
    slot_end: datetime,
    busy: list[tuple[datetime, datetime]],
) -> bool:
    return any(slot_start < b_end and slot_end > b_start for b_start, b_end in busy)


def check_available_slots(
    date_str: str,
    branch: str = "",
    service: str = "",
    *,
    client_config: dict[str, Any],
) -> dict[str, Any]:
    """Return available booking slots for ``date_str`` (YYYY-MM-DD)."""
    tz = _get_timezone(client_config)
    try:
        target_date = datetime.strptime(date_str.strip(), "%Y-%m-%d").date()
    except ValueError:
        return {
            "status": "error",
            "error": f"Invalid date format '{date_str}'. Use YYYY-MM-DD.",
        }

    now = datetime.now(tz)
    if target_date < now.date():
        return {
            "status": "ok",
            "date": date_str,
            "is_past": True,
            "available_slots": [],
            "message": "التاريخ المطلوب في الماضي.",
        }

    working_hours = client_config.get("working_hours", {})
    days_off = {d.strip().lower() for d in working_hours.get("days_off", [])}
    day_name = target_date.strftime("%A").lower()
    if day_name in days_off:
        return {
            "status": "ok",
            "date": date_str,
            "day_name": target_date.strftime("%A"),
            "is_day_off": True,
            "available_slots": [],
            "message": "اليوم إجازة رسمية للعيادة.",
        }

    start_t = _parse_hhmm(working_hours.get("start", "12:00"))
    end_t = _parse_hhmm(working_hours.get("end", "22:00"))
    slot_minutes = int(client_config.get("slot_duration_minutes", 30))

    day_start = tz.localize(datetime.combine(target_date, start_t))
    day_end = tz.localize(datetime.combine(target_date, end_t))

    cal = build_google_service("calendar", "v3")
    calendar_id = client_config.get("calendar_id", "primary")
    busy = _list_busy_intervals(cal, calendar_id, day_start, day_end, tz)

    available: list[str] = []
    cursor = day_start
    delta = timedelta(minutes=slot_minutes)
    while cursor + delta <= day_end:
        slot_end = cursor + delta
        if cursor > now + timedelta(minutes=15) and not _overlaps(cursor, slot_end, busy):
            available.append(cursor.strftime("%H:%M"))
        cursor += delta

    return {
        "status": "ok",
        "date": date_str,
        "branch": branch,
        "service": service,
        "timezone": str(tz),
        "slot_duration_minutes": slot_minutes,
        "is_day_off": False,
        "available_slots": available,
    }


def book_appointment(
    customer_name: str,
    customer_phone: str,
    service: str,
    date_str: str,
    time_str: str,
    branch: str = "",
    notes: str = "",
    *,
    client_config: dict[str, Any],
) -> dict[str, Any]:
    """Create a Google Calendar event if the requested slot is free."""
    tz = _get_timezone(client_config)
    try:
        target_date = datetime.strptime(date_str.strip(), "%Y-%m-%d").date()
        target_time = _parse_hhmm(time_str)
    except ValueError:
        return {
            "status": "error",
            "error": "Invalid date_str (YYYY-MM-DD) or time_str (HH:MM).",
        }

    slot_minutes = int(client_config.get("slot_duration_minutes", 30))
    slot_start = tz.localize(datetime.combine(target_date, target_time))
    slot_end = slot_start + timedelta(minutes=slot_minutes)

    if slot_start <= datetime.now(tz):
        return {
            "status": "error",
            "error": "Cannot book an appointment in the past.",
        }

    cal = build_google_service("calendar", "v3")
    calendar_id = client_config.get("calendar_id", "primary")
    busy = _list_busy_intervals(cal, calendar_id, slot_start, slot_end, tz)
    if _overlaps(slot_start, slot_end, busy):
        return {
            "status": "conflict",
            "error": f"الميعاد {date_str} {time_str} غير متاح حالياً. برجاء اختيار ميعاد آخر.",
        }

    description_lines = [
        f"العميل: {customer_name}",
        f"رقم الهاتف: {customer_phone}",
        f"الخدمة: {service}",
    ]
    if branch:
        description_lines.append(f"الفرع: {branch}")
    if notes:
        description_lines.append(f"ملاحظات: {notes}")

    event_body = {
        "summary": f"{service} - {customer_name}".strip(" -"),
        "location": branch,
        "description": "\n".join(description_lines),
        "start": {"dateTime": slot_start.isoformat(), "timeZone": str(tz)},
        "end": {"dateTime": slot_end.isoformat(), "timeZone": str(tz)},
        "extendedProperties": {
            "private": {
                "customer_phone": customer_phone,
                "client_slug": client_config.get("client_slug", ""),
                "service": service,
                "branch": branch,
            }
        },
    }

    created = cal.events().insert(calendarId=calendar_id, body=event_body).execute()
    logger.info("Booked calendar event %s for %s", created.get("id"), customer_phone)

    return {
        "status": "confirmed",
        "event_id": created.get("id", ""),
        "html_link": created.get("htmlLink", ""),
        "customer_name": customer_name,
        "customer_phone": customer_phone,
        "service": service,
        "branch": branch,
        "date": date_str,
        "time": time_str,
        "timezone": str(tz),
    }


def _find_customer_event(
    cal: Any,
    calendar_id: str,
    customer_phone: str,
    tz: pytz.BaseTzInfo,
) -> dict[str, Any] | None:
    """Locate the nearest upcoming event matching the customer's phone."""
    now_iso = datetime.now(tz).isoformat()
    resp = (
        cal.events()
        .list(
            calendarId=calendar_id,
            timeMin=now_iso,
            singleEvents=True,
            orderBy="startTime",
            privateExtendedProperty=f"customer_phone={customer_phone}",
            maxResults=5,
        )
        .execute()
    )
    items = [ev for ev in resp.get("items", []) if ev.get("status") != "cancelled"]
    if items:
        return items[0]

    # Fallback text search if event was created manually without extendedProperties
    fallback = (
        cal.events()
        .list(
            calendarId=calendar_id,
            timeMin=now_iso,
            singleEvents=True,
            orderBy="startTime",
            q=customer_phone,
            maxResults=5,
        )
        .execute()
    )
    fallback_items = [
        ev for ev in fallback.get("items", []) if ev.get("status") != "cancelled"
    ]
    return fallback_items[0] if fallback_items else None


def cancel_or_reschedule(
    action: str,
    customer_phone: str,
    event_id: str = "",
    new_date_str: str = "",
    new_time_str: str = "",
    reason: str = "",
    *,
    client_config: dict[str, Any],
) -> dict[str, Any]:
    """Cancel or reschedule an upcoming appointment on Google Calendar."""
    normalized_action = action.strip().lower()
    if normalized_action not in {"cancel", "reschedule"}:
        return {
            "status": "error",
            "error": "action must be 'cancel' or 'reschedule'.",
        }

    tz = _get_timezone(client_config)
    cal = build_google_service("calendar", "v3")
    calendar_id = client_config.get("calendar_id", "primary")

    target_event: dict[str, Any] | None = None
    if event_id.strip():
        target_event = (
            cal.events().get(calendarId=calendar_id, eventId=event_id.strip()).execute()
        )
    else:
        target_event = _find_customer_event(cal, calendar_id, customer_phone, tz)

    if not target_event:
        return {
            "status": "not_found",
            "error": "لم يتم العثور على حجز قادم مسجل بهذا الرقم.",
        }

    found_id = target_event["id"]

    if normalized_action == "cancel":
        cal.events().delete(calendarId=calendar_id, eventId=found_id).execute()
        logger.info("Cancelled event %s for %s", found_id, customer_phone)
        return {
            "status": "cancelled",
            "event_id": found_id,
            "summary": target_event.get("summary", ""),
            "reason": reason,
        }

    if not new_date_str or not new_time_str:
        return {
            "status": "error",
            "error": "new_date_str and new_time_str are required for reschedule.",
        }

    try:
        new_date = datetime.strptime(new_date_str.strip(), "%Y-%m-%d").date()
        new_time = _parse_hhmm(new_time_str)
    except ValueError:
        return {
            "status": "error",
            "error": "Invalid new_date_str (YYYY-MM-DD) or new_time_str (HH:MM).",
        }

    slot_minutes = int(client_config.get("slot_duration_minutes", 30))
    new_start = tz.localize(datetime.combine(new_date, new_time))
    new_end = new_start + timedelta(minutes=slot_minutes)

    busy = _list_busy_intervals(cal, calendar_id, new_start, new_end, tz)
    if _overlaps(new_start, new_end, busy):
        return {
            "status": "conflict",
            "error": f"الميعاد الجديد {new_date_str} {new_time_str} غير متاح حالياً.",
        }

    existing_desc = target_event.get("description", "")
    if reason:
        existing_desc = f"{existing_desc}\nسبب التعديل: {reason}".strip()

    updated = (
        cal.events()
        .patch(
            calendarId=calendar_id,
            eventId=found_id,
            body={
                "start": {"dateTime": new_start.isoformat(), "timeZone": str(tz)},
                "end": {"dateTime": new_end.isoformat(), "timeZone": str(tz)},
                "description": existing_desc,
            },
        )
        .execute()
    )
    logger.info("Rescheduled event %s to %s %s", found_id, new_date_str, new_time_str)

    return {
        "status": "rescheduled",
        "event_id": updated.get("id", found_id),
        "summary": updated.get("summary", ""),
        "new_date": new_date_str,
        "new_time": new_time_str,
        "timezone": str(tz),
    }
