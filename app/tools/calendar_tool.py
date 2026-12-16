"""Google Calendar tools: check_available_slots, book_appointment, cancel_or_reschedule."""

from __future__ import annotations

import logging
from datetime import date, datetime, time, timedelta
from typing import Any

import pytz

from app.tools import build_google_service

logger = logging.getLogger(__name__)


def _normalize_phone(phone: str) -> str:
    """Normalize a phone number to digits only for consistent storage and matching."""
    return "".join(ch for ch in str(phone or "") if ch.isdigit())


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


def resolve_branch_config(
    client_config: dict[str, Any], branch: str
) -> tuple[str, dict[str, Any], str | None]:
    """Resolve (calendar_id, working_hours, error) for a branch name."""
    branches = client_config.get("branches") or {}
    default_cal = client_config.get("calendar_id", "primary")
    default_wh = client_config.get("working_hours", {})

    if not branches:
        return default_cal, default_wh, None

    cleaned = branch.strip()
    if not cleaned:
        available = ", ".join(branches.keys())
        return default_cal, default_wh, f"برجاء تحديد الفرع ({available})."

    for name, b_cfg in branches.items():
        if name == cleaned or cleaned in name or name in cleaned:
            return (
                b_cfg.get("calendar_id", default_cal),
                b_cfg.get("working_hours", default_wh),
                None,
            )

    available = ", ".join(branches.keys())
    return default_cal, default_wh, f"الفرع '{branch}' غير موجود. الفروع المتاحة: {available}."


def _resolve_service_duration(client_config: dict[str, Any], service: str) -> int:
    """Return slot duration in minutes for a service, falling back to default."""
    default_minutes = int(client_config.get("slot_duration_minutes", 30))
    services = client_config.get("services") or {}
    cleaned = service.strip()
    if not cleaned or not services:
        return default_minutes

    for name, s_cfg in services.items():
        if name == cleaned or cleaned in name or name in cleaned:
            return int(s_cfg.get("duration_minutes", default_minutes))
    return default_minutes


def _generate_slots(
    client_config: dict[str, Any],
    target_date: date,
    branch: str,
    service: str,
    *,
    now: datetime | None = None,
) -> tuple[list[str], dict[str, Any] | None]:
    """Generate valid HH:MM start slots for a branch, service, and date.

    Returns ``(slots, error_dict)``. Covers working hours, days off, past dates/times,
    and service-duration grid alignment.
    """
    tz = _get_timezone(client_config)
    current = now or datetime.now(tz)

    if target_date < current.date():
        return [], {
            "status": "ok",
            "date": target_date.isoformat(),
            "is_past": True,
            "available_slots": [],
            "message": "التاريخ المطلوب في الماضي.",
        }

    _cal_id, working_hours, branch_err = resolve_branch_config(client_config, branch)
    if branch_err:
        return [], {"status": "error", "error": branch_err}

    days_off = {d.strip().lower() for d in working_hours.get("days_off", [])}
    day_name = target_date.strftime("%A").lower()
    if day_name in days_off:
        return [], {
            "status": "ok",
            "date": target_date.isoformat(),
            "day_name": target_date.strftime("%A"),
            "is_day_off": True,
            "available_slots": [],
            "message": "اليوم إجازة رسمية للفرع.",
        }

    start_t = _parse_hhmm(working_hours.get("start", "12:00"))
    end_t = _parse_hhmm(working_hours.get("end", "22:00"))
    slot_minutes = _resolve_service_duration(client_config, service)

    day_start = tz.localize(datetime.combine(target_date, start_t))
    day_end = tz.localize(datetime.combine(target_date, end_t))
    cutoff = current + timedelta(minutes=15)

    slots: list[str] = []
    cursor = day_start
    delta = timedelta(minutes=slot_minutes)
    while cursor + delta <= day_end:
        if cursor > cutoff:
            slots.append(cursor.strftime("%H:%M"))
        cursor += delta
    return slots, None


def _list_busy_intervals(
    service: Any,
    calendar_id: str,
    day_start: datetime,
    day_end: datetime,
    tz: pytz.BaseTzInfo,
    *,
    ignore_event_id: str = "",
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
        if ignore_event_id and ev.get("id") == ignore_event_id:
            continue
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

    valid_slots, err = _generate_slots(client_config, target_date, branch, service)
    if err is not None:
        return err

    calendar_id, working_hours, _ = resolve_branch_config(client_config, branch)
    slot_minutes = _resolve_service_duration(client_config, service)
    start_t = _parse_hhmm(working_hours.get("start", "12:00"))
    end_t = _parse_hhmm(working_hours.get("end", "22:00"))
    day_start = tz.localize(datetime.combine(target_date, start_t))
    day_end = tz.localize(datetime.combine(target_date, end_t))

    cal = build_google_service("calendar", "v3")
    busy = _list_busy_intervals(cal, calendar_id, day_start, day_end, tz)

    delta = timedelta(minutes=slot_minutes)
    available: list[str] = []
    for hhmm in valid_slots:
        slot_start = tz.localize(datetime.combine(target_date, _parse_hhmm(hhmm)))
        if not _overlaps(slot_start, slot_start + delta, busy):
            available.append(hhmm)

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
    """Create a Google Calendar event after validating rules, cap, and availability."""
    tz = _get_timezone(client_config)
    try:
        target_date = datetime.strptime(date_str.strip(), "%Y-%m-%d").date()
        target_time = _parse_hhmm(time_str)
    except ValueError:
        return {
            "status": "error",
            "error": "Invalid date_str (YYYY-MM-DD) or time_str (HH:MM).",
        }

    valid_slots, err = _generate_slots(client_config, target_date, branch, service)
    if err is not None:
        return err if err.get("status") == "error" else {
            "status": "error",
            "error": err.get("message", "الميعاد المطلوب غير متاح للحجز."),
        }

    normalized_time = target_time.strftime("%H:%M")
    if normalized_time not in valid_slots:
        return {
            "status": "invalid_slot",
            "error": f"الميعاد {normalized_time} غير متاح ضمن مواعيد العمل أو تقسيم المواعيد. المواعيد المتاحة: {', '.join(valid_slots[:6])}",
        }

    calendar_id, _, _ = resolve_branch_config(client_config, branch)
    slot_minutes = _resolve_service_duration(client_config, service)
    slot_start = tz.localize(datetime.combine(target_date, target_time))
    slot_end = slot_start + timedelta(minutes=slot_minutes)

    cal = build_google_service("calendar", "v3")

    max_bookings = int(client_config.get("max_upcoming_bookings_per_phone", 3))
    existing = _find_customer_events(cal, calendar_id, customer_phone, tz)
    if len(existing) >= max_bookings:
        return {
            "status": "limit_reached",
            "error": f"لديك بالفعل {len(existing)} حجوزات قادمة مسجلة (الحد الأقصى {max_bookings}). برجاء إلغاء أو تعديل أحدها أولاً.",
        }

    busy = _list_busy_intervals(cal, calendar_id, slot_start, slot_end, tz)
    if _overlaps(slot_start, slot_end, busy):
        return {
            "status": "conflict",
            "error": f"الميعاد {date_str} {normalized_time} غير متاح حالياً. برجاء اختيار ميعاد آخر.",
        }

    normalized_phone = _normalize_phone(customer_phone)
    description_lines = [
        f"العميل: {customer_name}",
        f"رقم الهاتف: {normalized_phone}",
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
                "customer_phone": normalized_phone,
                "client_slug": client_config.get("client_slug", ""),
                "service": service,
                "branch": branch,
            }
        },
    }

    created = cal.events().insert(calendarId=calendar_id, body=event_body).execute()
    logger.info("Booked calendar event %s for %s", created.get("id"), normalized_phone)

    try:
        from app.tools.sheets_tool import log_lead_or_booking

        log_lead_or_booking(
            customer_name=customer_name,
            customer_phone=normalized_phone,
            intent="booking",
            service=service,
            branch=branch,
            appointment_datetime=f"{date_str} {normalized_time}",
            status="confirmed",
            notes=notes,
            client_config=client_config,
        )
    except Exception as sheet_exc:
        logger.warning("Non-fatal sheet log failure after booking: %s", sheet_exc)

    return {
        "status": "confirmed",
        "event_id": created.get("id", ""),
        "html_link": created.get("htmlLink", ""),
        "customer_name": customer_name,
        "customer_phone": normalized_phone,
        "service": service,
        "branch": branch,
        "date": date_str,
        "time": normalized_time,
        "duration_minutes": slot_minutes,
        "timezone": str(tz),
    }


def _is_owned_by_phone(event: dict[str, Any], normalized_phone: str) -> bool:
    """Verify explicit ownership via private extendedProperties.customer_phone."""
    if not normalized_phone:
        return False
    private_props = event.get("extendedProperties", {}).get("private", {})
    return _normalize_phone(private_props.get("customer_phone", "")) == normalized_phone


def _format_event_summary(event: dict[str, Any], tz: pytz.BaseTzInfo) -> dict[str, str]:
    """Extract service, date, time, and summary for user confirmation."""
    private_props = event.get("extendedProperties", {}).get("private", {})
    service = private_props.get("service") or event.get("summary", "")
    bounds = _parse_event_bounds(event, tz)
    date_str = bounds[0].strftime("%Y-%m-%d") if bounds else ""
    time_str = bounds[0].strftime("%H:%M") if bounds else ""
    return {
        "service": service,
        "date": date_str,
        "time": time_str,
        "summary": event.get("summary", ""),
    }


def _find_customer_events(
    cal: Any,
    calendar_id: str,
    customer_phone: str,
    tz: pytz.BaseTzInfo,
) -> list[dict[str, Any]]:
    """Locate upcoming non-cancelled events owned by the sender's normalized phone."""
    normalized_phone = _normalize_phone(customer_phone)
    if not normalized_phone:
        return []

    now_iso = datetime.now(tz).isoformat()
    resp = (
        cal.events()
        .list(
            calendarId=calendar_id,
            timeMin=now_iso,
            singleEvents=True,
            orderBy="startTime",
            privateExtendedProperty=f"customer_phone={normalized_phone}",
            maxResults=10,
        )
        .execute()
    )
    return [
        ev
        for ev in resp.get("items", [])
        if ev.get("status") != "cancelled" and _is_owned_by_phone(ev, normalized_phone)
    ]


def cancel_or_reschedule(
    action: str,
    customer_phone: str,
    confirm: bool = False,
    branch: str = "",
    new_date_str: str = "",
    new_time_str: str = "",
    reason: str = "",
    *,
    client_config: dict[str, Any],
) -> dict[str, Any]:
    """Cancel or reschedule an upcoming appointment owned by the sender's phone."""
    normalized_action = action.strip().lower()
    if normalized_action not in {"cancel", "reschedule"}:
        return {
            "status": "error",
            "error": "action must be 'cancel' or 'reschedule'.",
        }

    tz = _get_timezone(client_config)
    cal = build_google_service("calendar", "v3")
    calendar_id, _, _ = resolve_branch_config(client_config, branch) if branch else (
        client_config.get("calendar_id", "primary"),
        client_config.get("working_hours", {}),
        None,
    )

    events = _find_customer_events(cal, calendar_id, customer_phone, tz)
    if not events:
        return {
            "status": "not_found",
            "error": "لم يتم العثور على حجز قادم مسجل بهذا الرقم.",
        }

    if len(events) > 1:
        return {
            "status": "multiple_found",
            "events": [_format_event_summary(ev, tz) for ev in events],
            "message": "يوجد أكثر من حجز قادم مسجل بهذا الرقم. برجاء تحديد الميعاد المطلوب.",
        }

    target_event = events[0]
    found_id = target_event["id"]
    private_props = target_event.get("extendedProperties", {}).get("private", {})
    event_branch = branch or private_props.get("branch", "")
    event_service = private_props.get("service", "")

    if normalized_action == "cancel":
        notice_hours = float(client_config.get("cancellation_notice_hours", 3))
        bounds = _parse_event_bounds(target_event, tz)
        if bounds and (bounds[0] - datetime.now(tz)) < timedelta(hours=notice_hours):
            return {
                "status": "policy_blocked",
                "requires_escalation": True,
                **_format_event_summary(target_event, tz),
                "error": f"سياسة العيادة تتطلب الإبلاغ قبل الميعاد بـ {int(notice_hours)} ساعات على الأقل. سيتم تحويلك لفريق العيادة للمساعدة.",
            }

        if not confirm:
            return {
                "status": "needs_confirmation",
                **_format_event_summary(target_event, tz),
            }

        existing_desc = target_event.get("description", "")
        if reason:
            existing_desc = f"{existing_desc}\nسبب الإلغاء: {reason}".strip()

        cal.events().patch(
            calendarId=calendar_id,
            eventId=found_id,
            body={"status": "cancelled", "description": existing_desc},
        ).execute()
        logger.info("Cancelled event %s for %s", found_id, _normalize_phone(customer_phone))
        summary_info = _format_event_summary(target_event, tz)
        try:
            from app.tools.sheets_tool import log_lead_or_booking

            log_lead_or_booking(
                customer_name=summary_info.get("summary", "غير محدد"),
                customer_phone=_normalize_phone(customer_phone),
                intent="cancel",
                service=summary_info.get("service", ""),
                branch=event_branch,
                appointment_datetime=f"{summary_info.get('date', '')} {summary_info.get('time', '')}".strip(),
                status="cancelled",
                notes=reason,
                client_config=client_config,
            )
        except Exception as sheet_exc:
            logger.warning("Non-fatal sheet log failure after cancel: %s", sheet_exc)
        return {
            "status": "cancelled",
            "event_id": found_id,
            **summary_info,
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

    valid_slots, err = _generate_slots(client_config, new_date, event_branch, event_service)
    if err is not None:
        return err if err.get("status") == "error" else {
            "status": "error",
            "error": err.get("message", "الميعاد الجديد غير متاح."),
        }

    normalized_time = new_time.strftime("%H:%M")
    if normalized_time not in valid_slots:
        return {
            "status": "invalid_slot",
            "error": f"الميعاد {normalized_time} غير متاح ضمن مواعيد العمل أو تقسيم المواعيد.",
        }

    slot_minutes = _resolve_service_duration(client_config, event_service)
    new_start = tz.localize(datetime.combine(new_date, new_time))
    new_end = new_start + timedelta(minutes=slot_minutes)

    busy = _list_busy_intervals(
        cal, calendar_id, new_start, new_end, tz, ignore_event_id=found_id
    )
    if _overlaps(new_start, new_end, busy):
        return {
            "status": "conflict",
            "error": f"الميعاد الجديد {new_date_str} {normalized_time} غير متاح حالياً.",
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
    logger.info("Rescheduled event %s to %s %s", found_id, new_date_str, normalized_time)

    try:
        from app.tools.sheets_tool import log_lead_or_booking

        log_lead_or_booking(
            customer_name=updated.get("summary", "غير محدد"),
            customer_phone=_normalize_phone(customer_phone),
            intent="reschedule",
            service=event_service,
            branch=event_branch,
            appointment_datetime=f"{new_date_str} {normalized_time}",
            status="rescheduled",
            notes=reason,
            client_config=client_config,
        )
    except Exception as sheet_exc:
        logger.warning("Non-fatal sheet log failure after reschedule: %s", sheet_exc)

    return {
        "status": "rescheduled",
        "event_id": updated.get("id", found_id),
        "summary": updated.get("summary", ""),
        "new_date": new_date_str,
        "new_time": normalized_time,
        "timezone": str(tz),
    }
