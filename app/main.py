"""FastAPI webhook server with Meta verification, deduplication, debouncing, and background runner."""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import logging
import os
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Any

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import PlainTextResponse

from app.agent import InboundAttachment, run_agent_turn
from app.media import (
    download_whatsapp_media,
    mark_message_as_read,
    resolve_client_access_token,
    send_whatsapp_text,
)
from app.rag import resolve_client_by_phone_number_id
from app.state import init_db, is_handed_off, is_message_seen

load_dotenv()

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

DEBOUNCE_SECONDS = float(os.getenv("DEBOUNCE_SECONDS", "3.0"))
DEDUP_TTL_SECONDS = float(os.getenv("DEDUP_TTL_SECONDS", "600"))
RATE_LIMIT_MAX_MESSAGES = int(os.getenv("RATE_LIMIT_MAX_MESSAGES", "20"))
RATE_LIMIT_WINDOW_SECONDS = float(os.getenv("RATE_LIMIT_WINDOW_SECONDS", "600"))
MAX_TEXT_LENGTH = 2000
SHUTDOWN_TIMEOUT_SECONDS = 30.0


@dataclass(slots=True)
class QueuedMessage:
    """Normalized inbound WhatsApp message awaiting debounce flush."""

    message_id: str
    msg_type: str
    text: str = ""
    media_id: str = ""
    caption: str = ""
    customer_name: str = ""


@dataclass
class DebounceBuffer:
    """Per-conversation buffer and pending timer task."""

    phone_number_id: str
    customer_phone: str
    client_config: dict[str, Any]
    messages: list[QueuedMessage] = field(default_factory=list)
    timer_task: asyncio.Task[None] | None = None


class MessageDeduplicator:
    """SQLite-backed TTL store to ignore duplicate Meta webhook deliveries."""

    def __init__(self, ttl_seconds: float = DEDUP_TTL_SECONDS) -> None:
        self._ttl = ttl_seconds
        init_db()

    def is_duplicate(self, message_id: str) -> bool:
        return is_message_seen(message_id, ttl_seconds=self._ttl)


_deduplicator = MessageDeduplicator()
_debounce_buffers: dict[tuple[str, str], DebounceBuffer] = {}
_conversation_locks: dict[tuple[str, str], asyncio.Lock] = {}
_conversation_lock_refs: dict[tuple[str, str], int] = {}
_rate_limit_windows: dict[tuple[str, str], list[float]] = {}
_background_tasks: set[asyncio.Task[None]] = set()


def _is_rate_limited(phone_number_id: str, customer_phone: str) -> bool:
    """Enforce per-phone rate limit (default 20 messages per 10 minutes)."""
    now = time.monotonic()
    cutoff = now - RATE_LIMIT_WINDOW_SECONDS
    key = (phone_number_id, customer_phone)
    timestamps = [ts for ts in _rate_limit_windows.get(key, []) if ts > cutoff]
    if len(timestamps) >= RATE_LIMIT_MAX_MESSAGES:
        _rate_limit_windows[key] = timestamps
        return True
    timestamps.append(now)
    _rate_limit_windows[key] = timestamps
    return False


REQUIRED_ENV_VARS = (
    "META_APP_SECRET",
    "META_VERIFY_TOKEN",
    "META_ACCESS_TOKEN",
    "GEMINI_API_KEY",
    "GOOGLE_SERVICE_ACCOUNT_FILE",
)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    missing = [name for name in REQUIRED_ENV_VARS if not os.getenv(name, "").strip()]
    if missing:
        raise RuntimeError(
            f"Missing required environment variables: {', '.join(missing)}"
        )
    logger.info(
        "WhatsApp AI Agent starting (debounce=%.1fs, dedup_ttl=%.0fs)",
        DEBOUNCE_SECONDS,
        DEDUP_TTL_SECONDS,
    )
    yield
    for buf in list(_debounce_buffers.values()):
        if buf.timer_task and not buf.timer_task.done():
            buf.timer_task.cancel()
    if _background_tasks:
        logger.info("Waiting for %d in-flight task(s) to finish...", len(_background_tasks))
        try:
            await asyncio.wait_for(
                asyncio.gather(*list(_background_tasks), return_exceptions=True),
                timeout=SHUTDOWN_TIMEOUT_SECONDS,
            )
        except asyncio.TimeoutError:
            logger.warning("Timed out waiting for in-flight tasks during shutdown.")
    logger.info("WhatsApp AI Agent shut down cleanly.")


app = FastAPI(
    title="Egypt WhatsApp AI Agent",
    version="1.0.0",
    lifespan=lifespan,
)


def _verify_meta_signature(raw_body: bytes, signature_header: str | None) -> bool:
    """Verify X-Hub-Signature-256; fail closed if META_APP_SECRET is missing."""
    app_secret = os.getenv("META_APP_SECRET", "").strip()
    if not app_secret:
        logger.error("META_APP_SECRET is not configured; rejecting webhook request.")
        return False
    if not signature_header or not signature_header.startswith("sha256="):
        return False
    expected = hmac.new(
        app_secret.encode("utf-8"),
        msg=raw_body,
        digestmod=hashlib.sha256,
    ).hexdigest()
    provided = signature_header.split("=", 1)[1].strip()
    return hmac.compare_digest(expected, provided)


def _extract_queued_message(msg: dict[str, Any], customer_name: str) -> QueuedMessage | None:
    """Normalize supported Meta WhatsApp Cloud API message types."""
    msg_id = str(msg.get("id", ""))
    msg_type = str(msg.get("type", ""))

    if msg_type == "text":
        body = str(msg.get("text", {}).get("body", ""))[:MAX_TEXT_LENGTH]
        return QueuedMessage(
            message_id=msg_id,
            msg_type="text",
            text=body,
            customer_name=customer_name,
        )

    if msg_type == "button":
        btn = msg.get("button", {})
        body = str(btn.get("text") or btn.get("payload") or "")[:MAX_TEXT_LENGTH]
        if body:
            return QueuedMessage(
                message_id=msg_id,
                msg_type="text",
                text=body,
                customer_name=customer_name,
            )

    if msg_type == "image":
        img = msg.get("image", {})
        return QueuedMessage(
            message_id=msg_id,
            msg_type="image",
            media_id=img.get("id", ""),
            caption=str(img.get("caption", ""))[:MAX_TEXT_LENGTH],
            customer_name=customer_name,
        )

    if msg_type == "interactive":
        interactive = msg.get("interactive", {})
        itype = interactive.get("type")
        reply = interactive.get(itype, {}) if itype else {}
        title = str(reply.get("title") or reply.get("id") or "")[:MAX_TEXT_LENGTH]
        if title:
            return QueuedMessage(
                message_id=msg_id,
                msg_type="text",
                text=title,
                customer_name=customer_name,
            )

    logger.info("Ignoring unsupported WhatsApp message type '%s' (%s)", msg_type, msg_id)
    return None


async def _process_conversation_batch(
    phone_number_id: str,
    customer_phone: str,
    client_config: dict[str, Any],
    batch: list[QueuedMessage],
) -> None:
    """Download media, run the Gemini agent, and send the reply back on WhatsApp."""
    texts: list[str] = []
    attachments: list[InboundAttachment] = []
    customer_name = ""

    access_token = resolve_client_access_token(client_config)
    for item in batch:
        if item.customer_name and not customer_name:
            customer_name = item.customer_name
        if item.text:
            texts.append(item.text)
        if item.media_id:
            try:
                raw_bytes, mime_type = await download_whatsapp_media(
                    item.media_id, access_token=access_token
                )
                attachments.append(
                    InboundAttachment(
                        data=raw_bytes,
                        mime_type=mime_type,
                        caption=item.caption,
                    )
                )
            except Exception as exc:
                logger.exception("Failed downloading media %s: %s", item.media_id, exc)
                texts.append("(تعذر تحميل الصورة المرسلة)")

    if batch:
        await mark_message_as_read(
            phone_number_id, batch[-1].message_id, access_token=access_token
        )

    client_slug = client_config.get("client_slug", "")
    if is_handed_off(client_slug, customer_phone):
        logger.info("[%s] Skipping agent for %s (active handoff)", client_slug, customer_phone)
        return

    reply_text = await run_agent_turn(
        client_config=client_config,
        customer_phone=customer_phone,
        customer_name=customer_name,
        texts=texts,
        attachments=attachments,
    )

    if reply_text:
        logger.info(
            "[%s] Agent reply ready (%d chars) for %s",
            client_config.get("client_slug", ""),
            len(reply_text),
            customer_phone,
        )
        await send_whatsapp_text(
            phone_number_id=phone_number_id,
            to=customer_phone,
            text=reply_text,
            access_token=access_token,
        )


async def _reply_once(
    phone_number_id: str,
    customer_phone: str,
    message_id: str,
    reply: str,
    access_token: str,
) -> None:
    """Mark an inbound message as read and send a single canned reply."""
    await mark_message_as_read(phone_number_id, message_id, access_token=access_token)
    await send_whatsapp_text(
        phone_number_id=phone_number_id,
        to=customer_phone,
        text=reply,
        access_token=access_token,
    )


async def _run_serialized_batch(key: tuple[str, str], buf: DebounceBuffer) -> None:
    """Serialize batch processing per (phone_number_id, customer_phone) and clean up idle locks."""
    lock = _conversation_locks.get(key)
    if lock is None:
        lock = asyncio.Lock()
        _conversation_locks[key] = lock
    _conversation_lock_refs[key] = _conversation_lock_refs.get(key, 0) + 1

    try:
        async with lock:
            await _process_conversation_batch(
                phone_number_id=buf.phone_number_id,
                customer_phone=buf.customer_phone,
                client_config=buf.client_config,
                batch=buf.messages,
            )
    finally:
        remaining = _conversation_lock_refs.get(key, 1) - 1
        if remaining <= 0:
            _conversation_lock_refs.pop(key, None)
            if key not in _debounce_buffers and not lock.locked():
                _conversation_locks.pop(key, None)
        else:
            _conversation_lock_refs[key] = remaining


async def _debounced_flush(key: tuple[str, str]) -> None:
    """Wait DEBOUNCE_SECONDS for consecutive messages, then run the batch in background."""
    try:
        await asyncio.sleep(DEBOUNCE_SECONDS)
    except asyncio.CancelledError:
        return

    buf = _debounce_buffers.pop(key, None)
    if not buf or not buf.messages:
        return

    task = asyncio.create_task(_run_serialized_batch(key, buf))
    _background_tasks.add(task)
    task.add_done_callback(_background_tasks.discard)
    task.add_done_callback(_log_task_exception)


def _log_task_exception(task: asyncio.Task[None]) -> None:
    if task.cancelled():
        return
    exc = task.exception()
    if exc:
        logger.error("Background WhatsApp task failed: %s", exc, exc_info=exc)


def _enqueue_message(
    phone_number_id: str,
    customer_phone: str,
    client_config: dict[str, Any],
    queued: QueuedMessage,
) -> None:
    """Buffer inbound message and reset the per-conversation debounce timer."""
    key = (phone_number_id, customer_phone)
    buf = _debounce_buffers.get(key)
    if buf is None:
        buf = DebounceBuffer(
            phone_number_id=phone_number_id,
            customer_phone=customer_phone,
            client_config=client_config,
        )
        _debounce_buffers[key] = buf
    elif buf.timer_task and not buf.timer_task.done():
        buf.timer_task.cancel()

    buf.messages.append(queued)
    buf.timer_task = asyncio.create_task(_debounced_flush(key))


@app.get("/health")
async def health() -> dict[str, str]:
    """Simple liveness check."""
    return {"status": "ok"}


@app.get("/webhook")
async def verify_webhook(
    hub_mode: str = Query(default="", alias="hub.mode"),
    hub_verify_token: str = Query(default="", alias="hub.verify_token"),
    hub_challenge: str = Query(default="", alias="hub.challenge"),
) -> PlainTextResponse:
    """Meta WhatsApp Cloud API webhook verification endpoint."""
    expected_token = os.getenv("META_VERIFY_TOKEN", "").strip()
    if hub_mode == "subscribe" and expected_token and hub_verify_token == expected_token:
        logger.info("Meta webhook verified successfully.")
        return PlainTextResponse(content=hub_challenge, status_code=200)
    logger.warning("Failed Meta webhook verification attempt.")
    raise HTTPException(status_code=403, detail="Verification token mismatch")


@app.post("/webhook")
async def receive_webhook(request: Request) -> dict[str, str]:
    """Receive inbound WhatsApp events, deduplicate, debounce, and process asynchronously."""
    raw_body = await request.body()
    sig = request.headers.get("X-Hub-Signature-256")
    if not _verify_meta_signature(raw_body, sig):
        raise HTTPException(status_code=403, detail="Invalid X-Hub-Signature-256")

    payload: dict[str, Any] = await request.json()
    if payload.get("object") != "whatsapp_business_account":
        return {"status": "ignored"}

    for entry in payload.get("entry", []):
        for change in entry.get("changes", []):
            value = change.get("value", {})
            metadata = value.get("metadata", {})
            phone_number_id = str(metadata.get("phone_number_id", "")).strip()
            messages = value.get("messages", [])
            if not phone_number_id or not messages:
                continue

            client_config = resolve_client_by_phone_number_id(phone_number_id)
            if not client_config:
                logger.warning(
                    "No client config matched phone_number_id=%s", phone_number_id
                )
                continue

            contacts = {
                str(c.get("wa_id", "")): c.get("profile", {}).get("name", "")
                for c in value.get("contacts", [])
            }

            for msg in messages:
                msg_id = str(msg.get("id", ""))
                if _deduplicator.is_duplicate(msg_id):
                    logger.debug("Skipping duplicate message %s", msg_id)
                    continue

                customer_phone = str(msg.get("from", "")).strip()
                if not customer_phone:
                    continue

                if _is_rate_limited(phone_number_id, customer_phone):
                    logger.warning(
                        "Rate limit exceeded for %s on %s", customer_phone, phone_number_id
                    )
                    continue

                customer_name = contacts.get(customer_phone, "")
                msg_type = str(msg.get("type", ""))
                access_token = resolve_client_access_token(client_config)

                if msg_type in {"audio", "voice"}:
                    reply = client_config.get(
                        "unsupported_audio_reply",
                        "I can only read text messages and images right now. Could you type your message?",
                    )
                    task = asyncio.create_task(
                        _reply_once(
                            phone_number_id=phone_number_id,
                            customer_phone=customer_phone,
                            message_id=msg_id,
                            reply=reply,
                            access_token=access_token,
                        )
                    )
                    _background_tasks.add(task)
                    task.add_done_callback(_background_tasks.discard)
                    task.add_done_callback(_log_task_exception)
                    continue

                queued = _extract_queued_message(msg, customer_name)
                if queued:
                    _enqueue_message(
                        phone_number_id=phone_number_id,
                        customer_phone=customer_phone,
                        client_config=client_config,
                        queued=queued,
                    )
                else:
                    reply = client_config.get(
                        "unsupported_audio_reply",
                        "I can only read text messages and images right now. Could you type your message?",
                    )
                    task = asyncio.create_task(
                        _reply_once(
                            phone_number_id=phone_number_id,
                            customer_phone=customer_phone,
                            message_id=msg_id,
                            reply=reply,
                            access_token=access_token,
                        )
                    )
                    _background_tasks.add(task)
                    task.add_done_callback(_background_tasks.discard)
                    task.add_done_callback(_log_task_exception)

    return {"status": "accepted"}
