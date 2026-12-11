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
from app.media import download_whatsapp_media, mark_message_as_read, send_whatsapp_text
from app.rag import resolve_client_by_phone_number_id

load_dotenv()

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

DEBOUNCE_SECONDS = float(os.getenv("DEBOUNCE_SECONDS", "3.0"))
DEDUP_TTL_SECONDS = float(os.getenv("DEDUP_TTL_SECONDS", "600"))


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
    """In-memory TTL store to ignore duplicate Meta webhook deliveries."""

    def __init__(self, ttl_seconds: float = DEDUP_TTL_SECONDS) -> None:
        self._ttl = ttl_seconds
        self._seen: dict[str, float] = {}

    def is_duplicate(self, message_id: str) -> bool:
        if not message_id:
            return False
        now = time.monotonic()
        self._prune(now)
        if message_id in self._seen:
            return True
        self._seen[message_id] = now
        return False

    def _prune(self, now: float) -> None:
        if len(self._seen) < 500:
            return
        expired = [k for k, ts in self._seen.items() if now - ts > self._ttl]
        for key in expired:
            del self._seen[key]


_deduplicator = MessageDeduplicator()
_debounce_buffers: dict[tuple[str, str], DebounceBuffer] = {}
_background_tasks: set[asyncio.Task[None]] = set()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    logger.info(
        "WhatsApp AI Agent starting (debounce=%.1fs, dedup_ttl=%.0fs)",
        DEBOUNCE_SECONDS,
        DEDUP_TTL_SECONDS,
    )
    yield
    for buf in list(_debounce_buffers.values()):
        if buf.timer_task and not buf.timer_task.done():
            buf.timer_task.cancel()
    for task in list(_background_tasks):
        if not task.done():
            task.cancel()
    logger.info("WhatsApp AI Agent shut down cleanly.")


app = FastAPI(
    title="Egypt WhatsApp AI Agent",
    version="1.0.0",
    lifespan=lifespan,
)


def _verify_meta_signature(raw_body: bytes, signature_header: str | None) -> bool:
    """Verify X-Hub-Signature-256 if META_APP_SECRET is configured."""
    app_secret = os.getenv("META_APP_SECRET", "").strip()
    if not app_secret:
        return True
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
        body = msg.get("text", {}).get("body", "")
        return QueuedMessage(
            message_id=msg_id,
            msg_type="text",
            text=body,
            customer_name=customer_name,
        )

    if msg_type in {"audio", "voice"}:
        media_id = msg.get(msg_type, {}).get("id", "")
        return QueuedMessage(
            message_id=msg_id,
            msg_type="audio",
            media_id=media_id,
            customer_name=customer_name,
        )

    if msg_type == "image":
        img = msg.get("image", {})
        return QueuedMessage(
            message_id=msg_id,
            msg_type="image",
            media_id=img.get("id", ""),
            caption=img.get("caption", ""),
            customer_name=customer_name,
        )

    if msg_type == "interactive":
        interactive = msg.get("interactive", {})
        itype = interactive.get("type")
        reply = interactive.get(itype, {}) if itype else {}
        title = reply.get("title") or reply.get("id") or ""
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

    for item in batch:
        if item.customer_name and not customer_name:
            customer_name = item.customer_name
        if item.text:
            texts.append(item.text)
        if item.media_id:
            try:
                raw_bytes, mime_type = await download_whatsapp_media(item.media_id)
                attachments.append(
                    InboundAttachment(
                        data=raw_bytes,
                        mime_type=mime_type,
                        caption=item.caption,
                    )
                )
            except Exception as exc:
                logger.exception("Failed downloading media %s: %s", item.media_id, exc)
                texts.append("(تعذر تحميل الملف الصوتي أو الصورة المرسلة)")

    if batch:
        await mark_message_as_read(phone_number_id, batch[-1].message_id)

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
        )


async def _debounced_flush(key: tuple[str, str]) -> None:
    """Wait DEBOUNCE_SECONDS for consecutive messages, then run the batch in background."""
    try:
        await asyncio.sleep(DEBOUNCE_SECONDS)
    except asyncio.CancelledError:
        return

    buf = _debounce_buffers.pop(key, None)
    if not buf or not buf.messages:
        return

    task = asyncio.create_task(
        _process_conversation_batch(
            phone_number_id=buf.phone_number_id,
            customer_phone=buf.customer_phone,
            client_config=buf.client_config,
            batch=buf.messages,
        )
    )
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

                customer_name = contacts.get(customer_phone, "")
                queued = _extract_queued_message(msg, customer_name)
                if queued:
                    _enqueue_message(
                        phone_number_id=phone_number_id,
                        customer_phone=customer_phone,
                        client_config=client_config,
                        queued=queued,
                    )

    return {"status": "accepted"}
