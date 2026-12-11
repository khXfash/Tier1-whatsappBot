"""Meta WhatsApp Cloud API media download and outbound messaging helpers."""

from __future__ import annotations

import logging
import os
from typing import Any

import httpx

logger = logging.getLogger(__name__)

WHATSAPP_MAX_TEXT_LEN = 4096
DEFAULT_GRAPH_VERSION = "v21.0"


def _graph_base_url() -> str:
    version = os.getenv("META_GRAPH_API_VERSION", DEFAULT_GRAPH_VERSION).strip()
    return f"https://graph.facebook.com/{version}"


def _auth_headers() -> dict[str, str]:
    token = os.getenv("META_ACCESS_TOKEN", "").strip()
    if not token:
        raise RuntimeError("META_ACCESS_TOKEN is not set in environment.")
    return {"Authorization": f"Bearer {token}"}


def normalize_mime_type(mime_type: str | None, fallback: str = "audio/ogg") -> str:
    """Strip parameters such as '; codecs=opus' so Gemini accepts the MIME type."""
    if not mime_type:
        return fallback
    clean = mime_type.split(";", 1)[0].strip().lower()
    return clean or fallback


async def download_whatsapp_media(media_id: str) -> tuple[bytes, str]:
    """Fetch media metadata then download the binary payload from Meta Graph API.

    Typically used for WhatsApp voice notes (.ogg / audio/ogg) and images.
    Returns ``(raw_bytes, normalized_mime_type)``.
    """
    headers = _auth_headers()
    meta_url = f"{_graph_base_url()}/{media_id}"

    async with httpx.AsyncClient(timeout=30.0) as client:
        meta_resp = await client.get(meta_url, headers=headers)
        meta_resp.raise_for_status()
        meta_json: dict[str, Any] = meta_resp.json()

        download_url = meta_json.get("url")
        if not download_url:
            raise RuntimeError(f"Meta media lookup missing download URL for {media_id}")

        mime_type = normalize_mime_type(meta_json.get("mime_type"))
        file_resp = await client.get(download_url, headers=headers)
        file_resp.raise_for_status()

        content_type = file_resp.headers.get("Content-Type")
        if mime_type == "audio/ogg" and content_type:
            mime_type = normalize_mime_type(content_type, fallback=mime_type)

        logger.info(
            "Downloaded WhatsApp media %s (%s, %d bytes)",
            media_id,
            mime_type,
            len(file_resp.content),
        )
        return file_resp.content, mime_type


def _split_whatsapp_text(text: str, limit: int = WHATSAPP_MAX_TEXT_LEN) -> list[str]:
    """Split long replies cleanly along paragraph or line boundaries."""
    cleaned = text.strip()
    if not cleaned:
        return []
    if len(cleaned) <= limit:
        return [cleaned]

    chunks: list[str] = []
    remaining = cleaned
    while len(remaining) > limit:
        split_at = remaining.rfind("\n\n", 0, limit)
        if split_at == -1:
            split_at = remaining.rfind("\n", 0, limit)
        if split_at == -1:
            split_at = remaining.rfind(" ", 0, limit)
        if split_at <= 0:
            split_at = limit
        chunks.append(remaining[:split_at].strip())
        remaining = remaining[split_at:].strip()
    if remaining:
        chunks.append(remaining)
    return chunks


async def send_whatsapp_text(
    phone_number_id: str,
    to: str,
    text: str,
) -> list[dict[str, Any]]:
    """Send a WhatsApp text message (automatically chunked if > 4096 chars)."""
    chunks = _split_whatsapp_text(text)
    if not chunks:
        return []

    url = f"{_graph_base_url()}/{phone_number_id}/messages"
    headers = {**_auth_headers(), "Content-Type": "application/json"}
    responses: list[dict[str, Any]] = []

    async with httpx.AsyncClient(timeout=20.0) as client:
        for chunk in chunks:
            payload = {
                "messaging_product": "whatsapp",
                "recipient_type": "individual",
                "to": to,
                "type": "text",
                "text": {"preview_url": False, "body": chunk},
            }
            resp = await client.post(url, headers=headers, json=payload)
            if resp.is_error:
                logger.error(
                    "WhatsApp send failed (%s): %s",
                    resp.status_code,
                    resp.text,
                )
            resp.raise_for_status()
            responses.append(resp.json())
    return responses


async def mark_message_as_read(phone_number_id: str, message_id: str) -> None:
    """Mark an inbound WhatsApp message as read (best-effort)."""
    url = f"{_graph_base_url()}/{phone_number_id}/messages"
    headers = {**_auth_headers(), "Content-Type": "application/json"}
    payload = {
        "messaging_product": "whatsapp",
        "status": "read",
        "message_id": message_id,
    }
    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            resp = await client.post(url, headers=headers, json=payload)
            if resp.is_error:
                logger.debug("Mark-read non-fatal error: %s", resp.text)
    except Exception as exc:
        logger.debug("Mark-read failed for %s: %s", message_id, exc)
