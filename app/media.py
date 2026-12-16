"""Meta WhatsApp Cloud API media download and outbound messaging helpers."""

from __future__ import annotations

import logging
import os
from typing import Any

import httpx

logger = logging.getLogger(__name__)

WHATSAPP_MAX_TEXT_LEN = 4096
MAX_IMAGE_BYTES = 10 * 1024 * 1024
DEFAULT_GRAPH_VERSION = "v21.0"


def _graph_base_url() -> str:
    version = os.getenv("META_GRAPH_API_VERSION", DEFAULT_GRAPH_VERSION).strip()
    return f"https://graph.facebook.com/{version}"


def resolve_client_access_token(client_config: dict[str, Any] | None = None) -> str:
    """Resolve the Meta access token from the client's configured env var."""
    env_name = "META_ACCESS_TOKEN"
    if client_config:
        env_name = str(client_config.get("access_token_env", "META_ACCESS_TOKEN")).strip() or "META_ACCESS_TOKEN"
    token = os.getenv(env_name, "").strip()
    if not token:
        raise RuntimeError(f"{env_name} is not set in environment.")
    return token


def _auth_headers(access_token: str | None = None) -> dict[str, str]:
    token = (access_token or "").strip() or resolve_client_access_token()
    return {"Authorization": f"Bearer {token}"}


def normalize_mime_type(
    mime_type: str | None, fallback: str = "application/octet-stream"
) -> str:
    """Strip parameters such as '; charset=...' so Gemini accepts the MIME type."""
    if not mime_type:
        return fallback
    clean = mime_type.split(";", 1)[0].strip().lower()
    return clean or fallback


async def download_whatsapp_media(
    media_id: str,
    *,
    access_token: str | None = None,
    max_bytes: int = MAX_IMAGE_BYTES,
) -> tuple[bytes, str]:
    """Fetch media metadata then download the binary payload from Meta Graph API.

    Typically used for WhatsApp images.
    Returns ``(raw_bytes, normalized_mime_type)``.
    """
    headers = _auth_headers(access_token)
    meta_url = f"{_graph_base_url()}/{media_id}"

    async with httpx.AsyncClient(timeout=30.0) as client:
        meta_resp = await client.get(meta_url, headers=headers)
        meta_resp.raise_for_status()
        meta_json: dict[str, Any] = meta_resp.json()

        file_size = meta_json.get("file_size")
        if file_size is not None and int(file_size) > max_bytes:
            raise ValueError(f"Media {media_id} exceeds max size ({file_size} > {max_bytes} bytes)")

        download_url = meta_json.get("url")
        if not download_url:
            raise RuntimeError(f"Meta media lookup missing download URL for {media_id}")

        file_resp = await client.get(download_url, headers=headers)
        file_resp.raise_for_status()
        if len(file_resp.content) > max_bytes:
            raise ValueError(
                f"Downloaded media {media_id} exceeds max size ({len(file_resp.content)} > {max_bytes} bytes)"
            )
        mime_type = normalize_mime_type(
            meta_json.get("mime_type") or file_resp.headers.get("Content-Type")
        )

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
    *,
    access_token: str | None = None,
) -> list[dict[str, Any]]:
    """Send a WhatsApp text message (automatically chunked if > 4096 chars)."""
    chunks = _split_whatsapp_text(text)
    if not chunks:
        return []

    url = f"{_graph_base_url()}/{phone_number_id}/messages"
    headers = {**_auth_headers(access_token), "Content-Type": "application/json"}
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


async def send_whatsapp_template(
    phone_number_id: str,
    to: str,
    template_name: str,
    language_code: str = "ar",
    parameters: list[str] | None = None,
    *,
    access_token: str | None = None,
) -> dict[str, Any]:
    """Send an approved WhatsApp template message (used outside the 24h window)."""
    url = f"{_graph_base_url()}/{phone_number_id}/messages"
    headers = {**_auth_headers(access_token), "Content-Type": "application/json"}
    template_obj: dict[str, Any] = {
        "name": template_name,
        "language": {"code": language_code},
    }
    if parameters:
        template_obj["components"] = [
            {
                "type": "body",
                "parameters": [{"type": "text", "text": p} for p in parameters],
            }
        ]
    payload = {
        "messaging_product": "whatsapp",
        "recipient_type": "individual",
        "to": to,
        "type": "template",
        "template": template_obj,
    }
    async with httpx.AsyncClient(timeout=20.0) as client:
        resp = await client.post(url, headers=headers, json=payload)
        if resp.is_error:
            logger.error(
                "WhatsApp template send failed (%s): %s",
                resp.status_code,
                resp.text,
            )
        resp.raise_for_status()
        return resp.json()


async def mark_message_as_read(
    phone_number_id: str,
    message_id: str,
    *,
    access_token: str | None = None,
) -> None:
    """Mark an inbound WhatsApp message as read (best-effort)."""
    url = f"{_graph_base_url()}/{phone_number_id}/messages"
    headers = {**_auth_headers(access_token), "Content-Type": "application/json"}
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
