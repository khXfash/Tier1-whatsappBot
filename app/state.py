"""SQLite persistence for conversation_turns, seen_messages, and handoffs."""

from __future__ import annotations

import os
import sqlite3
import time
from pathlib import Path
from typing import Any

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_DB_PATH = BASE_DIR / "data" / "state.db"


def get_db_path() -> Path:
    """Return the configured SQLite database path from STATE_DB_PATH."""
    return Path(os.getenv("STATE_DB_PATH", str(DEFAULT_DB_PATH))).resolve()


def _connect() -> sqlite3.Connection:
    db_path = get_db_path()
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), timeout=10.0)
    conn.execute("PRAGMA journal_mode=WAL;")
    return conn


def init_db() -> None:
    """Create state tables if they do not exist."""
    with _connect() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS conversation_turns (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                client_slug TEXT NOT NULL,
                customer_phone TEXT NOT NULL,
                role TEXT NOT NULL,
                text TEXT NOT NULL,
                created_at REAL NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_turns_lookup
                ON conversation_turns (client_slug, customer_phone, id DESC);

            CREATE TABLE IF NOT EXISTS seen_messages (
                message_id TEXT PRIMARY KEY,
                seen_at REAL NOT NULL
            );

            CREATE TABLE IF NOT EXISTS handoffs (
                client_slug TEXT NOT NULL,
                customer_phone TEXT NOT NULL,
                until REAL NOT NULL,
                PRIMARY KEY (client_slug, customer_phone)
            );
            """
        )


def is_message_seen(message_id: str, ttl_seconds: float) -> bool:
    """Return True if message_id was already seen within ttl_seconds; otherwise record it."""
    if not message_id:
        return False
    now = time.time()
    cutoff = now - ttl_seconds
    with _connect() as conn:
        conn.execute("DELETE FROM seen_messages WHERE seen_at < ?", (cutoff,))
        row = conn.execute(
            "SELECT 1 FROM seen_messages WHERE message_id = ?", (message_id,)
        ).fetchone()
        if row is not None:
            return True
        conn.execute(
            "INSERT INTO seen_messages (message_id, seen_at) VALUES (?, ?)",
            (message_id, now),
        )
        return False


def get_recent_turns(
    client_slug: str, customer_phone: str, limit: int
) -> list[tuple[str, str]]:
    """Return the latest ``limit`` (role, text) pairs in chronological order."""
    with _connect() as conn:
        rows = conn.execute(
            """
            SELECT role, text
            FROM conversation_turns
            WHERE client_slug = ? AND customer_phone = ?
            ORDER BY id DESC
            LIMIT ?
            """,
            (client_slug, customer_phone, limit),
        ).fetchall()
    rows.reverse()
    return [(str(role), str(text)) for role, text in rows]


def append_turn_row(
    client_slug: str, customer_phone: str, role: str, text: str
) -> None:
    """Persist a single conversation turn row."""
    cleaned = text.strip()
    if not cleaned:
        return
    with _connect() as conn:
        conn.execute(
            """
            INSERT INTO conversation_turns (client_slug, customer_phone, role, text, created_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (client_slug, customer_phone, role, cleaned, time.time()),
        )


def set_handoff(client_slug: str, customer_phone: str, until: float) -> None:
    """Record or update a human handoff window for a customer."""
    with _connect() as conn:
        conn.execute(
            """
            INSERT INTO handoffs (client_slug, customer_phone, until)
            VALUES (?, ?, ?)
            ON CONFLICT(client_slug, customer_phone) DO UPDATE SET until = excluded.until
            """,
            (client_slug, customer_phone, until),
        )


def is_handed_off(client_slug: str, customer_phone: str) -> bool:
    """Return True if the customer is currently in an active human handoff window."""
    now = time.time()
    with _connect() as conn:
        row = conn.execute(
            "SELECT until FROM handoffs WHERE client_slug = ? AND customer_phone = ?",
            (client_slug, customer_phone),
        ).fetchone()
        if row is None:
            return False
        if float(row[0]) <= now:
            conn.execute(
                "DELETE FROM handoffs WHERE client_slug = ? AND customer_phone = ?",
                (client_slug, customer_phone),
            )
            return False
        return True
