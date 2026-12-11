"""CLI script to chunk and index clients/<slug>/knowledge/* into ChromaDB."""

from __future__ import annotations

import argparse
import hashlib
import re
import sys
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.rag import get_clients_dir, index_chunks, list_client_slugs  # noqa: E402

SUPPORTED_EXTENSIONS = {".md", ".markdown", ".txt"}
HEADING_RE = re.compile(r"^(#{1,3})\s+(.+)$", re.MULTILINE)


def _split_markdown_sections(text: str) -> list[tuple[str, str]]:
    """Split markdown text into (section_title, section_body) pairs."""
    matches = list(HEADING_RE.finditer(text))
    if not matches:
        return [("", text.strip())]

    sections: list[tuple[str, str]] = []
    if matches[0].start() > 0:
        preamble = text[: matches[0].start()].strip()
        if preamble:
            sections.append(("", preamble))

    for idx, match in enumerate(matches):
        title = match.group(2).strip()
        start = match.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(text)
        body = text[start:end].strip()
        combined = f"{match.group(0)}\n{body}".strip() if body else match.group(0).strip()
        sections.append((title, combined))
    return sections


def _chunk_text(text: str, max_chars: int, overlap: int) -> list[str]:
    """Split text into overlapping character chunks respecting paragraph/line breaks."""
    cleaned = text.strip()
    if not cleaned:
        return []
    if len(cleaned) <= max_chars:
        return [cleaned]

    chunks: list[str] = []
    start = 0
    step_floor = max(1, max_chars - overlap)

    while start < len(cleaned):
        end = min(start + max_chars, len(cleaned))
        if end < len(cleaned):
            break_pos = cleaned.rfind("\n\n", start, end)
            if break_pos <= start + max_chars // 3:
                break_pos = cleaned.rfind("\n", start, end)
            if break_pos <= start + max_chars // 3:
                break_pos = cleaned.rfind(" ", start, end)
            if break_pos > start:
                end = break_pos

        piece = cleaned[start:end].strip()
        if piece:
            chunks.append(piece)

        if end >= len(cleaned):
            break
        start = max(start + step_floor, end - overlap)
    return chunks


def build_client_chunks(
    client_slug: str,
    *,
    max_chars: int = 800,
    overlap: int = 150,
) -> list[dict[str, Any]]:
    """Read and chunk all knowledge files for a client."""
    knowledge_dir = get_clients_dir() / client_slug / "knowledge"
    if not knowledge_dir.exists():
        raise FileNotFoundError(f"Knowledge directory not found: {knowledge_dir}")

    files = sorted(
        p
        for p in knowledge_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    )
    if not files:
        raise FileNotFoundError(f"No knowledge files found in {knowledge_dir}")

    chunks: list[dict[str, Any]] = []
    for file_path in files:
        rel_path = file_path.relative_to(knowledge_dir).as_posix()
        raw_text = file_path.read_text(encoding="utf-8")

        for section_idx, (section_title, section_body) in enumerate(
            _split_markdown_sections(raw_text)
        ):
            for chunk_idx, chunk_text in enumerate(
                _chunk_text(section_body, max_chars=max_chars, overlap=overlap)
            ):
                raw_id = f"{client_slug}:{rel_path}:{section_idx}:{chunk_idx}"
                chunk_id = hashlib.sha1(raw_id.encode("utf-8")).hexdigest()[:20]
                chunks.append(
                    {
                        "id": chunk_id,
                        "text": chunk_text,
                        "metadata": {
                            "client_slug": client_slug,
                            "source": rel_path,
                            "section": section_title,
                            "chunk_index": chunk_idx,
                        },
                    }
                )
    return chunks


def ingest_client(
    client_slug: str,
    *,
    max_chars: int = 800,
    overlap: int = 150,
    reset: bool = True,
) -> int:
    """Build chunks and upsert them into ChromaDB for a single client."""
    chunks = build_client_chunks(client_slug, max_chars=max_chars, overlap=overlap)
    count = index_chunks(client_slug, chunks, reset=reset)
    print(f"[{client_slug}] Indexed {count} chunks into ChromaDB.")
    return count


def main() -> int:
    load_dotenv()
    parser = argparse.ArgumentParser(
        description="Chunk & index clients/<slug>/knowledge/* into ChromaDB."
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--client", help="Client slug under clients/ (e.g., demo_clinic)")
    group.add_argument("--all", action="store_true", help="Ingest all clients")
    parser.add_argument("--chunk-size", type=int, default=800, help="Max characters per chunk")
    parser.add_argument("--overlap", type=int, default=150, help="Overlap characters between chunks")
    parser.add_argument(
        "--no-reset",
        action="store_true",
        help="Upsert into existing collection instead of recreating it",
    )

    args = parser.parse_args()
    targets = list_client_slugs() if args.all else [args.client]
    if not targets:
        print("No clients found to ingest.", file=sys.stderr)
        return 1

    for slug in targets:
        ingest_client(
            slug,
            max_chars=args.chunk_size,
            overlap=args.overlap,
            reset=not args.no_reset,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
