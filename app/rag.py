"""Per-client configuration loader and ChromaDB RAG helper."""

from __future__ import annotations

import json
import logging
import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import chromadb
from chromadb.api.models.Collection import Collection
from chromadb.config import Settings
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_CLIENTS_DIR = BASE_DIR / "clients"
DEFAULT_CHROMA_DIR = BASE_DIR / "data" / "chroma"


def get_clients_dir() -> Path:
    """Return the configured directory holding per-client folders."""
    return Path(os.getenv("CLIENTS_DIR", str(DEFAULT_CLIENTS_DIR))).resolve()


def get_chroma_dir() -> Path:
    """Return the configured directory for ChromaDB persistence."""
    return Path(os.getenv("CHROMA_PERSIST_DIR", str(DEFAULT_CHROMA_DIR))).resolve()


def load_client_config(client_slug: str) -> dict[str, Any]:
    """Load and validate a client's config.json."""
    config_path = get_clients_dir() / client_slug / "config.json"
    if not config_path.exists():
        raise FileNotFoundError(f"Client config not found: {config_path}")
    with config_path.open("r", encoding="utf-8") as fh:
        data: dict[str, Any] = json.load(fh)
    data.setdefault("client_slug", client_slug)
    return data


def load_client_prompt(client_slug: str) -> str:
    """Load a client's prompt.md system prompt template."""
    prompt_path = get_clients_dir() / client_slug / "prompt.md"
    if not prompt_path.exists():
        raise FileNotFoundError(f"Client prompt not found: {prompt_path}")
    return prompt_path.read_text(encoding="utf-8")


def list_client_slugs() -> list[str]:
    """Return all client directory names that contain a config.json."""
    clients_dir = get_clients_dir()
    if not clients_dir.exists():
        return []
    return sorted(
        entry.name
        for entry in clients_dir.iterdir()
        if entry.is_dir() and (entry / "config.json").is_file()
    )


_client_map_cache: dict[str, dict[str, Any]] = {}
_client_mtimes: dict[str, int] = {}


def _refresh_client_map_if_needed() -> None:
    """Rebuild phone_number_id -> config map only when any config.json mtime changes."""
    clients_dir = get_clients_dir()
    if not clients_dir.exists():
        return

    current_mtimes: dict[str, int] = {}
    for entry in clients_dir.iterdir():
        cfg_path = entry / "config.json"
        if entry.is_dir() and cfg_path.is_file():
            current_mtimes[entry.name] = cfg_path.stat().st_mtime_ns

    if current_mtimes == _client_mtimes and _client_map_cache:
        return

    new_map: dict[str, dict[str, Any]] = {}
    for slug in sorted(current_mtimes):
        config = load_client_config(slug)
        pid = str(config.get("phone_number_id", "")).strip()
        if pid:
            new_map[pid] = config

    _client_map_cache.clear()
    _client_map_cache.update(new_map)
    _client_mtimes.clear()
    _client_mtimes.update(current_mtimes)


def resolve_client_by_phone_number_id(phone_number_id: str) -> dict[str, Any] | None:
    """Find the client config matching an incoming Meta phone_number_id."""
    _refresh_client_map_if_needed()
    return _client_map_cache.get(str(phone_number_id).strip())


@lru_cache(maxsize=1)
def _get_genai_client() -> genai.Client:
    """Create a cached Google GenAI client for embeddings."""
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is not set in environment.")
    return genai.Client(api_key=api_key)


@lru_cache(maxsize=1)
def get_chroma_client() -> chromadb.ClientAPI:
    """Return a cached PersistentClient for ChromaDB."""
    chroma_dir = get_chroma_dir()
    chroma_dir.mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(
        path=str(chroma_dir),
        settings=Settings(anonymized_telemetry=False),
    )


def collection_name_for_client(client_slug: str) -> str:
    """Normalize a client slug into a valid ChromaDB collection name."""
    safe = "".join(ch if ch.isalnum() or ch in ("_", "-") else "_" for ch in client_slug)
    return f"client_{safe}"


def get_client_collection(client_slug: str) -> Collection:
    """Get or create the ChromaDB collection for a specific client."""
    client = get_chroma_client()
    return client.get_or_create_collection(
        name=collection_name_for_client(client_slug),
        metadata={"hnsw:space": "cosine", "client_slug": client_slug},
    )


def embed_texts(
    texts: list[str],
    *,
    task_type: str = "RETRIEVAL_DOCUMENT",
    batch_size: int = 50,
) -> list[list[float]]:
    """Generate embeddings for a list of strings using Gemini embeddings."""
    if not texts:
        return []
    genai_client = _get_genai_client()
    model = os.getenv("GEMINI_EMBEDDING_MODEL", "gemini-embedding-2")
    vectors: list[list[float]] = []

    for start in range(0, len(texts), batch_size):
        batch = texts[start : start + batch_size]
        response = genai_client.models.embed_content(
            model=model,
            contents=batch,
            config=types.EmbedContentConfig(task_type=task_type),
        )
        if not response.embeddings:
            raise RuntimeError("Gemini embed_content returned no embeddings.")
        for emb in response.embeddings:
            if emb.values is None:
                raise RuntimeError("Gemini embedding entry had no values.")
            vectors.append(list(emb.values))
    return vectors


def index_chunks(
    client_slug: str,
    chunks: list[dict[str, Any]],
    *,
    reset: bool = True,
) -> int:
    """Index text chunks into a client's ChromaDB collection.

    Computes embeddings before resetting the collection so an embedding failure
    never leaves an empty collection.
    """
    if not chunks:
        if reset:
            try:
                get_chroma_client().delete_collection(name=collection_name_for_client(client_slug))
            except Exception:
                pass
        return 0

    texts = [c["text"] for c in chunks]
    embeddings = embed_texts(texts, task_type="RETRIEVAL_DOCUMENT")

    chroma = get_chroma_client()
    col_name = collection_name_for_client(client_slug)
    if reset:
        try:
            chroma.delete_collection(name=col_name)
        except Exception:
            pass

    collection = get_client_collection(client_slug)
    collection.upsert(
        ids=[c["id"] for c in chunks],
        documents=texts,
        metadatas=[c["metadata"] for c in chunks],
        embeddings=embeddings,
    )
    return len(chunks)


def query_knowledge_base(
    client_slug: str,
    query: str,
    *,
    top_k: int = 4,
    max_distance: float = 0.75,
) -> list[dict[str, Any]]:
    """Retrieve the most relevant knowledge chunks for a user query."""
    if not query.strip():
        return []

    collection = get_client_collection(client_slug)
    if collection.count() == 0:
        logger.warning("Knowledge collection for '%s' is empty.", client_slug)
        return []

    query_vector = embed_texts([query], task_type="RETRIEVAL_QUERY")[0]
    n_results = min(top_k, collection.count())
    results = collection.query(
        query_embeddings=[query_vector],
        n_results=n_results,
        include=["documents", "metadatas", "distances"],
    )

    documents = (results.get("documents") or [[]])[0]
    metadatas = (results.get("metadatas") or [[]])[0]
    distances = (results.get("distances") or [[]])[0]

    hits: list[dict[str, Any]] = []
    for doc, meta, dist in zip(documents, metadatas, distances):
        if dist is not None and dist > max_distance:
            continue
        hits.append(
            {
                "text": doc,
                "source": (meta or {}).get("source", "knowledge"),
                "section": (meta or {}).get("section", ""),
                "distance": round(float(dist), 4) if dist is not None else None,
            }
        )
    return hits


def format_rag_context(hits: list[dict[str, Any]]) -> str:
    """Format retrieved chunks into a clean prompt block for Gemini."""
    if not hits:
        return "لا توجد نتائج مطابقة في قاعدة المعرفة لهذا الاستفسار."
    parts: list[str] = []
    for idx, hit in enumerate(hits, start=1):
        source = hit.get("source", "knowledge")
        section = hit.get("section")
        header = f"[{idx}] {source}" + (f" — {section}" if section else "")
        parts.append(f"{header}\n{hit['text']}")
    return "\n\n---\n\n".join(parts)
