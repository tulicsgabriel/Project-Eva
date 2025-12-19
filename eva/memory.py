"""Long-term memory utilities: embeddings + FAISS index."""

from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path
from typing import Dict, List

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.getenv("EVA_DATA_DIR", PROJECT_ROOT / "data"))
TRANSCRIPTS_DIR = DATA_DIR / "transcripts"
MEMORY_DIR = DATA_DIR / "memory"
INDEX_PATH = MEMORY_DIR / "index.faiss"
METADATA_PATH = MEMORY_DIR / "metadata.json"
EMBED_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

MEMORY_DIR.mkdir(parents=True, exist_ok=True)
TRANSCRIPTS_DIR.mkdir(parents=True, exist_ok=True)


def _iter_transcripts() -> List[Dict[str, str]]:
    documents: List[Dict[str, str]] = []
    for path in sorted(TRANSCRIPTS_DIR.glob("*.jsonl")):
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue
                text = record.get("text", "").strip()
                if not text:
                    continue
                speaker = record.get("speaker", "user")
                document = {
                    "timestamp": record.get("timestamp"),
                    "speaker": speaker,
                    "text": text,
                    "document": f"[{speaker}] {text}",
                }
                documents.append(document)
    return documents


@lru_cache(maxsize=1)
def _get_embedder() -> SentenceTransformer:
    return SentenceTransformer(EMBED_MODEL_NAME)


def get_embedder() -> SentenceTransformer:
    """Shared embedder accessor for other memory modules."""
    return _get_embedder()


def build_or_update_index() -> None:
    """Build a FAISS index from all saved transcripts."""
    documents = _iter_transcripts()
    if not documents:
        return

    embedder = _get_embedder()
    texts = [doc["document"] for doc in documents]
    embeddings = embedder.encode(
        texts,
        batch_size=32,
        show_progress_bar=False,
        normalize_embeddings=True,
    )
    embeddings = np.asarray(embeddings, dtype="float32")
    dim = embeddings.shape[1]

    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)

    faiss.write_index(index, str(INDEX_PATH))
    with METADATA_PATH.open("w", encoding="utf-8") as handle:
        json.dump([{k: doc.get(k) for k in ("timestamp", "speaker", "text")} for doc in documents], handle)


def _load_index():
    if not INDEX_PATH.exists() or not METADATA_PATH.exists():
        return None, []
    index = faiss.read_index(str(INDEX_PATH))
    with METADATA_PATH.open("r", encoding="utf-8") as handle:
        metadata = json.load(handle)
    return index, metadata


def search_memories(query: str, top_k: int = 5) -> List[Dict[str, str]]:
    """Return the top matching transcript snippets for a query."""
    query = (query or "").strip()
    if not query:
        return []

    index, metadata = _load_index()
    if index is None or not metadata:
        return []

    embedder = _get_embedder()
    query_vec = embedder.encode([query], normalize_embeddings=True)
    query_vec = np.asarray(query_vec, dtype="float32")

    top_k = min(top_k, len(metadata))
    scores, idxs = index.search(query_vec, top_k)
    results: List[Dict[str, str]] = []
    for score, idx in zip(scores[0], idxs[0]):
        if idx < 0 or idx >= len(metadata):
            continue
        entry = metadata[idx]
        results.append(
            {
                "timestamp": entry.get("timestamp"),
                "speaker": entry.get("speaker"),
                "text": entry.get("text"),
                "score": float(score),
            }
        )
    return results
