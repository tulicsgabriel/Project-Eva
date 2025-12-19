"""Semantic facts memory: extraction, storage, and FAISS search."""

from __future__ import annotations

import json
import os
import re
import uuid
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple

import faiss
import numpy as np

from eva import config as eva_config
from .llm import get_llm
from .memory import get_embedder

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.getenv("EVA_DATA_DIR", PROJECT_ROOT / "data"))
FACTS_DIR = DATA_DIR / "memory" / "semantic"
FACTS_FILE = FACTS_DIR / "facts.jsonl"
FACTS_INDEX_PATH = FACTS_DIR / "facts_index.faiss"
FACTS_METADATA_PATH = FACTS_DIR / "facts_metadata.json"
FACT_TYPES = {"preference", "identity", "boundary", "project", "relationship", "value", "other"}

FACTS_DIR.mkdir(parents=True, exist_ok=True)


def _now_iso() -> str:
    return datetime.utcnow().isoformat()


def _load_facts() -> List[Dict]:
    if not FACTS_FILE.exists():
        return []
    facts: List[Dict] = []
    with FACTS_FILE.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                facts.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return facts


def _save_facts(facts: List[Dict]) -> None:
    with FACTS_FILE.open("w", encoding="utf-8") as handle:
        for fact in facts:
            handle.write(json.dumps(fact) + "\n")


def _normalize_value(text: str) -> str:
    return (text or "").strip().lower()


def _canonical_key(fact: Dict) -> Tuple[str, str, str, str]:
    return (
        fact.get("type") or "",
        fact.get("subject") or "",
        fact.get("predicate") or "",
        _normalize_value(fact.get("object") or ""),
    )


def _heuristic_extract(user_text: str, date: str, turn_id: str) -> List[Dict]:
    patterns = [
        ("preference", "likes", r"\b(i\s+(?:really\s+)?(?:like|love|enjoy)\s+(?P<obj>[^.?!]+))"),
        ("preference", "dislikes", r"\b(i\s+(?:really\s+)?(?:dislike|hate)\s+(?P<obj>[^.?!]+))"),
        ("identity", "name_is", r"\bmy\s+name\s+is\s+(?P<obj>[^.?!,]+)"),
        ("boundary", "avoid", r"\b(?:don['’]t\s+(?P<obj>[^.?!]+))"),
        ("boundary", "allergic_to", r"\bi['’]m\s+allergic\s+to\s+(?P<obj>[^.?!]+)"),
        ("preference", "prefers", r"\bi\s+prefer\s+(?P<obj>[^.?!]+)"),
        ("other", "remember", r"\bremember\s+that\s+(?P<obj>[^.?!]+)"),
    ]
    matches: List[Dict] = []
    for fact_type, predicate, pattern in patterns:
        for match in re.finditer(pattern, user_text, flags=re.IGNORECASE):
            obj = (match.group("obj") or "").strip()
            if not obj:
                continue
            span = user_text[match.start() : match.end()]
            canonical = obj.rstrip(" .")
            text_for_embedding = f"User {predicate.replace('_', ' ')} {canonical}"
            now = _now_iso()
            matches.append(
                {
                    "id": f"fact_{uuid.uuid4().hex}",
                    "type": fact_type if fact_type in FACT_TYPES else "other",
                    "subject": "user",
                    "predicate": predicate,
                    "object": canonical,
                    "confidence": 0.75,
                    "source": {"date": date, "turn_id": turn_id, "speaker": "user"},
                    "created_at": now,
                    "last_confirmed": now,
                    "supporting_span": span,
                    "text_for_embedding": text_for_embedding,
                }
            )
    return matches


def _run_llm_extraction(user_text: str, date: str, turn_id: str, slots: int) -> List[Dict]:
    llm = get_llm()
    prompt = (
        "Extract up to {slots} factual statements from the user's message.\n"
        "Return ONLY a JSON array. Each item must include: type, subject, predicate, object, confidence (0-1), "
        "supporting_span (must be an exact substring of the user message), and text_for_embedding.\n"
        "Allowed types: preference, identity, boundary, project, relationship, value, other.\n"
        "User message:\n<<<{user_text}>>>"
    ).format(slots=slots, user_text=user_text)
    result = llm(
        prompt,
        max_tokens=256,
        stop=["<|im_end|>", "<|im_start|>", "</s>"],
        echo=False,
    )
    raw = result["choices"][0]["text"].strip()
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        return []
    if not isinstance(parsed, list):
        return []

    now = _now_iso()
    cleaned: List[Dict] = []
    for item in parsed:
        if not isinstance(item, dict):
            continue
        span = item.get("supporting_span", "")
        if not span or span not in user_text:
            continue
        fact_type = item.get("type", "other")
        if fact_type not in FACT_TYPES:
            fact_type = "other"
        confidence = float(item.get("confidence", 0.6))
        cleaned.append(
            {
                "id": item.get("id") or f"fact_{uuid.uuid4().hex}",
                "type": fact_type,
                "subject": item.get("subject", "user"),
                "predicate": item.get("predicate", ""),
                "object": item.get("object", ""),
                "confidence": confidence,
                "source": {"date": date, "turn_id": turn_id, "speaker": "user"},
                "created_at": now,
                "last_confirmed": now,
                "supporting_span": span,
                "text_for_embedding": item.get("text_for_embedding", "").strip()
                or item.get("object", ""),
            }
        )
        if len(cleaned) >= slots:
            break
    return cleaned


def extract_fact_candidates(user_text: str, date: str, turn_id: str) -> List[Dict]:
    if not eva_config.ENABLE_FACTS:
        return []

    user_text = (user_text or "").strip()
    if not user_text:
        return []

    facts: List[Dict] = []
    heuristic = _heuristic_extract(user_text, date, turn_id)
    facts.extend(heuristic)

    remaining_slots = max(0, eva_config.FACT_EXTRACTION_MAX_PER_TURN - len(facts))
    if remaining_slots > 0:
        llm_facts = _run_llm_extraction(user_text, date, turn_id, remaining_slots)
        facts.extend(llm_facts)

    filtered = [
        fact for fact in facts if fact.get("supporting_span") and fact["supporting_span"] in user_text
    ]

    # Ensure we do not exceed the cap
    return filtered[: eva_config.FACT_EXTRACTION_MAX_PER_TURN]


def upsert_facts(new_facts: List[Dict]) -> List[Dict]:
    if not new_facts:
        return []

    existing = _load_facts()
    key_to_fact = {_canonical_key(f): f for f in existing}
    all_facts: List[Dict] = list(existing)
    applied: List[Dict] = []

    for fact in new_facts:
        key = _canonical_key(fact)
        conflict_candidates = [
            f
            for f in all_facts
            if (f.get("type"), f.get("subject"), f.get("predicate"))[:3]
            == (fact.get("type"), fact.get("subject"), fact.get("predicate"))
            and _normalize_value(f.get("object", "")) != _normalize_value(fact.get("object", ""))
        ]

        if key in key_to_fact:
            existing_fact = key_to_fact[key]
            existing_fact["last_confirmed"] = _now_iso()
            existing_fact["confidence"] = min(0.95, max(existing_fact.get("confidence", 0.6), fact.get("confidence", 0.6)) + 0.05)
            existing_fact["supporting_span"] = fact.get("supporting_span", existing_fact.get("supporting_span"))
            existing_fact["source"] = fact.get("source", existing_fact.get("source"))
            applied.append(existing_fact)
        elif conflict_candidates:
            # Keep both conflicting facts, but lower confidence on the newcomer to signal ambiguity.
            fact["confidence"] = min(fact.get("confidence", 0.6), 0.6)
            all_facts.append(fact)
            key_to_fact[key] = fact
            applied.append(fact)
        else:
            all_facts.append(fact)
            key_to_fact[key] = fact
            applied.append(fact)

    _save_facts(list(key_to_fact.values()) if len(key_to_fact) == len(all_facts) else all_facts)
    print(f"[Facts] Added/updated {len(applied)} fact(s).")
    return applied


def build_or_update_facts_index() -> None:
    facts = _load_facts()
    if not facts:
        return

    embedder = get_embedder()
    texts = [fact.get("text_for_embedding", "") for fact in facts]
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

    FACTS_DIR.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(FACTS_INDEX_PATH))
    with FACTS_METADATA_PATH.open("w", encoding="utf-8") as handle:
        json.dump(facts, handle)


def _load_facts_index():
    if not FACTS_INDEX_PATH.exists() or not FACTS_METADATA_PATH.exists():
        return None, []
    index = faiss.read_index(str(FACTS_INDEX_PATH))
    with FACTS_METADATA_PATH.open("r", encoding="utf-8") as handle:
        metadata = json.load(handle)
    return index, metadata


def search_facts(query_text: str, top_k: int = eva_config.TOP_K_FACTS) -> List[Dict[str, str]]:
    if not eva_config.ENABLE_FACTS:
        return []
    query_text = (query_text or "").strip()
    if not query_text:
        return []

    index, metadata = _load_facts_index()
    if index is None or not metadata:
        return []

    embedder = get_embedder()
    query_vec = embedder.encode([query_text], normalize_embeddings=True)
    query_vec = np.asarray(query_vec, dtype="float32")

    top_k = min(top_k, len(metadata))
    scores, idxs = index.search(query_vec, top_k)
    results: List[Dict[str, str]] = []
    for score, idx in zip(scores[0], idxs[0]):
        if idx < 0 or idx >= len(metadata):
            continue
        entry = metadata[idx]
        entry["score"] = float(score)
        results.append(entry)
    return results


def promote_user_turn_to_facts(user_text: str, timestamp: str, turn_id: str) -> None:
    if not eva_config.ENABLE_FACTS:
        return
    try:
        date = timestamp.split("T", 1)[0]
    except Exception:
        date = datetime.utcnow().date().isoformat()

    candidates = extract_fact_candidates(user_text, date, turn_id)
    applied = upsert_facts(candidates)
    if applied:
        build_or_update_facts_index()
