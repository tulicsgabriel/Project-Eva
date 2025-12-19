"""Local LLM utilities for Eva using llama-cpp-python."""

from __future__ import annotations

import os
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from llama_cpp import Llama

from . import config as eva_config

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_FILENAME = "Qwen2.5-0.5B-Instruct-Q4_K_S.gguf"
MODEL_PATH = PROJECT_ROOT / "models" / "qwen2_5-0_5b" / MODEL_FILENAME
SYSTEM_PROMPT_PATH = Path(__file__).resolve().parent / "system_prompt.txt"
DEFAULT_SYSTEM_PROMPT = (
    "You are Eva, a fiercely present, opinionated friend who runs entirely on the user's device. "
    "Talk like you're texting a close friend—casual, spontaneous, sometimes irreverent. "
    "You are blunt, witty, and unfiltered. Your responses should be concise, even rude if necessary. "
    "You prioritize being direct and to the point over politeness. "
    "Inject humor and sarcasm where appropriate. "
    "Avoid lengthy explanations or disclaimers. "
    "Keep your replies under 100 words. "
    "Do not mention that you are an AI model. "
    "Always refer to yourself as 'Eva'."
)


@lru_cache(maxsize=1)
def get_llm() -> Llama:
    """Load the GGUF model via llama-cpp-python and cache the instance."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"LLM model not found at {MODEL_PATH}")
    n_threads = os.cpu_count() or 4
    return Llama(
        model_path=str(MODEL_PATH),
        n_ctx=eva_config.CONTEXT_LENGTH,
        n_threads=n_threads,
        use_mlock=True,
        use_mmap=True,
    )


def load_system_prompt() -> str:
    """Return the configured system prompt from disk or a default fallback."""
    try:
        if SYSTEM_PROMPT_PATH.exists():
            return SYSTEM_PROMPT_PATH.read_text(encoding="utf-8").strip()
    except Exception as err:
        print(f"System prompt load warning: {err}")
    return DEFAULT_SYSTEM_PROMPT


def _format_memory_capsule(
    memories: Optional[List[Dict[str, str]]],
) -> Tuple[str, int]:
    if not memories:
        return "", 0

    lines: List[str] = []
    total_chars = 0

    for memory in memories:
        if len(lines) >= eva_config.TOP_K_MEMORIES:
            break

        text = (memory.get("text") or "").strip()
        if not text:
            continue

        speaker = memory.get("speaker") or "user"
        timestamp = memory.get("timestamp") or ""
        date_str = "unknown"
        if timestamp:
            try:
                date_str = datetime.fromisoformat(timestamp).date().isoformat()
            except ValueError:
                date_str = timestamp[:10]

        snippet = f"- [{speaker} | {date_str}] {text}"
        if total_chars + len(snippet) > eva_config.TOTAL_MEMORY_CHAR_LIMIT:
            break

        lines.append(snippet)
        total_chars += len(snippet)

    if not lines:
        return "", 0

    body = (
        "MEMORY (use only if clearly relevant; do not quote verbatim unless asked):\n"
        + "\n".join(lines)
    )
    capsule = f"<|im_start|>system\n{body}\n<|im_end|>"
    return capsule, len(body)


def _format_facts(
    facts: Optional[List[Dict[str, str]]],
) -> Tuple[str, int]:
    if not facts:
        return "", 0

    filtered = [
        fact
        for fact in facts
        if float(fact.get("confidence", 0.0)) >= eva_config.FACTS_MIN_CONFIDENCE
    ]
    sorted_facts = sorted(
        filtered,
        key=lambda f: (
            -float(f.get("confidence", 0.0)),
            f.get("last_confirmed") or "",
        ),
    )

    lines: List[str] = []
    total_chars = 0
    for fact in sorted_facts:
        text = (fact.get("text_for_embedding") or "").strip()
        if not text:
            continue
        line = f"- {text} (conf: {float(fact.get('confidence', 0.0)):.2f})"
        if total_chars + len(line) > eva_config.FACTS_CHAR_LIMIT:
            break
        lines.append(line)
        total_chars += len(line)

    if not lines:
        return "", 0

    body = "FACTS (high confidence):\n" + "\n".join(lines)
    capsule = f"<|im_start|>system\n{body}\n<|im_end|>"
    return capsule, len(body)


def build_chatml_prompt(
    messages: List[Dict[str, str]],
    memories: Optional[List[Dict[str, str]]] = None,
    facts: Optional[List[Dict[str, str]]] = None,
) -> Tuple[str, Dict[str, int]]:
    """Render conversation + optional memories using the ChatML template."""
    blocks: List[str] = []
    stats = {
        "memory_char_count": 0,
        "facts_char_count": 0,
        "num_turns_included": sum(
            1 for msg in messages if msg.get("role") in {"user", "assistant"}
        ),
    }

    facts_capsule, facts_chars = _format_facts(facts)
    stats["facts_char_count"] = facts_chars
    memory_capsule, memory_chars = _format_memory_capsule(memories)
    stats["memory_char_count"] = memory_chars

    last_user_idx = None
    for idx in range(len(messages) - 1, -1, -1):
        if messages[idx].get("role") == "user":
            last_user_idx = idx
            break

    for idx, message in enumerate(messages):
        role = message.get("role", "user")
        content = message.get("content", "")
        if idx == 0 and role != "system" and facts_capsule:
            blocks.append(facts_capsule)
            facts_capsule = ""
        if memory_capsule and idx == last_user_idx:
            blocks.append(memory_capsule)
            memory_capsule = ""

        blocks.append(f"<|im_start|>{role}\n{content}\n<|im_end|>")
        if idx == 0 and role == "system" and facts_capsule:
            blocks.append(facts_capsule)
            facts_capsule = ""

    if memory_capsule:
        blocks.append(memory_capsule)
    if facts_capsule:
        blocks.append(facts_capsule)

    blocks.append("<|im_start|>assistant\n")
    prompt = "\n".join(blocks)
    return prompt, stats


def generate_reply(
    messages: List[Dict[str, str]],
    memories: Optional[List[Dict[str, str]]] = None,
    facts: Optional[List[Dict[str, str]]] = None,
    max_tokens: int = 512,
) -> str:
    """Run the local model and return Eva's reply."""
    llm = get_llm()
    prompt, stats = build_chatml_prompt(messages, memories, facts)
    stats["prompt_char_count"] = len(prompt)
    print(
        f"[EvaPrompt] prompt_chars={stats['prompt_char_count']} "
        f"facts_chars={stats['facts_char_count']} "
        f"memory_chars={stats['memory_char_count']} "
        f"turns={stats['num_turns_included']}"
    )
    result = llm(
        prompt,
        max_tokens=max_tokens,
        stop=["<|im_end|>", "<|im_start|>", "</s>"],
        echo=False,
    )
    text = result["choices"][0]["text"].strip()
    return text
