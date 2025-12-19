"""Shared configuration values for Eva."""

from __future__ import annotations

import os

MAX_TURNS = 8  # number of user+assistant exchanges to keep
TOP_K_MEMORIES = 3
MEMORY_CHAR_LIMIT = 420
TOTAL_MEMORY_CHAR_LIMIT = 1100
CONTEXT_LENGTH = int(os.getenv("EVA_CTX", "1536"))
TOP_K_FACTS = 10
FACTS_CHAR_LIMIT = 900
FACTS_MIN_CONFIDENCE = 0.65
FACT_EXTRACTION_MAX_PER_TURN = 3
ENABLE_FACTS = True
