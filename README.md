# Project Eva

Local-first chat companion that runs entirely on CPU with llama-cpp, Piper TTS, and Whisper transcription. Episodic memories are pulled from transcripts, and a semantic facts store captures higher-level preferences and identities for better recall.

## Features
- Local LLM: defaults to `models/qwen2_5-0_5b/Qwen2.5-0.5B-Instruct-Q4_K_S.gguf` via `llama-cpp-python`.
- Voice: Faster-Whisper transcription and Piper TTS.
- Memories:
  - Episodic snippets from `data/transcripts/*.jsonl` with FAISS retrieval.
  - Semantic facts (deduped, confidence-scored) stored in `data/memory/semantic/` and injected as a `FACTS` capsule.
- Streamlit UI with chat, memory search, and voice controls.

## Quickstart
1. Install deps (Python 3.10+ recommended):
   ```bash
   pip install -r requirements.txt
   ```
2. Ensure models are present:
   - LLM: `models/qwen2_5-0_5b/Qwen2.5-0.5B-Instruct-Q4_K_S.gguf`
   - Whisper CPU models pulled by Faster-Whisper on first use
   - Piper voice files in `models/piper/`
3. Run the app:
   ```bash
   streamlit run app.py
   ```

## Config Highlights (`eva/config.py`)
- `CONTEXT_LENGTH`: llama context (default 1536 or `EVA_CTX` env).
- Episodic memory limits: `TOP_K_MEMORIES`, `MEMORY_CHAR_LIMIT`, `TOTAL_MEMORY_CHAR_LIMIT`.
- Semantic facts: `ENABLE_FACTS`, `TOP_K_FACTS`, `FACTS_CHAR_LIMIT`, `FACTS_MIN_CONFIDENCE`, `FACT_EXTRACTION_MAX_PER_TURN`.

## Semantic Facts Flow
1. Each user turn is logged to `data/transcripts/YYYY-MM-DD.jsonl`.
2. Promotion: heuristics then local LLM extraction (substring-guarded) → `data/memory/semantic/facts.jsonl`.
3. Dedupe: key `(type, subject, predicate, normalized_object)`; duplicates raise confidence, conflicts keep both (new fact capped at 0.6).
4. Retrieval: FAISS index (`facts_index.faiss`) queried per user turn; high-confidence facts injected as `FACTS (high confidence)` capsule before episodic `MEMORY` in the prompt.

## Testing
```bash
pytest test_facts_memory.py
```

## Pushing to GitHub
If this folder is not yet a git repo:
```bash
git init
git add .
git commit -m "Initial import of Project Eva"
git branch -M main
git remote add origin https://github.com/tulicsgabriel/Project-Eva.git
git push -u origin main
```
