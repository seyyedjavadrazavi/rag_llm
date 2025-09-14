# -*- coding: utf-8 -*-
"""
persian_rag_agent/agent.py

Retrieval + (optional) reranking + ADK agent wiring.
Serves a LiteLLM-compatible generator (e.g., Gemma via vLLM/Ollama).

Prereqs (same as indexing.py) plus ADK:
  pip install -U google-adk litellm

Env (examples):
  OPENAI_API_BASE=http://127.0.0.1:8000/v1
  OPENAI_API_KEY=your_local_key
  LITELLM_MODEL=google/gemma-2-2b-it
"""

from __future__ import annotations

import os
from typing import List, Tuple, Optional

# Reranker (optional)
try:
    from FlagEmbedding import FlagReranker
    _HAS_RERANKER = True
except Exception:
    _HAS_RERANKER = False

# ADK
from google.adk.agents import LlmAgent as Agent
from google.adk.models.lite_llm import LiteLlm

# Import the indexing layer
from . import indexing as rag_index

# ---------------------------------------------------------------------
# Optional cross-encoder reranker
# ---------------------------------------------------------------------

RERANKER_NAME = os.getenv("BGE_RERANKER_NAME", "BAAI/bge-reranker-v2-m3")
TOPK_CONTEXT = int(os.getenv("TOPK_CONTEXT", "6"))
TOPK_FINAL = int(os.getenv("TOPK_FINAL", "12"))

class OptionalReranker:
    def __init__(self, name: str = RERANKER_NAME):
        self.enabled = _HAS_RERANKER
        self.name = name
        self.model = FlagReranker(self.name, use_fp16=True) if self.enabled else None

    def rerank(self, query: str, items, topk: int = TOPK_CONTEXT):
        if not self.enabled or not items:
            return items[:topk]
        pairs = [[query, ch.text] for ch, _ in items]
        scores = self.model.compute_score(pairs)
        scored = [(items[i][0], float(scores[i])) for i in range(len(items))]
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:topk]

# ---------------------------------------------------------------------
# On-demand index + tools
# ---------------------------------------------------------------------

_INDEX = None
_RERANK = OptionalReranker()

def _ensure_index():
    global _INDEX
    if _INDEX is None:
        _INDEX = rag_index.build_or_load_index(force_rebuild=False)

def retrieve(query: str, k: int = TOPK_CONTEXT) -> dict:
    """
    Hybrid search (dense + sparse) with optional rerank; returns compact context and citations.
    """
    _ensure_index()
    initial = _INDEX.search(query, k=max(k, TOPK_FINAL))
    reranked = _RERANK.rerank(query, initial, topk=k)
    ctx_parts = []
    cits = []
    for i, (ch, s) in enumerate(reranked, start=1):
        ctx_parts.append(f"<<<قطعه {i} | منبع: {ch.source} | {ch.location}>>>\n{ch.text}")
        cits.append({"chunk": i, "source": ch.source, "where": ch.location, "score": round(s, 4)})
    return {
        "status": "success",
        "k": k,
        "context": "\n\n".join(ctx_parts),
        "citations": cits,
    }

# Reuse the ingestion function from the indexing layer
ingest_files = rag_index.ingest_files

# ---------------------------------------------------------------------
# Agent wiring (LiteLLM -> OpenAI-compatible endpoint)
# ---------------------------------------------------------------------

LITELLM_MODEL = os.getenv("LITELLM_MODEL", "google/gemma-2-2b-it")

PERSIAN_INSTRUCTION = (
    "تو یک دستیار پرسش‌و‌پاسخ فارسی هستی. "
    "همیشه قبل از پاسخ، ابزار «retrieve» را برای دریافت قطعات مرتبط از اسناد فراخوانی کن. "
    "پاسخ را فقط بر اساس شواهد ارائه‌شده بنویس و اگر پاسخی در متن‌ها نبود، صریحاً اعلام کن. "
    "در انتهای پاسخ، منابع را به‌صورت «[نام‌فایل | موقعیت]» فهرست کن. "
    "از حدس زدن و افزودن اطلاعات خارج از متن خودداری کن."
)

generator_model = LiteLlm(
    model=LITELLM_MODEL,
    api_base=os.getenv("OPENAI_API_BASE"),
    api_key=os.getenv("OPENAI_API_KEY"),
)

root_agent = Agent(
    name="persian_rag",
    model=generator_model,
    description="Agent پاسخ به سوالات فارسی با RAG (BGE-M3 + Gemma)",
    instruction=PERSIAN_INSTRUCTION,
    tools=[retrieve, ingest_files],
)

if __name__ == "__main__":
    _ensure_index()
    print("Index ready. Run:  adk web")
