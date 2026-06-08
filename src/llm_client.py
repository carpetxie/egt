"""xAI Grok client wrapper.

Talks to the xAI API through the OpenAI-compatible interface
(`base_url=https://api.x.ai/v1`). Reads `XAI_API_KEY` from the project `.env`.
Adds retry-on-failure and a tiny parallel batch helper so the experiment runner
can decide for all 25 agents in one round-trip-worth of wall time.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from dotenv import load_dotenv
from openai import OpenAI
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type

from src.config import (
    LLM_MAX_CONCURRENCY,
    LLM_MODEL,
    LLM_RETRY_ATTEMPTS,
    LLM_TEMPERATURE,
)

_ENV_PATH = Path(__file__).resolve().parent.parent / ".env"
load_dotenv(dotenv_path=_ENV_PATH)

logger = logging.getLogger(__name__)

_thread_local = threading.local()


# ---------- response cache (crash recovery + reproducibility across reruns) ----------
#
# Why cache? We do ~12k LLM calls per full sweep. Two motivations:
#   1) Crash recovery — a network blip late in the run shouldn't waste 30 min.
#   2) Reproducibility — temperature>0 makes raw API calls non-deterministic;
#      caching responses pins each (system, user, model) pair to one realization,
#      so re-running the same seed gives the same trajectory. Multiple seeds
#      still give independent realizations because the prompts themselves differ.

_CACHE_PATH = Path(__file__).resolve().parent.parent / "results" / "llm_cache.json"
_cache_lock = threading.Lock()
_cache: Optional[Dict[str, str]] = None


def _load_cache() -> Dict[str, str]:
    global _cache
    if _cache is not None:
        return _cache
    if _CACHE_PATH.exists():
        try:
            _cache = json.loads(_CACHE_PATH.read_text())
        except Exception:
            _cache = {}
    else:
        _cache = {}
    return _cache


def _cache_key(system: str, user: str, model: str) -> str:
    return hashlib.sha256(f"{model}\n---\n{system}\n---\n{user}".encode()).hexdigest()


def save_cache() -> None:
    cache = _load_cache()
    _CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    with _cache_lock:
        tmp = _CACHE_PATH.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(cache))
        tmp.replace(_CACHE_PATH)


def cache_stats() -> Tuple[int, int]:
    """Returns (entries, bytes)."""
    cache = _load_cache()
    n = len(cache)
    b = _CACHE_PATH.stat().st_size if _CACHE_PATH.exists() else 0
    return n, b


def _client() -> OpenAI:
    if not hasattr(_thread_local, "c"):
        key = os.environ.get("XAI_API_KEY", "")
        if not key:
            raise RuntimeError(
                "XAI_API_KEY is missing. Put it in /Users/jeffreyxie/Desktop/EGT/.env"
            )
        _thread_local.c = OpenAI(api_key=key, base_url="https://api.x.ai/v1")
    return _thread_local.c


@retry(
    stop=stop_after_attempt(LLM_RETRY_ATTEMPTS),
    wait=wait_exponential(multiplier=1, min=1, max=15),
    retry=retry_if_exception_type(Exception),
    reraise=True,
)
def _raw_chat(system: str, user: str, max_tokens: int = 200) -> str:
    resp = _client().chat.completions.create(
        model=LLM_MODEL,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        temperature=LLM_TEMPERATURE,
        max_tokens=max_tokens,
    )
    return (resp.choices[0].message.content or "").strip()


def chat(system: str, user: str, max_tokens: int = 200) -> str:
    """Cached chat. Returns immediately for any (system, user, model) we've seen."""
    cache = _load_cache()
    key = _cache_key(system, user, LLM_MODEL)
    with _cache_lock:
        if key in cache:
            return cache[key]
    response = _raw_chat(system, user, max_tokens=max_tokens)
    with _cache_lock:
        cache[key] = response
    return response


def parallel_chat(jobs: List[Tuple[str, str, int]],
                  max_workers: int = LLM_MAX_CONCURRENCY) -> List[str]:
    """Each job is (system, user, max_tokens). Returns responses in input order.

    Errors are *not* raised — a failed call returns "[ERROR: …]" so one bad
    agent-turn doesn't kill an entire experiment row. The experiment runner
    treats `[ERROR …]` as "agent kept its previous action."
    """
    out: List[str] = [""] * len(jobs)
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        future_to_idx = {ex.submit(chat, *j): k for k, j in enumerate(jobs)}
        for fut in as_completed(future_to_idx):
            k = future_to_idx[fut]
            try:
                out[k] = fut.result()
            except Exception as e:
                out[k] = f"[ERROR: {type(e).__name__}: {e}]"
    return out


def quick_health_check() -> str:
    return chat("You are a terse oracle.",
                "Reply with exactly: pong",
                max_tokens=5)


if __name__ == "__main__":
    print(quick_health_check())
