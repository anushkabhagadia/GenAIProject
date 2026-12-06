"""LLM access: Gemini through its OpenAI-compatible endpoint, with an on-disk cache.

Why the cache: free tiers are rate-limited, and the evaluation re-runs the same
prompts many times. A cached call costs nothing and makes runs reproducible.
`MockLLM` lets every other module be unit-tested without a key or network.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
import threading
import time
from pathlib import Path
from typing import Callable, Protocol

from .config import Config, DEFAULT


class LLM(Protocol):
    def chat(self, messages: list[dict], temperature: float = 0.0, max_tokens: int = 700,
             json_mode: bool = False) -> str: ...


def extract_json(text: str):
    """Parse JSON from model output that may be wrapped in fences or prose.

    Returns the parsed object, or None if nothing parseable was found, so a bad
    response can never silently poison a results column.
    """
    if not isinstance(text, str):
        return None
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip())
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass
    for pattern in (r"\{.*\}", r"\[.*\]"):
        m = re.search(pattern, cleaned, flags=re.S)
        if m:
            try:
                return json.loads(m.group(0))
            except json.JSONDecodeError:
                continue
    return None


class GeminiLLM:
    """OpenAI-compatible client with sqlite cache, throttle and retry/backoff."""

    def __init__(self, cfg: Config = DEFAULT, api_key: str | None = None):
        from openai import OpenAI

        key = api_key or os.getenv(cfg.llm_key_env, "")
        if not key:
            try:  # Colab secrets panel
                from google.colab import userdata
                key = userdata.get(cfg.llm_key_env) or ""
            except Exception:
                pass
        if not key:
            raise ValueError(f"No {cfg.llm_key_env}. Add it in the Colab secrets panel (Notebook access ON) "
                             f"or export it in your shell. Never paste keys into cells.")
        self.cfg = cfg
        self.client = OpenAI(api_key=key, base_url=cfg.llm_base_url)
        Path(cfg.llm_cache_path).parent.mkdir(parents=True, exist_ok=True)
        # FastAPI serves each request in a worker thread, so the connection must be shareable; a lock serialises access.
        self.db = sqlite3.connect(str(cfg.llm_cache_path), check_same_thread=False)
        self._db_lock = threading.Lock()
        self.db.execute("CREATE TABLE IF NOT EXISTS cache (k TEXT PRIMARY KEY, v TEXT)")
        self._last = 0.0
        self.calls = 0
        self.cache_hits = 0
        self.tokens = 0          # total tokens used by real (uncached) calls this session

    # Thinking models (gemini-3.x) spend max_tokens on hidden reasoning, so a small limit
    # comes back empty or cut off. Give every call this much extra room.
    THINK_HEADROOM = 4000

    def _key(self, messages, temperature, max_tokens, json_mode):
        blob = json.dumps([self.cfg.llm_model, messages, temperature, max_tokens, json_mode], sort_keys=True)
        return hashlib.sha256(blob.encode()).hexdigest()

    def chat(self, messages, temperature=0.0, max_tokens=700, json_mode=False) -> str:
        max_tokens = max_tokens + self.THINK_HEADROOM
        k = self._key(messages, temperature, max_tokens, json_mode)
        with self._db_lock:
            row = self.db.execute("SELECT v FROM cache WHERE k=?", (k,)).fetchone()
        if row and row[0].strip():
            self.cache_hits += 1
            return row[0]
        kwargs = dict(model=self.cfg.llm_model, messages=messages, temperature=temperature, max_tokens=max_tokens)
        for attempt in range(6):
            wait = self.cfg.llm_min_interval_s - (time.time() - self._last)
            if wait > 0:
                time.sleep(wait)
            try:
                self._last = time.time()
                try:
                    if json_mode:
                        r = self.client.chat.completions.create(**kwargs, response_format={"type": "json_object"})
                    else:
                        r = self.client.chat.completions.create(**kwargs)
                except Exception as e:
                    if json_mode and "response_format" in str(e).lower():
                        r = self.client.chat.completions.create(**kwargs)
                    else:
                        raise
                out = r.choices[0].message.content or ""
                self.calls += 1
                self.tokens += getattr(getattr(r, 'usage', None), 'total_tokens', 0) or 0
                if out.strip():  # never cache an empty reply
                    with self._db_lock:
                        self.db.execute("INSERT OR REPLACE INTO cache VALUES (?,?)", (k, out))
                        self.db.commit()
                return out
            except Exception as e:  # 429 / transient
                msg = str(e)
                if re.search(r'per day|\(TPD\)|\(RPD\)|PerDay', msg, re.I):
                    raise RuntimeError('DAILY quota used up for this model (' + self.cfg.llm_model + '). '
                                       'Switch cfg.llm_model or wait for the reset.\n' + msg[:300]) from e
                if attempt == 5:
                    raise
                time.sleep(min(60, 2 ** attempt * 3))
        return ""


class MockLLM:
    """Deterministic stand-in for tests. `handler(messages) -> str`."""

    def __init__(self, handler: Callable[[list[dict]], str]):
        self.handler = handler
        self.calls = 0

    def chat(self, messages, temperature=0.0, max_tokens=700, json_mode=False) -> str:
        self.calls += 1
        return self.handler(messages)
