"""One place for every knob, so Afeefah and Anushka tune the same values."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Config:
    # --- data -----------------------------------------------------------
    category: str = "Electronics"
    min_reviews_per_product: int = 100
    target_reviews: int = 30_000          # proposal: 20k-50k
    scan_lines: int = 3_000_000           # how many raw lines to stream when looking for products
    min_words_full_weight: int = 10       # reviews shorter than this are down-weighted
    short_review_weight: float = 0.3
    data_dir: Path = Path(os.getenv("HSO_DATA_DIR", "data"))

    # --- retrieval ------------------------------------------------------
    embed_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    passage_words: int = 60               # long reviews are cut into passages of ~this size
    top_k: int = 8

    # --- evidence counts ------------------------------------------------
    early_late_split: str = "median"      # "median" or "days"
    early_days: int = 180                 # used when split == "days": early = first N days of product life
    sim_prefilter: float = 0.30           # cosine cut before the (expensive) LLM claim tagger
    max_tag_candidates: int = 60

    # --- dealbreakers ---------------------------------------------------
    dealbreaker_max_share: float = 0.05   # "rare": affects <= 5% of reviews
    dealbreaker_min_count: int = 2        # ...but reported by at least 2 people

    # --- LLM (Gemini via OpenAI-compatible endpoint) ----------------------
    llm_base_url: str = "https://generativelanguage.googleapis.com/v1beta/openai/"
    llm_model: str = "gemini-3.5-flash-lite"   # set to the model that printed OK in the test cell. Names change; list with client.models.list()
    llm_key_env: str = "GEMINI_API_KEY"
    llm_cache_path: Path = Path(os.getenv("HSO_CACHE", "data/llm_cache.sqlite"))
    llm_min_interval_s: float = 4.0       # Gemini free tier is limited per minute; raise to 7 if you see 429 errors

    # --- generators -----------------------------------------------------
    gpt2_name: str = "gpt2"
    gpt2_ckpt: str = "models/gpt2-verdict"
    rnn_ckpt: str = "models/rnn-verdict.pt"
    seed: int = 42


DEFAULT = Config()
