"""Amazon Reviews 2023 -> a clean per-review table with early/late labels and weights.

Raw schema (McAuley Lab): rating, title, text, parent_asin, user_id, timestamp (ms),
verified_purchase, helpful_vote.

NOTE ON LOADING: the Hub repo uses a loading *script*, which `datasets>=4` refuses
to run. We therefore stream the raw JSONL directly with `huggingface_hub`, scanning
only the first `scan_lines` lines so we never download the whole category (43.9M
reviews for Electronics). The path below follows the repo layout; if it ever moves,
fix RAW_PATH in one place.
"""
from __future__ import annotations

import html
import json
import re
from collections import Counter
from typing import Iterable, Iterator

import numpy as np
import pandas as pd

from .config import Config, DEFAULT

REPO = "datasets/McAuley-Lab/Amazon-Reviews-2023"
RAW_PATH = REPO + "/raw/review_categories/{category}.jsonl"

_TAGS = re.compile(r"<[^>]+>")
_WS = re.compile(r"\s+")


def clean_text(s: str) -> str:
    s = html.unescape(_TAGS.sub(" ", s or ""))
    return _WS.sub(" ", s).strip()


def stream_raw_reviews(category: str, max_lines: int) -> Iterator[dict]:
    """Yield the first `max_lines` raw review records of a category (needs network)."""
    from huggingface_hub import HfFileSystem

    fs = HfFileSystem()
    with fs.open(RAW_PATH.format(category=category), "r", encoding="utf-8") as fh:
        for i, line in enumerate(fh):
            if i >= max_lines:
                break
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                continue


def records_to_frame(records: Iterable[dict]) -> pd.DataFrame:
    rows = []
    for r in records:
        text = clean_text(r.get("text", ""))
        title = clean_text(r.get("title", ""))
        if not text:
            continue
        rows.append(
            dict(
                product_id=r.get("parent_asin") or r.get("asin"),
                user_id=r.get("user_id"),
                rating=float(r.get("rating", 0) or 0),
                title=title,
                text=text,
                timestamp=int(r.get("timestamp", 0) or 0),
                verified=bool(r.get("verified_purchase", False)),
                helpful=int(r.get("helpful_vote", 0) or 0),
            )
        )
    return pd.DataFrame(rows)


def select_products(df: pd.DataFrame, min_reviews: int, target_reviews: int, seed: int = 42) -> pd.DataFrame:
    """Keep products with >= min_reviews, adding random products until ~target_reviews."""
    counts = df.groupby("product_id").size()
    eligible = counts[counts >= min_reviews]
    if eligible.empty:
        raise ValueError(
            f"No product has >= {min_reviews} reviews in the scanned window "
            f"(max seen: {int(counts.max()) if len(counts) else 0}). Increase scan_lines or pick a smaller category."
        )
    rng = np.random.default_rng(seed)
    chosen, total = [], 0
    for pid in rng.permutation(eligible.index.to_numpy()):
        if total >= target_reviews:
            break
        chosen.append(pid)
        total += int(eligible[pid])
    return df[df.product_id.isin(chosen)].copy()


def add_periods(df: pd.DataFrame, mode: str = "median", early_days: int = 180) -> pd.DataFrame:
    """Label each review 'early' or 'late' relative to its own product's timeline.

    Amazon gives the *review* date, not the purchase date, so "late" means "written
    long after the product launched" -- the closest honest proxy for long-term use.
    """
    df = df.copy()
    first = df.groupby("product_id").timestamp.transform("min")
    if mode == "median":
        med = df.groupby("product_id").timestamp.transform("median")
        df["period"] = np.where(df.timestamp <= med, "early", "late")
    elif mode == "days":
        age_days = (df.timestamp - first) / (1000 * 60 * 60 * 24)
        df["period"] = np.where(age_days < early_days, "early", "late")
    else:
        raise ValueError("mode must be 'median' or 'days'")
    df["product_age_days"] = (df.timestamp - first) / (1000 * 60 * 60 * 24)
    return df


def add_weights(df: pd.DataFrame, min_words: int = 10, short_weight: float = 0.3, dup_min: int = 3) -> pd.DataFrame:
    """Down-weight (never delete, never accuse of fraud) very short or copy-pasted reviews."""
    df = df.copy()
    df["n_words"] = df.text.str.split().str.len()
    w = np.ones(len(df))
    w[(df.n_words < min_words).to_numpy()] = short_weight
    dup = df.groupby(["product_id", df.text.str.lower()]).text.transform("size")
    w[(dup >= dup_min).to_numpy()] = np.minimum(w[(dup >= dup_min).to_numpy()], short_weight)
    df["weight"] = w
    return df


def finalize(df: pd.DataFrame, cfg: Config = DEFAULT) -> pd.DataFrame:
    df = df.drop_duplicates(subset=["product_id", "user_id", "text"]).reset_index(drop=True)
    df = add_periods(df, cfg.early_late_split, cfg.early_days)
    df = add_weights(df, cfg.min_words_full_weight, cfg.short_review_weight)
    df["review_id"] = [f"R{i}" for i in range(len(df))]
    return df


def build_corpus(cfg: Config = DEFAULT, records: Iterable[dict] | None = None) -> pd.DataFrame:
    """End to end: stream -> frame -> select products -> periods/weights. Pass `records` to skip the network."""
    if records is None:
        records = stream_raw_reviews(cfg.category, cfg.scan_lines)
    raw = records_to_frame(records)
    kept = select_products(raw, cfg.min_reviews_per_product, cfg.target_reviews, cfg.seed)
    return finalize(kept, cfg)


def save_corpus(df: pd.DataFrame, path) -> None:
    df.to_parquet(path, index=False)


def load_corpus(path) -> pd.DataFrame:
    return pd.read_parquet(path)


def corpus_stats(df: pd.DataFrame) -> dict:
    per = df.groupby("product_id").size()
    return dict(
        reviews=len(df), products=int(per.size),
        reviews_per_product_median=float(per.median()),
        mean_rating=float(df.rating.mean()),
        pct_downweighted=float((df.weight < 1).mean() * 100),
        pct_late=float((df.period == "late").mean() * 100),
    )
