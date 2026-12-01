"""Sentence-embedding retrieval over one product's reviews (modules 2-3).

Each product has only ~100-2000 reviews, so we keep one small exact FAISS index
per product instead of one giant index with a filter. That makes "only this
product's reviews" true by construction, not by a filter someone could forget.
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from typing import Protocol

import numpy as np
import pandas as pd

from .config import Config, DEFAULT

try:  # faiss is the course tool; numpy fallback keeps tests runnable anywhere
    import faiss
except Exception:  # pragma: no cover
    faiss = None


class Embedder(Protocol):
    def encode(self, texts: list[str]) -> np.ndarray: ...


class SentenceEmbedder:
    def __init__(self, name: str = DEFAULT.embed_model, batch_size: int = 128):
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(name)
        self.batch_size = batch_size

    def encode(self, texts: list[str]) -> np.ndarray:
        v = self.model.encode(texts, batch_size=self.batch_size, normalize_embeddings=True,
                              show_progress_bar=len(texts) > 2000)
        return np.asarray(v, dtype="float32")


class HashEmbedder:
    """Deterministic bag-of-words hashing embedder, for tests/offline demos only."""

    def __init__(self, dim: int = 512):
        self.dim = dim

    def encode(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype="float32")
        for i, t in enumerate(texts):
            for w in re.findall(r"[a-z']+", t.lower()):
                h = int(hashlib.md5(w.encode()).hexdigest(), 16)
                out[i, h % self.dim] += 1.0
        n = np.linalg.norm(out, axis=1, keepdims=True)
        n[n == 0] = 1
        return out / n


_SENT = re.compile(r"(?<=[.!?])\s+")


def split_passages(text: str, max_words: int = 60) -> list[str]:
    """Greedy sentence packing: long reviews become several focused passages."""
    sents = [s for s in _SENT.split(text) if s]
    out, cur, n = [], [], 0
    for s in sents:
        w = len(s.split())
        if cur and n + w > max_words:
            out.append(" ".join(cur))
            cur, n = [], 0
        cur.append(s)
        n += w
    if cur:
        out.append(" ".join(cur))
    return out or [text]


@dataclass
class Hit:
    review_id: str
    text: str            # the matched passage
    score: float
    rating: float
    period: str
    weight: float
    helpful: int = 0


class _ProductIndex:
    def __init__(self, passages: pd.DataFrame, emb: np.ndarray):
        self.passages = passages.reset_index(drop=True)
        self.emb = emb
        self.faiss = None
        if faiss is not None and len(emb):
            self.faiss = faiss.IndexFlatIP(emb.shape[1])
            self.faiss.add(emb)

    def scores(self, q: np.ndarray) -> np.ndarray:
        return self.emb @ q

    def top(self, q: np.ndarray, k: int):
        k = min(k, len(self.passages))
        if self.faiss is not None:
            s, i = self.faiss.search(q[None, :].astype("float32"), k)
            return s[0], i[0]
        s = self.scores(q)
        i = np.argsort(-s)[:k]
        return s[i], i


class ReviewIndex:
    def __init__(self, corpus: pd.DataFrame, embedder: Embedder, cfg: Config = DEFAULT):
        self.cfg, self.embedder, self.corpus = cfg, embedder, corpus
        rows = []
        for r in corpus.itertuples():
            for j, p in enumerate(split_passages(r.text, cfg.passage_words)):
                rows.append((r.review_id, r.product_id, j, p))
        allp = pd.DataFrame(rows, columns=["review_id", "product_id", "passage_no", "passage"])
        emb = embedder.encode(allp.passage.tolist()) if len(allp) else np.zeros((0, 1), "float32")
        meta = corpus.set_index("review_id")[["rating", "period", "weight", "helpful"]]
        allp = allp.join(meta, on="review_id")
        self._idx: dict[str, _ProductIndex] = {}
        for pid, g in allp.groupby("product_id"):
            self._idx[pid] = _ProductIndex(g, emb[g.index.to_numpy()])

    @property
    def products(self) -> list[str]:
        return list(self._idx)

    def _q(self, query: str) -> np.ndarray:
        return self.embedder.encode([query])[0]

    def search(self, product_id: str, query: str, k: int | None = None) -> list[Hit]:
        """Top-k *reviews* (best passage per review) for a product."""
        if product_id not in self._idx:
            raise KeyError(f"unknown product {product_id}")
        k = k or self.cfg.top_k
        pi = self._idx[product_id]
        s, i = pi.top(self._q(query), k * 4)
        seen, hits = set(), []
        for score, ix in zip(s, i):
            row = pi.passages.iloc[int(ix)]
            if row.review_id in seen:
                continue
            seen.add(row.review_id)
            hits.append(Hit(row.review_id, row.passage, float(score), float(row.rating), row.period,
                            float(row.weight), int(row.helpful)))
            if len(hits) == k:
                break
        return hits

    def review_similarity(self, product_id: str, query: str) -> pd.Series:
        """Per-review max passage similarity to the query (index = review_id)."""
        pi = self._idx[product_id]
        sims = pi.scores(self._q(query))
        return pd.Series(sims, index=pi.passages.review_id.to_numpy()).groupby(level=0).max()
