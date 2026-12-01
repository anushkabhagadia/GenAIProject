"""Build the (retrieved reviews -> short verdict) fine-tuning pairs by distilling a large LLM.

Rules that keep the study honest:
  * pairs are split BY PRODUCT: the 10 test products never appear in training;
  * training questions are LLM-written for train products; the 50 test questions are hand-written by you;
  * every pair passes cheap automatic filters, and a random sample is exported for human spot-checking.
Calls are batched (several items per request) because free-tier request caps, not tokens, are the bottleneck.
"""
from __future__ import annotations

import re

import csv
import json
import random
from pathlib import Path

import pandas as pd

from .generators import VERDICT_RULES, format_input
from .llm import LLM, extract_json
from .retrieval import ReviewIndex


def split_products(products: list[str], test_products: list[str]) -> list[str]:
    held = set(test_products)
    return [p for p in products if p not in held]


_HINT = re.compile(r"\b(such as|e\.g\.|including|for example|like)\b|\bor\b.*\bor\b", re.I)


def propose_questions(llm: LLM, reviews: pd.DataFrame, n: int = 5) -> list[str]:
    sample = reviews.sample(min(12, len(reviews)), random_state=0).text.str.slice(0, 220).tolist()
    ex = "\n".join(f"- {t}" for t in sample)
    raw = llm.chat([
        {"role": "system", "content": "You write realistic shopper questions about one product, answerable from customer reviews. "
                                      "Questions must be open and must NOT contain example answers: never write 'such as', 'like', "
                                      "'e.g.', 'including', or a list of possible problems. Do not name a specific defect or feature "
                                      "unless the question is about that one thing. "
                                      'Return ONLY JSON: {"questions": ["...", ...]}'},
        {"role": "user", "content": f"Sample reviews (for topic ideas only):\n{ex}\n\nWrite {n + 2} varied questions a buyer would ask "
                                    "(durability, use case, downsides, size, noise, long-term problems). One short sentence each. "
                                    "Good: 'Does the battery hold up after months of use?' Bad: 'What are the downsides, such as lag or noise?'"}],
        temperature=0.7, max_tokens=300, json_mode=True)
    p = extract_json(raw)
    qs = p.get("questions") if isinstance(p, dict) else None
    if not qs:
        return []
    ok = [q.strip() for q in qs if isinstance(q, str) and 10 < len(q) < 200 and not _HINT.search(q)]
    return ok[:n]


def distill_verdicts(llm: LLM, inputs: list[str], batch: int = 4) -> list[str | None]:
    out: list[str | None] = []
    for s in range(0, len(inputs), batch):
        chunk = inputs[s:s + batch]
        body = "\n\n".join(f"### ITEM {i + 1}\n{x}" for i, x in enumerate(chunk))
        raw = llm.chat([{"role": "system", "content": VERDICT_RULES + ' Return ONLY JSON: {"verdicts": ["...", ...]}, one per item, in order.'},
                        {"role": "user", "content": body}], temperature=0.2, max_tokens=500, json_mode=True)
        p = extract_json(raw)
        v = p.get("verdicts") if isinstance(p, dict) else None
        out.extend(v if isinstance(v, list) and len(v) == len(chunk) and all(isinstance(x, str) for x in v) else [None] * len(chunk))
    return out


BAD_PHRASES = ("as an ai", "i cannot", "i can't", "language model", "excerpt", "item 1")


def passes_filters(verdict: str | None, lo: int = 8, hi: int = 60) -> bool:
    if not verdict:
        return False
    w = len(verdict.split())
    return lo <= w <= hi and not any(b in verdict.lower() for b in BAD_PHRASES)


def build_pairs(index: ReviewIndex, llm: LLM, train_products: list[str], questions_per_product: int = 5,
                top_k: int = 5, seed: int = 42, log=print) -> list[dict]:
    rng = random.Random(seed)
    items = []
    for pid in train_products:
        rev = index.corpus[index.corpus.product_id == pid]
        for q in propose_questions(llm, rev, questions_per_product):
            hits = index.search(pid, q, k=top_k)
            items.append(dict(product_id=pid, question=q, input=format_input(q, [h.text for h in hits], top_k)))
    verdicts = distill_verdicts(llm, [it["input"] for it in items])
    pairs = [dict(it, verdict=v) for it, v in zip(items, verdicts) if passes_filters(v)]
    log(f"{len(pairs)}/{len(items)} pairs passed automatic filters")
    rng.shuffle(pairs)
    return pairs


def save_jsonl(rows: list[dict], path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def load_jsonl(path) -> list[dict]:
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def export_spotcheck(pairs: list[dict], path, n: int = 100, seed: int = 0) -> None:
    """CSV for a human to mark each verdict faithful (y/n). Report the pass rate in the write-up."""
    rows = random.Random(seed).sample(pairs, min(n, len(pairs)))
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["product_id", "question", "input", "verdict", "faithful_y_n", "notes"])
        for r in rows:
            w.writerow([r["product_id"], r["question"], r["input"], r["verdict"], "", ""])
