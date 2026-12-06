"""One-off helper: give every product a short human-readable name, inferred from its own reviews.

The corpus only stores Amazon's product ID (an ASIN or ISBN), which tells a shopper nothing. This asks the
LLM, once per batch of products, to say WHAT each product is, using only a few of its reviews.
The result is saved to product_names.json next to the corpus; the API and UI pick it up automatically.

    python -m hso.names                 # local
    docker compose run --rm hso python -m hso.names
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

from .config import Config
from .data import load_corpus
from .llm import GeminiLLM

SYSTEM = (
    "You label products for a shopping app. For each product you get a few customer reviews. "
    "Say what the product IS, in at most 8 words, starting with the product type "
    "(e.g. \"Children's rhyming picture book\", \"Wireless over-ear headphones\", \"USB-C charging cable\"). "
    "Use only what the reviews reveal. Add a brand or title ONLY if a review states it. Do not invent details. "
    "If you cannot tell, write \"Unidentified product\". "
    "Return JSON: {\"products\": [{\"id\": \"<id exactly as given>\", \"name\": \"<label>\"}]}"
)


def sample_reviews(df, per_product: int = 4, chars: int = 260) -> dict[str, list[str]]:
    out = {}
    for pid, g in df.groupby("product_id"):
        g = g.assign(n=g.text.str.len()).sort_values(["helpful", "n"], ascending=False)
        out[pid] = [t[:chars] for t in g.text.head(per_product)]
    return out


def make_names(llm, df, batch: int = 8) -> dict[str, str]:
    samples = sample_reviews(df)
    ids = list(samples)
    names: dict[str, str] = {}
    for i in range(0, len(ids), batch):
        chunk = ids[i:i + batch]
        body = "\n\n".join(f"ID: {p}\n" + "\n".join(f"- {t}" for t in samples[p]) for p in chunk)
        raw = llm.chat([{"role": "system", "content": SYSTEM}, {"role": "user", "content": body}],
                       temperature=0.0, max_tokens=900, json_mode=True)
        try:
            data = json.loads(re.search(r"\{.*\}", raw, re.S).group(0))
            for item in data.get("products", []):
                if item.get("id") in chunk and str(item.get("name", "")).strip():
                    names[item["id"]] = str(item["name"]).strip()
        except Exception as e:  # keep going; unlabelled products simply show their ID
            print(f"batch {i // batch}: could not parse ({e})")
        print(f"labelled {len(names)}/{len(ids)}")
    return names


def main():
    corpus_path = Path(os.getenv("HSO_CORPUS", "data/corpus.parquet"))
    out_path = Path(os.getenv("HSO_NAMES", str(corpus_path.parent / "product_names.json")))
    df = load_corpus(corpus_path)
    names = make_names(GeminiLLM(Config()), df)
    out_path.write_text(json.dumps(names, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {len(names)} names to {out_path}")


if __name__ == "__main__":
    main()
