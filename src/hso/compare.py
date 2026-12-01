"""/compare: step-by-step prompting (module 12) over per-product evidence.

The model never sees raw review piles for two products at once. Code does the counting; the model gets
a compact, per-aspect fact table and walks through it in fixed steps, so the comparison is auditable.
"""
from __future__ import annotations

from .llm import LLM, extract_json
from .rag import Assistant, check_citations

STEPS = (
    "Work through these steps silently, then output only the final comparison:\n"
    "Step 1. List the aspects the shopper cares about (given).\n"
    "Step 2. For each aspect, compare the two products using ONLY the FACTS table (counts are reviewers who mention it; "
    "early/late = reviews written early vs late in the product's life).\n"
    "Step 3. Check each product's DEALBREAKERS; a serious dealbreaker outweighs small advantages elsewhere.\n"
    "Step 4. Give a verdict that names which product fits the shopper's need better and why, noting uncertainty "
    "where counts are small or evidence is thin. Cite review ids like [R12] for any quote. Never invent numbers.\n"
    "Output 5-9 sentences."
)


def compare(assistant: Assistant, question: str, product_ids: list[str], names: dict[str, str] | None = None) -> dict:
    if not 2 <= len(product_ids) <= 3:
        raise ValueError("compare needs 2-3 products")
    names = names or {}
    label = {p: names.get(p, p) for p in product_ids}
    aspects = assistant.extract_claims(question)
    facts, per = [], {}
    texts: dict[str, str] = {}
    for pid in product_ids:
        evs = assistant.evidence_for(pid, aspects)
        dbs = assistant.dealbreakers(pid)
        hits = assistant.index.search(pid, question, 3)
        texts.update({h.review_id: h.text for h in hits})
        for d in dbs:
            texts.update({q["review_id"]: q["quote"] for q in d.quotes})
        per[pid] = dict(evidence=[e.summary() for e in evs], trend=[e.trend() for e in evs],
                        dealbreakers=[d.summary() for d in dbs],
                        top_excerpts=[dict(review_id=h.review_id, text=h.text) for h in hits])
        facts.append(f"### {label[pid]}\n" + "\n".join(f"- {s} ({t})" for s, t in zip(per[pid]["evidence"], per[pid]["trend"]))
                     + "\nDEALBREAKERS: " + ("; ".join(per[pid]["dealbreakers"]) or "none found")
                     + "\nEXCERPTS:\n" + "\n".join(f"[{e['review_id']}] {e['text']}" for e in per[pid]["top_excerpts"]))
    text = assistant.llm.chat([{"role": "system", "content": "You compare two products for a buyer using only supplied facts. " + STEPS},
                               {"role": "user", "content": f"SHOPPER NEED: {question}\nASPECTS: {', '.join(aspects)}\n\nFACTS:\n" + "\n\n".join(facts)}],
                              temperature=0.0, max_tokens=600).strip()
    audit = check_citations(text, texts)
    return dict(question=question, aspects=aspects, products={label[p]: per[p] for p in product_ids},
                comparison=audit.pop("clean_answer"), audit=audit)
