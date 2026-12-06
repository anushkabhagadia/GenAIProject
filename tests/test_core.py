import numpy as np
import pandas as pd
import pytest

from hso.config import Config
from hso.data import add_periods, add_weights, clean_text, records_to_frame, select_products, finalize
from hso.dealbreakers import find_dealbreakers, keyword_flags, LLMConfirmer
from hso.evidence import LLMTagger, SimilarityTagger, count_evidence
from hso.llm import MockLLM, extract_json
from hso.retrieval import HashEmbedder, ReviewIndex, split_passages
from hso.synth import make_product, make_corpus


class KeywordTagger:
    """Deterministic stand-in for the LLM tagger: tests the counting arithmetic."""
    def tag(self, claim, texts):
        return ["support" if "suction" in t.lower() and ("lost" in t.lower() or "loss" in t.lower() or "weak" in t.lower())
                else "none" for t in texts]


@pytest.fixture(scope="module")
def prod():
    df, truth = make_product()
    cfg = Config(sim_prefilter=0.05)
    return df, truth, cfg, ReviewIndex(df, HashEmbedder(), cfg)


def test_clean_text_strips_html():
    assert clean_text("Great<br />item &amp; fast  ") == "Great item & fast"


def test_records_to_frame_drops_empty():
    df = records_to_frame([{"text": "", "parent_asin": "A"}, {"text": "ok", "parent_asin": "A", "rating": 5}])
    assert len(df) == 1 and df.product_id.iloc[0] == "A"


def test_select_products_threshold_and_error():
    df = pd.DataFrame({"product_id": ["a"] * 5 + ["b"] * 2, "text": "x"})
    assert set(select_products(df, 3, 100).product_id) == {"a"}
    with pytest.raises(ValueError):
        select_products(df, 50, 100)


def test_periods_median_is_balanced():
    df, _ = make_product()
    assert df.period.value_counts().to_dict() == {"early": 190, "late": 190}


def test_periods_days_mode():
    df = pd.DataFrame({"product_id": "a", "timestamp": [0, 10 * 86400_000, 400 * 86400_000], "text": "x"})
    assert add_periods(df, "days", 180).period.tolist() == ["early", "early", "late"]


def test_weights_downweight_short_and_duplicates():
    df = pd.DataFrame({"product_id": "a", "text": ["ok", "a" * 5 + " word" * 20] + ["same text here again and again okay yes"] * 3})
    w = add_weights(df).weight.tolist()
    assert w[0] < 1 and w[1] == 1 and all(x < 1 for x in w[2:])


def test_split_passages_packs_sentences():
    p = split_passages("One two three. Four five six. Seven eight nine.", max_words=6)
    assert len(p) == 2 and p[0].startswith("One")


def test_search_is_scoped_to_product():
    df = make_corpus(3)
    idx = ReviewIndex(df, HashEmbedder())
    hits = idx.search("P1", "lost suction", k=5)
    assert hits and all(df.set_index("review_id").at[h.review_id, "product_id"] == "P1" for h in hits)
    with pytest.raises(KeyError):
        idx.search("NOPE", "x")


def test_search_surfaces_relevant_reviews(prod):
    df, _, _, idx = prod
    hits = idx.search("VAC1", "lost suction weak", k=5)
    assert sum("suction" in h.text.lower() for h in hits) >= 4


def test_evidence_counts_match_planted_truth(prod):
    df, truth, cfg, idx = prod
    # Test full recovery without a candidate budget.
    cfg.max_tag_candidates = len(df)
    ev = count_evidence(idx, "VAC1", "suction loss", KeywordTagger(), cfg, query="lost suction weak")
    assert ev.supporting == truth["suction_total"]
    assert (ev.early_support, ev.late_support) == (truth["suction_early"], truth["suction_late"])
    assert ev.total == 380 and ev.early_total == 190 and ev.late_total == 190
    assert ev.trend() == "worsens over time"
    assert "41 of 380" in ev.summary()


def test_evidence_prefilter_bounds_llm_calls(prod):
    _, _, cfg, idx = prod
    calls = []
    class Spy:
        def tag(self, claim, texts):
            calls.append(len(texts)); return ["none"] * len(texts)
    cfg2 = Config(sim_prefilter=0.35, max_tag_candidates=50)
    count_evidence(idx, "VAC1", "suction loss", Spy(), cfg2, query="lost suction weak")
    assert calls and calls[0] <= 50


def test_llm_tagger_parses_and_fails_closed():
    good = MockLLM(lambda m: '{"labels": ["support", "none", "contradict"]}')
    t = LLMTagger(good)
    assert t.tag("c", ["a", "b", "c"]) == ["support", "none", "contradict"] and t.n_unparsed == 0
    bad = LLMTagger(MockLLM(lambda m: "sorry I can't"))
    assert bad.tag("c", ["a", "b"]) == ["none", "none"] and bad.n_unparsed == 2
    wrong_len = LLMTagger(MockLLM(lambda m: '{"labels": ["support"]}'))
    assert wrong_len.tag("c", ["a", "b"]) == ["none", "none"]


def test_extract_json_variants():
    assert extract_json('```json\n{"a": 1}\n```') == {"a": 1}
    assert extract_json('Sure! {"a": 2} hope that helps') == {"a": 2}
    assert extract_json("nope") is None


def test_keyword_flags_negation_and_fire_brand():
    assert "safety_hazard" in keyword_flags("the charger caught fire last night")
    assert "safety_hazard" not in keyword_flags("it never overheats and there is no smoke")
    assert "safety_hazard" not in keyword_flags("My Fire TV Stick is great and my Fire tablet too")
    assert "total_failure" in keyword_flags("dead on arrival")
    assert "health_risk" in keyword_flags("gave me a rash and headaches")
    assert "total_failure" not in keyword_flags("it did not stop working, still runs great")
    assert "total_failure" not in keyword_flags("it still works fine")


def test_dealbreakers_found_and_rare(prod):
    df, truth, cfg, _ = prod
    db = {d.category: d for d in find_dealbreakers(df, cfg)}
    assert db["safety_hazard"].count == truth["fire"] and db["safety_hazard"].rare
    assert db["safety_hazard"].mean_rating_of_reporters == 1.0
    q = db["safety_hazard"].quotes
    assert q and any(w in q[0]["quote"].lower() for w in ("fire", "smoke", "overheat"))
    assert "total_failure" not in db   # one DOA review is below dealbreaker_min_count
    assert "easy to miss" in db["safety_hazard"].summary()


def test_dealbreakers_negation_not_flagged(prod):
    df, _, cfg, _ = prod
    neg = df[df.text.str.contains("never overheats|No smoke")]
    assert len(neg) == 2 and find_dealbreakers(neg, cfg) == []


def test_confirmer_fails_closed(prod):
    df, _, cfg, _ = prod
    nope = LLMConfirmer(MockLLM(lambda m: "garbled"))
    assert find_dealbreakers(df, cfg, confirmer=nope) == []
    yes = LLMConfirmer(MockLLM(lambda m: '{"answers": [' + ",".join(["true"] * 15) + "]}"))
    # batches with fewer than 15 items fail the length check -> closed; just verify no crash
    find_dealbreakers(df, cfg, confirmer=yes)
