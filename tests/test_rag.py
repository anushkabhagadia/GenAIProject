import json
import pytest

from hso.config import Config
from hso.compare import compare
from hso.evidence import SimilarityTagger
from hso.llm import MockLLM
from hso.rag import Assistant, check_citations, plain_llm_answer
from hso.retrieval import HashEmbedder, ReviewIndex
from hso.synth import make_corpus, make_product
from tests.test_core import KeywordTagger


def scripted_llm(captured=None):
    def h(messages):
        sys_, user = messages[0]["content"], messages[-1]["content"]
        if captured is not None:
            captured.append((sys_, user))
        if "checkable claim phrases" in sys_:
            return json.dumps({"claims": ["suction loss"]})
        if "buyer-side shopping assistant" in sys_:
            rid = user.split("[R")[1].split("]")[0]
            return (f'Reviewers report problems [R{rid}]. One says "lost suction" in [R{rid}]. '
                    'Another claims "this exact sentence is totally invented" [R999].')
        if "compare two products" in sys_:
            return "Product A is better on suction. See [R1]."
        return "plain answer"
    return MockLLM(h)


@pytest.fixture(scope="module")
def asst():
    df, _ = make_product(); cfg = Config(sim_prefilter=0.05)
    return Assistant(ReviewIndex(df, HashEmbedder(), cfg), scripted_llm(), KeywordTagger(), cfg=cfg, min_score=0.05)


def test_check_citations_catches_fabrication():
    texts = {"R1": "It totally lost suction after a month, very sad."}
    a = check_citations('She says "lost suction after a month" [R1] and "never ever broke" [R1] and [R9].', texts)
    assert a["n_citations"] == 3 and a["invalid_ids"] == ["R9"] and a["n_quotes"] == 2 and a["n_quotes_verified"] == 1
    assert a["quote_support"] == 0.5 and "[R9]" not in a["clean_answer"]


def test_check_citations_ellipsis_and_case():
    a = check_citations('"LOST suction ... barely picks anything" [R1]', {"R1": "after months it lost suction and barely picks anything up"})
    assert a["n_quotes_verified"] == 1


def test_ask_full_pipeline(asst):
    out = asst.ask("Does it lose suction over time?", "VAC1")
    assert not out.abstained
    assert out.evidence and out.evidence[0]["supporting"] == 41 and "41 of 380" in out.evidence[0]["summary"]
    assert out.evidence[0]["trend"] == "worsens over time"
    assert out.dealbreakers and out.dealbreakers[0]["category"] == "safety_hazard"
    assert out.audit["n_invalid"] == 1 and "[R999]" not in out.answer      # fabricated citation stripped
    assert out.audit["quote_support"] is not None and out.audit["quote_support"] < 1   # fabricated quote flagged
    assert out.excerpts and out.latency_s >= 0


def test_ask_abstains_when_unrelated():
    df, _ = make_product()
    a = Assistant(ReviewIndex(df, HashEmbedder()), scripted_llm(), SimilarityTagger(), min_score=0.9)
    out = a.ask("Is this compatible with PlayStation 5 controllers?", "VAC1")
    assert out.abstained and out.evidence == [] and "don't seem to cover" in out.answer


def test_plain_rag_mode_skips_evidence_and_dealbreakers():
    df, _ = make_product(); seen = []
    a = Assistant(ReviewIndex(df, HashEmbedder()), scripted_llm(seen), KeywordTagger(), min_score=0.05)
    out = a.ask("Does it lose suction?", "VAC1", mode="plain_rag")
    assert out.evidence == [] and out.dealbreakers == []
    sys_, user = seen[-1]
    assert "EVIDENCE" not in user and "DEALBREAKERS" not in user and "EVIDENCE" not in sys_.replace("EVIDENCE section", "")


def test_dealbreaker_quotes_are_citable():
    df, _ = make_product(); a = Assistant(ReviewIndex(df, HashEmbedder()), scripted_llm(), KeywordTagger(), min_score=0.05)
    seen = []; a.llm = scripted_llm(seen)
    a.ask("Does it lose suction?", "VAC1")
    assert "DEALBREAKERS" in seen[-1][1] and "safety hazard" in seen[-1][1].lower().replace("_", " ")


def test_compare_requires_two_to_three_products(asst):
    with pytest.raises(ValueError):
        compare(asst, "q", ["VAC1"])


def test_compare_two_products():
    df = make_corpus(2, n=120); cfg = Config(sim_prefilter=0.05)
    a = Assistant(ReviewIndex(df, HashEmbedder(), cfg), scripted_llm(), KeywordTagger(), cfg=cfg, min_score=0.05)
    out = compare(a, "Which keeps its suction longer?", ["P0", "P1"], {"P0": "Vac A", "P1": "Vac B"})
    assert set(out["products"]) == {"Vac A", "Vac B"} and out["aspects"] == ["suction loss"]
    assert out["products"]["Vac A"]["evidence"] and "comparison" in out and "audit" in out


def test_verdict_uses_same_input_for_any_generator(asst):
    class Echo:
        name = "echo"
        def generate(self, inp): return inp
    v = asst.verdict("Does it lose suction?", "VAC1", Echo())
    assert v["verdict"].startswith("reviews: (1)") and v["verdict"].endswith("question: Does it lose suction?")


def test_plain_llm_baseline_has_no_reviews():
    seen = []
    plain_llm_answer(scripted_llm(seen), "Is it good?", "Acme Vac")
    assert "[R" not in seen[-1][1]
