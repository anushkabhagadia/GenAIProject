import json
import numpy as np
import pandas as pd

from hso.config import Config
from hso.evaluation import (dealbreaker_eval, eval_generators, eval_systems, evidence_count_eval, faithfulness_score,
                            faithfulness_sheet, judge_agreement, judge_one, paired_bootstrap, pick_test_products,
                            product_cards, load_testset)
from hso.generators import LLMGenerator
from hso.llm import MockLLM
from hso.rag import Assistant
from hso.retrieval import HashEmbedder, ReviewIndex
from hso.synth import make_corpus, make_product
from tests.test_core import KeywordTagger
from tests.test_rag import scripted_llm


def mk():
    df, truth = make_product(); cfg = Config(sim_prefilter=0.05)
    return Assistant(ReviewIndex(df, HashEmbedder(), cfg), scripted_llm(), KeywordTagger(), cfg=cfg, min_score=0.05), df, cfg


def test_evidence_count_eval_metrics():
    a, df, cfg = mk()
    # Isolate metric calculations from retrieval filtering.
    cfg.sim_prefilter = -1.0
    cfg.max_tag_candidates = len(df)
    # Planted truth is 41; "manual" counts of 41 and 30 -> errors 0 and 11
    out = evidence_count_eval(a.index, KeywordTagger(), [dict(product_id="VAC1", claim="lost suction weak", manual_count=41),
                                                          dict(product_id="VAC1", claim="lost suction weak", manual_count=30),
                                                          dict(product_id="VAC1", claim="lost suction weak", manual_count=41)], cfg)
    assert out["n"] == 3 and out["mae"] == 11 / 3 and out["exact_match"] == 2 / 3 and out["within_20pct"] == 2 / 3


def test_dealbreaker_recall_counts_missed():
    a, df, _ = mk()
    flagged = a.dealbreakers("VAC1")[0].review_ids
    gold = [dict(product_id="VAC1", review_id=flagged[0], category="safety_hazard"),
            dict(product_id="VAC1", review_id="R_not_flagged", category="safety_hazard")]
    out = dealbreaker_eval(a, gold)
    assert out["recall"] == 0.5 and out["n_gold"] == 2 and len(out["missed"]) == 1
    assert out["extra_flags_to_review"] == len(set(i for d in a.dealbreakers("VAC1") for i in d.review_ids)) - 1


def test_judge_parsing_fails_safe():
    ok = judge_one(MockLLM(lambda m: '{"faithfulness": 4, "readability": 5, "reason": "ok"}'), "r", "q", "v")
    assert ok["faithfulness"] == 4 and ok["readability"] == 5
    bad = judge_one(MockLLM(lambda m: '{"faithfulness": 9, "readability": 5}'), "r", "q", "v")
    assert bad["faithfulness"] is None and bad["reason"] == "UNPARSED"


def test_judge_agreement():
    out = judge_agreement(pd.Series([5, 4, 3, 2]), pd.Series([5, 3, 3, 4]))
    assert out["n"] == 4 and out["mean_abs_diff"] == 0.75 and out["exact"] == 0.5 and out["within1"] == 0.75


def test_paired_bootstrap_detects_clear_gap_and_ignores_nan():
    a = np.array([5, 5, 4, 5, 5, np.nan, 4, 5.0]); b = np.array([3, 2, 3, 3, 2, 4, 3, 2.0])
    r = paired_bootstrap(a, b, n=500)
    assert r["n"] == 7 and r["mean_diff"] > 1.5 and r["ci95"][0] > 0.5


def test_eval_generators_same_inputs_and_systems():
    a, df, _ = mk()
    judge = MockLLM(lambda m: '{"faithfulness": 4, "readability": 4, "reason": "x"}')
    ts = [dict(id="q1", product_id="VAC1", question="Does it lose suction?"), dict(id="q2", product_id="VAC1", question="Is it quiet?")]
    g = LLMGenerator(MockLLM(lambda m: "Reviewers report suction fades."))
    res = eval_generators(a, judge, [g], ts)
    assert len(res) == 2 and set(res.generator) == {"llm"} and res.faithfulness.tolist() == [4, 4]
    sysres = eval_systems(a, judge, ts)
    assert set(sysres.system) == {"full", "plain_rag", "plain_llm"} and len(sysres) == 6
    assert sysres[sysres.system == "plain_llm"].n_citations.eq(0).all()


def test_faithfulness_sheet_roundtrip(tmp_path):
    p = tmp_path / "f.csv"
    n = faithfulness_sheet([("q1", "full", "Users lost suction [R1]. It is also loud."), ("q1", "plain_llm", "It is great.")],
                           {"R1": "lost suction after a month"}, p)
    assert n == 3
    rows = p.read_text().splitlines()
    assert "(no citation)" in rows[2] and "lost suction after a month" in rows[1]
    txt = p.read_text().replace(",,", ",y,", 1)  # label first row only
    p.write_text(txt)
    out = faithfulness_score(p)
    assert out["unlabelled"] == 2 and out["full"]["n_sentences"] == 1


def test_testset_helpers(tmp_path):
    df = make_corpus(12, 40)
    picks = pick_test_products(df, 10)
    assert len(picks) == 10 and len(set(picks)) == 10 and "=== " in product_cards(df, picks[:2])
    p = tmp_path / "t.jsonl"; p.write_text(json.dumps(dict(id="q1", product_id="P0", question="x?")) + "\n")
    assert load_testset(p)[0]["id"] == "q1"


def test_systems_receive_same_expanded_judge_context():
    a, df, _ = mk()
    prompts = []

    def capture_prompt(messages):
        prompts.append(messages[-1]["content"])
        return '{"faithfulness": 4, "readability": 4, "reason": "ok"}'

    judge = MockLLM(capture_prompt)

    ts = [
        dict(
            id="q1",
            product_id="VAC1",
            question="Does it lose suction?"
        )
    ]

    result = eval_systems(a, judge, ts)

    assert len(result) == 3
    assert len(prompts) == 3

    contexts = [
        prompt.split("\n\nVERDICT:\n", 1)[0]
        for prompt in prompts
    ]

    assert contexts[0] == contexts[1] == contexts[2]

    for context in contexts:
        assert "COMPUTED EVIDENCE" in context
        assert "COMPUTED DEALBREAKERS" in context
        assert "not independently verified" in context


def test_faithfulness_sheet_includes_evidence_context(tmp_path):
    p = tmp_path / "faithfulness.csv"

    answers = [
        ("q1", "full", "41 reviewers report suction loss [EVIDENCE].")
    ]

    context = {
        "q1": {
            "evidence": [{"claim": "suction loss", "supporting": 41}]
        }
    }

    n = faithfulness_sheet(
        answers, {}, p, context_by_question=context
    )

    content = p.read_text()

    assert n == 1
    assert "ADDITIONAL REFERENCE CONTEXT" in content
    assert "suction loss" in content
    assert "not independently verified" in content
