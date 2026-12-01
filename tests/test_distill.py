import json
from hso.distill import (build_pairs, distill_verdicts, export_spotcheck, load_jsonl, passes_filters, propose_questions,
                         save_jsonl, split_products)
from hso.llm import MockLLM
from hso.retrieval import HashEmbedder, ReviewIndex
from hso.synth import make_corpus


def llm_script():
    def h(messages):
        sys_, user = messages[0]["content"], messages[-1]["content"]
        if "shopper questions" in sys_:
            return json.dumps({"questions": ["Does it keep its suction over many months?", "short", "Is it loud when running at night?"]})
        n = user.count("### ITEM")
        return json.dumps({"verdicts": ["Reviewers report lost suction after several months of regular use."] * n})
    return MockLLM(h)


def test_split_products_holds_out_test_set():
    assert split_products(["a", "b", "c"], ["b"]) == ["a", "c"]


def test_propose_questions_filters_junk():
    df = make_corpus(1, 60)
    qs = propose_questions(llm_script(), df, 5)
    assert qs == ["Does it keep its suction over many months?", "Is it loud when running at night?"]


def test_distill_batches_and_aligns():
    llm = llm_script()
    out = distill_verdicts(llm, ["a", "b", "c", "d", "e"], batch=2)
    assert len(out) == 5 and all(out) and llm.calls == 3


def test_distill_marks_failed_batch_none():
    out = distill_verdicts(MockLLM(lambda m: "garbage"), ["a", "b"], batch=2)
    assert out == [None, None]


def test_filters():
    assert passes_filters("Reviewers report lost suction after several months of use.")
    assert not passes_filters("As an AI I cannot say anything about it at all today")
    assert not passes_filters("Too short.") and not passes_filters(None) and not passes_filters("word " * 100)


def test_build_pairs_never_touches_test_products(tmp_path):
    df = make_corpus(3, 60)
    idx = ReviewIndex(df, HashEmbedder())
    train = split_products(idx.products, ["P2"])
    pairs = build_pairs(idx, llm_script(), train, questions_per_product=5, log=lambda *_: None)
    assert pairs and {p["product_id"] for p in pairs} == {"P0", "P1"}
    assert all(p["input"].startswith("reviews:") and p["verdict"] for p in pairs)
    save_jsonl(pairs, tmp_path / "p.jsonl"); assert load_jsonl(tmp_path / "p.jsonl") == pairs
    export_spotcheck(pairs, tmp_path / "s.csv", n=3)
    assert (tmp_path / "s.csv").read_text().startswith("product_id,question,input,verdict,faithful_y_n")
