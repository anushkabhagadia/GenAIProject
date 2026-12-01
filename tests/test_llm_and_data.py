import json
from types import SimpleNamespace

import pandas as pd
import pytest

from hso.config import Config
from hso.data import build_corpus, corpus_stats, load_corpus, save_corpus
from hso.llm import GeminiLLM


class FakeCompletions:
    def __init__(self, fail_first=0, reject_json_mode=False):
        self.n, self.fail_first, self.reject_json_mode = 0, fail_first, reject_json_mode

    def create(self, **kw):
        self.n += 1
        if self.n <= self.fail_first:
            raise RuntimeError("429 rate limited")
        if self.reject_json_mode and "response_format" in kw:
            raise RuntimeError("response_format not supported")
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=f"answer-{self.n}"))])


def make_llm(tmp_path, monkeypatch, **kw):
    monkeypatch.setattr("time.sleep", lambda s: None)
    cfg = Config(llm_cache_path=tmp_path / "c.sqlite", llm_min_interval_s=0)
    llm = GeminiLLM(cfg, api_key="fake")
    llm.client = SimpleNamespace(chat=SimpleNamespace(completions=FakeCompletions(**kw)))
    return llm


def test_cache_hit_avoids_second_call(tmp_path, monkeypatch):
    llm = make_llm(tmp_path, monkeypatch)
    m = [{"role": "user", "content": "hi"}]
    assert llm.chat(m) == llm.chat(m) == "answer-1"
    assert llm.calls == 1 and llm.cache_hits == 1
    assert llm.chat([{"role": "user", "content": "different"}]) == "answer-2"


def test_cache_persists_across_instances(tmp_path, monkeypatch):
    m = [{"role": "user", "content": "hi"}]
    make_llm(tmp_path, monkeypatch).chat(m)
    again = make_llm(tmp_path, monkeypatch)
    assert again.chat(m) == "answer-1" and again.calls == 0


def test_retries_transient_errors(tmp_path, monkeypatch):
    llm = make_llm(tmp_path, monkeypatch, fail_first=2)
    assert llm.chat([{"role": "user", "content": "x"}]) == "answer-3"


def test_json_mode_falls_back_when_unsupported(tmp_path, monkeypatch):
    llm = make_llm(tmp_path, monkeypatch, reject_json_mode=True)
    assert llm.chat([{"role": "user", "content": "x"}], json_mode=True).startswith("answer")


def test_missing_key_is_a_clear_error(tmp_path, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(ValueError, match="GEMINI_API_KEY"):
        GeminiLLM(Config(llm_cache_path=tmp_path / "c.sqlite"))


def _records():
    rec = []
    for p, n in (("A", 6), ("B", 6), ("C", 2)):
        for i in range(n):
            rec.append(dict(parent_asin=p, user_id=f"{p}{i}", rating=5 - i % 3, title="t", text=f"Review {i} for {p}<br />good stuff here",
                            timestamp=1_600_000_000_000 + i * 86_400_000 * 30, verified_purchase=True, helpful_vote=i))
    rec.append(dict(parent_asin="A", user_id="dup", text=""))  # empty text dropped
    return rec


def test_build_corpus_end_to_end_offline(tmp_path):
    cfg = Config(min_reviews_per_product=5, target_reviews=100)
    df = build_corpus(cfg, records=_records())
    assert set(df.product_id) == {"A", "B"} and len(df) == 12      # C has too few reviews; empty text dropped
    assert df.review_id.is_unique and {"period", "weight", "n_words"} <= set(df.columns)
    assert "<br" not in " ".join(df.text) and df.period.value_counts().to_dict() == {"early": 6, "late": 6}
    save_corpus(df, tmp_path / "c.parquet")
    assert load_corpus(tmp_path / "c.parquet").equals(df)
    assert corpus_stats(df)["products"] == 2


def test_build_corpus_target_caps_products():
    cfg = Config(min_reviews_per_product=5, target_reviews=5)
    assert df_products(build_corpus(cfg, records=_records())) == 1


def df_products(df):
    return df.product_id.nunique()
