import json
import pytest
from fastapi.testclient import TestClient

from hso.api import create_app
from hso.config import Config
from hso.generators import LLMGenerator
from hso.llm import MockLLM
from hso.rag import Assistant
from hso.retrieval import HashEmbedder, ReviewIndex
from hso.synth import make_corpus
from tests.test_core import KeywordTagger
from tests.test_rag import scripted_llm


@pytest.fixture(scope="module")
def client():
    df = make_corpus(3, 120); cfg = Config(sim_prefilter=0.05)
    llm = scripted_llm()
    a = Assistant(ReviewIndex(df, HashEmbedder(), cfg), llm, KeywordTagger(), cfg=cfg, min_score=0.05)
    return TestClient(create_app(a, {"llm": LLMGenerator(MockLLM(lambda m: "Reviewers report suction fades."))}, {"P0": "Vac A"}))


def test_health_and_products(client):
    assert client.get("/health").json() == {"status": "ok", "products": 3, "generators": ["llm"]}
    p = client.get("/products").json()
    assert {x["product_id"] for x in p} == {"P0", "P1", "P2"} and p[0]["name"] == "Vac A"


def test_ask(client):
    r = client.post("/ask", json={"question": "Does it lose suction?", "product_id": "P0"})
    assert r.status_code == 200
    j = r.json(); assert j["evidence"] and j["audit"]["n_invalid"] == 1 and j["abstained"] is False


def test_ask_validation_and_404(client):
    assert client.post("/ask", json={"question": "hi", "product_id": "P0"}).status_code == 422
    assert client.post("/ask", json={"question": "Does it lose suction?", "product_id": "NOPE"}).status_code == 404
    assert client.post("/ask", json={"question": "Does it lose suction?", "product_id": "P0", "mode": "x"}).status_code == 422


def test_verdict(client):
    r = client.post("/verdict", json={"question": "Does it lose suction?", "product_id": "P1", "generator": "llm"})
    assert r.status_code == 200 and r.json()["verdict"].startswith("Reviewers")
    assert client.post("/verdict", json={"question": "Does it lose suction?", "product_id": "P1", "generator": "gpt9"}).status_code == 400


def test_compare(client):
    r = client.post("/compare", json={"question": "Which keeps suction longer?", "product_ids": ["P0", "P1"]})
    assert r.status_code == 200 and set(r.json()["products"]) == {"Vac A", "P1"}
    assert client.post("/compare", json={"question": "Which keeps suction longer?", "product_ids": ["P0"]}).status_code == 422
    assert client.post("/compare", json={"question": "Which keeps suction longer?", "product_ids": ["P0", "ZZ"]}).status_code == 404


def test_ui_served(client):
    r = client.get("/")
    assert r.status_code == 200 and "Honest Second Opinion" in r.text
