"""FastAPI service: /ask, /verdict, /compare (+ /products, /health and a one-page UI at /)."""
from __future__ import annotations

import json
import os
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from .compare import compare as run_compare
from .rag import Assistant

STATIC = Path(__file__).parent / "static"


class AskReq(BaseModel):
    question: str = Field(min_length=3, max_length=500)
    product_id: str
    mode: str = Field("full", pattern="^(full|plain_rag)$")


class VerdictReq(BaseModel):
    question: str = Field(min_length=3, max_length=500)
    product_id: str
    generator: str = "llm"


class CompareReq(BaseModel):
    question: str = Field(min_length=3, max_length=500)
    product_ids: list[str] = Field(min_length=2, max_length=3)
    names: dict[str, str] | None = None


def create_app(assistant: Assistant, generators: dict | None = None, names: dict[str, str] | None = None) -> FastAPI:
    app = FastAPI(title="Honest Second Opinion", version="0.1.0")
    generators = generators or {}
    names = names or {}

    def need(pid: str):
        if pid not in assistant.index.products:
            raise HTTPException(404, f"unknown product_id '{pid}'")

    @app.get("/health")
    def health():
        return {"status": "ok", "products": len(assistant.index.products), "generators": sorted(generators)}

    @app.get("/products")
    def products():
        c = assistant.index.corpus.groupby("product_id").agg(reviews=("rating", "size"), mean_rating=("rating", "mean")).round(2)
        return [dict(product_id=p, name=names.get(p, p), **r) for p, r in c.iterrows()]

    @app.post("/ask")
    def ask(req: AskReq):
        need(req.product_id)
        return assistant.ask(req.question, req.product_id, req.mode).to_dict()

    @app.post("/verdict")
    def verdict(req: VerdictReq):
        need(req.product_id)
        if req.generator not in generators:
            raise HTTPException(400, f"generator must be one of {sorted(generators)}")
        return assistant.verdict(req.question, req.product_id, generators[req.generator])

    @app.post("/compare")
    def compare(req: CompareReq):
        for p in req.product_ids:
            need(p)
        return run_compare(assistant, req.question, req.product_ids, {**names, **(req.names or {})})

    @app.get("/", include_in_schema=False)
    def ui():
        return FileResponse(STATIC / "index.html")

    return app


def create_default_app() -> FastAPI:
    """Wire real components from environment variables. Run: uvicorn hso.api:create_default_app --factory"""
    from .config import Config
    from .data import load_corpus
    from .dealbreakers import LLMConfirmer
    from .evidence import LLMTagger
    from .generators import GPT2Generator, LLMGenerator, RNNGenerator
    from .llm import GeminiLLM
    from .retrieval import ReviewIndex, SentenceEmbedder

    cfg = Config()
    corpus_path = Path(os.getenv("HSO_CORPUS", "data/corpus.parquet"))
    corpus = load_corpus(corpus_path)
    names_path = Path(os.getenv("HSO_NAMES", str(corpus_path.parent / "product_names.json")))
    names = json.loads(names_path.read_text(encoding="utf-8")) if names_path.exists() else {}
    llm = GeminiLLM(cfg)
    index = ReviewIndex(corpus, SentenceEmbedder(cfg.embed_model), cfg)
    assistant = Assistant(index, llm, LLMTagger(llm), LLMConfirmer(llm), cfg)
    gens = {"llm": LLMGenerator(llm)}
    if Path(cfg.gpt2_ckpt).exists():
        gens["gpt2"] = GPT2Generator.load(cfg.gpt2_ckpt)
    if Path(cfg.rnn_ckpt).exists():
        gens["rnn"] = RNNGenerator.load(cfg.rnn_ckpt)
    return create_app(assistant, gens, names)
