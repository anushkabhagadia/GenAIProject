# Honest Second Opinion (HSO)

A buyer-side shopping assistant that answers product questions **only from real customer reviews**, shows **how strong the
evidence is** (how many reviewers mention a point, early vs later reviewers) and surfaces **rare-but-serious dealbreakers**
that star ratings hide.

APANPS5560 Applied Generative AI, Columbia University - Afeefah Moazzam, Anushka Bhagadia.

## What it does

- **Ask**: a cited answer built from the product's own reviews, with a mechanical check that every quoted phrase appears word-for-word in the cited review. If the reviews do not cover the question, it says so instead of guessing.
- **Evidence counts**: "27 of 228 reviewers mention *worth the money* (early 15/114, later 12/114)".
- **Dealbreaker check**: flags rare but serious complaints (total failure, safety hazards) even when the average rating is high.
- **Short verdict**: a short answer from one of three generators (LSTM encoder-decoder, fine-tuned GPT-2, Gemini) fed identical retrieved reviews.
- **Compare**: two or three products side by side on one question.

## Results (50 held-out questions, 10 held-out products)

Automated judge scores are on a 1-5 scale. The judge is the same model family as the LLM generator, so self-preference is possible.

| Eval | Result |
|---|---|
| 1. Generators (faithfulness) | RNN 1.00, GPT-2 1.58, Gemini LLM 4.94 |
| 2. Systems (faithfulness) | Full HSO 4.36, plain RAG 4.96, plain LLM 1.28. Full HSO minus plain RAG: -0.60 (95% CI -0.94 to -0.30) |
| 3. Human faithfulness (0-1, 40 sentences per system) | Full HSO 0.79, plain RAG 0.87, plain LLM 0.32; 60% exact agreement and kappa 0.34 on 20 shared sentences |
| 4b. Dealbreaker recall | 16 of 18 gold complaints (88.9%); gold built by keyword screening, so likely optimistic; 52 extra flags unreviewed |
| 4. Evidence counts vs 15 hand-counted claims | Pearson r = 0.81, mean absolute error 1.67 reviews, within one review on 11 of 15 |

Plain RAG scored higher than full HSO on the automated judge. The judge only sees the retrieved passages, not HSO's evidence counts, so it may penalise correct aggregate claims it cannot check; the human labels (AI-assisted or AI-checked, see results/README.md) give a partial check. Human faithfulness, agreement and dealbreaker recall are in `results/README.md` and the report. Raw outputs are in `results/`.

## Run the app (Docker)

You need Docker Desktop and a Gemini API key (`GEMINI_API_KEY`). The corpus and model checkpoints are not committed (too large); they are produced by notebooks 01-04 and kept on the team Drive. Put them here before starting:

```
data/corpus.parquet            review corpus (notebook 01)
data/llm_cache.sqlite          optional: saved LLM answers, makes repeated questions instant
models/rnn-verdict.pt          trained LSTM (notebook 04)
models/gpt2-verdict/           fine-tuned GPT-2 folder (notebook 04); files directly inside
```

```bash
# optional, once: give every product a readable name inferred from its reviews (about 2 minutes)
docker compose run --rm hso python -m hso.names

# start the service (Linux/macOS)
export GEMINI_API_KEY=...
docker compose up --build
# Windows PowerShell:   $env:GEMINI_API_KEY="..."; docker compose up --build
```

Open <http://localhost:8000>. Startup takes about four minutes because the review embedding index is rebuilt in memory each time; wait for `Application startup complete`. The first uncached question takes 20-45 seconds (several Gemini calls), repeats take about a second. `/health` reports the number of products and which generators loaded. Routes: `/ask`, `/verdict`, `/compare`, `/products`, `/health`.

Without Docker: `pip install -r requirements.txt && pip install -e .`, then `uvicorn hso.api:create_default_app --factory`.

## Reproduce the experiments

1. `pip install -r requirements.txt && pip install -e . && pytest` runs 68 tests on synthetic reviews (no network or GPU).
2. In Colab, clone this repo, add the secret `GEMINI_API_KEY` (notebook access on) and run notebooks 01 to 05 in order. Evaluation details and the human-labelling protocol are in `EVALUATION.md`.

The Gemini free tier allows 15 requests per minute and 500 per day per project, so the full evaluation was split across runs; results are cached in `llm_cache.sqlite` so finished calls are not repeated.

## Layout

```
src/hso/
  config.py        every knob in one dataclass
  llm.py           Gemini (OpenAI-compatible) client: sqlite cache, throttle, retry; MockLLM for tests
  data.py          stream Amazon Reviews 2023 -> clean table, early/late labels, short/duplicate down-weighting
  retrieval.py     sentence embeddings + one exact FAISS index per product
  evidence.py      "41 of 380 mention X (early a/b, late c/d)": similarity prefilter + LLM claim tagger
  dealbreakers.py  regex + negation guard (+ optional embedding recall, LLM confirm); fails closed
  rag.py           cited answers + mechanical quote/citation verification; plain-RAG and no-reviews baselines
  compare.py       /compare: step-by-step prompt over per-product fact tables
  generators.py    RNN (LSTM enc-dec) | GPT-2 (full or LoRA, loss on verdict tokens) | LLM API - identical input
  distill.py       LLM-written (reviews -> verdict) pairs, product-level train/test split, spot-check export
  evaluation.py    faithfulness sheet, count accuracy, dealbreaker recall, LLM judge, bootstrap CIs
  names.py         one-off: readable product names inferred from reviews (python -m hso.names)
  api.py + static/ FastAPI service and the one-page web interface (Ask / Compare tabs)
  synth.py         synthetic reviews with planted ground truth (tests only)
notebooks/         01 data+retrieval | 02 distill pairs | 03 evidence+dealbreakers | 04 train generators | 05 assistant+eval
results/           evaluation outputs (see results/README.md)
tests/             68 tests, no network or GPU needed
```

## Design decisions

1. **Early vs late = split at each product's median review date.** Amazon gives the review date, not the purchase date, so "late" means written long after launch, not long ownership.
2. **All three generators see the same input**: top-5 retrieved passages plus the question. Evidence counts and dealbreakers are not given to them, so the comparison isolates the model.
3. **Dealbreakers fail closed**: an unparseable LLM confirmation means not reported. Keyword lists live in `dealbreakers.PATTERNS`; "Fire TV/tablet" is masked so Amazon's Fire products do not trigger fire hazards.
4. Reviews are **down-weighted, never deleted or called fake**.
5. **Judge caveat**: the judge is Gemini, which is also one generator, so human labels are the primary faithfulness check.

## Known limitations

- Only about 120 sampled sentences were human-labelled by two annotators; the 15 gold count claims were drafted with AI assistance and spot-checked, and the system tended to overcount.
- The dealbreaker gold list has 18 complaints (17 total failures, 1 safety hazard) found by keyword screening, AI-assisted shortlisting and manual checking, so the 88.9% recall (16 of 18) is probably optimistic; the 52 extra flags were not reviewed.
- Citation and quote checks prove the text exists in the cited review, not that it supports the claim.
- The early/late trend wording assumes a complaint (a drop in mentions reads as "improves"). The web interface shows neutral wording ("mentioned more or less in later reviews") but generated text can still use the old wording.
- Product names in the interface are inferred from reviews by the LLM; the corpus stores only Amazon IDs.
- The embedding index is rebuilt on every start (about four minutes); saving it to disk would remove the wait.
- Thresholds (`sim_prefilter`, `min_score`, dealbreaker `embed_threshold`) were not tuned beyond the held-out runs reported here.
- Results come from one Gemini free-tier model and a limited review sample; API latency was not benchmarked because of caching.

## Verified

68 unit tests pass. The Docker image builds and runs on Windows (Docker 27.4, Compose 2.31): `/health` returned 121 products with the GPT-2, LLM and RNN generators loaded, and the web interface answered Ask, Short verdict and Compare queries. That run found and fixed a SQLite thread-safety bug in the LLM cache.
