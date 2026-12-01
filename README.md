# Honest Second Opinion

Buyer-side shopping assistant: answers product questions **only from real customer reviews**, shows **how strong the evidence is**
(early vs late reviewers), and surfaces **rare-but-serious dealbreakers** that star ratings hide.
APANPS5560 Applied Generative AI - Afeefah Moazzam, Anushka Bhagadia.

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
  api.py + static/ FastAPI /ask /verdict /compare /products /health and a one-page UI at /
  synth.py         synthetic reviews with planted ground truth (tests only)
notebooks/         01 data+retrieval | 02 distill pairs | 03 evidence+dealbreakers | 04 train generators | 05 assistant+eval
tests/             61 tests, no network/GPU needed (pytest)
```

## Run
```bash
pip install -r requirements.txt && pip install -e . && pytest          # logic checks on synthetic reviews
# Colab: put the repo at /content/honest-second-opinion, add secret GEMINI_API_KEY, run notebooks 01 -> 05
export GEMINI_API_KEY=...; docker compose up --build                   # serve (needs data/corpus.parquet, models/)
```

## Order of work (differs slightly from the proposal's timeline)
The RNN baseline (Module 7) needs training pairs, and the pairs need retrieval + an LLM. So:
**01 data/retrieval -> 02 distill pairs -> 04 RNN baseline** (Module 7) | **03 evidence + dealbreakers + test set** (Module 8) |
**04 GPT-2** (Module 9) | **05 assistant, compare, evaluation** (Modules 10-12) | API/Docker/UI/report (Module 13).

## Suggested split
| | Afeefah | Anushka |
|---|---|---|
| Build | data, retrieval, evidence counts, dealbreakers, gold counts + gold dealbreakers | distillation, RNN/GPT-2/LoRA, API, Docker, UI |
| Shared by hand | write 25 test questions each; label ~50 pair spot-checks each; label faithfulness sheet (overlap ~10 rows to report agreement) | |

## Decisions I made that you should confirm
1. **Early vs late = split at each product's median review date** (`early_late_split="median"`). Amazon gives review date, not purchase date, so "late" means "written long after launch". Alternative: `"days"` (first 180 days = early).
2. **All three generators see the same input**: top-5 retrieved passages + question. Evidence counts/dealbreakers are *not* given to the generators, so the comparison isolates the model.
3. **Judge is Gemini, and Gemini is also one of the generators** -> self-preference risk. The human faithfulness check is the primary metric; the judge is secondary and should be calibrated on ~30 human-labelled rows (`judge_agreement`).
4. **Dealbreakers fail closed**: an unparseable LLM confirmation = not reported. Keyword lists live in `dealbreakers.PATTERNS`; "Fire TV/tablet" is masked so Amazon's Fire products don't trigger fire hazards.
5. Reviews are **down-weighted, never deleted or called fake**, per the risk section of the proposal.

## What is and is not verified
**Verified here (61 tests):** counting arithmetic against planted truth (41 of 380, early 10 / late 31), early/late split, negation and Fire-brand handling,
citation/quote checker catching fabricated quotes, abstention, plain-RAG baseline, API routes/validation, distillation batching and test-product holdout,
LLM cache/retry, RNN and GPT-2 (tiny random model) training with prompt-masked loss, LoRA trainable-parameter fraction, evaluation metrics and bootstrap.

**NOT verified - first things to check on Colab:**
- `data.stream_raw_reviews`: the Hub repo is a loading script that `datasets>=4` rejects; I stream `raw/review_categories/Electronics.jsonl` via `HfFileSystem`. The path and the "first N lines contain products with 100+ reviews" assumption are untested. If product yield is low, raise `scan_lines` or use a smaller category.
- Real Gemini calls: model name (`gemini-2.5-flash`), JSON mode, and free-tier request limits (distillation batches 4 items/request; check your quota before scaling to thousands of pairs).
- `SentenceEmbedder` (MiniLM) and real GPT-2 weights; fine-tuning quality; the thresholds (`sim_prefilter=0.30`, `min_score=0.20`, dealbreaker `embed_threshold=0.45`) were never tuned on real data.
- Dockerfile (no Docker daemon in the build environment), the browser UI, and the notebooks inside Colab.
- Claim-tagger accuracy and prefilter recall: this is what your 20 manual-count claims measure.
