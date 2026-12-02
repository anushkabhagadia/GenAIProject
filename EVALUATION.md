# Honest Second Opinion — Evaluation guide

APANPS5560 · Applied Generative AI · Fall 2026

**Status:** pilot experiments completed; full held-out evaluation and real-data validation of the revised evaluation code pending. This guide describes the proposed final workflow, not a claim that all steps have been completed.

## 1. Evaluation inputs

Use the original corpus and trained checkpoints from the shared working directory. In Colab, `WORK` must point to the directory containing these artifacts, not the repository's `src/hso` package.

| Artifact | Purpose |
| --- | --- |
| `corpus.parquet` | Review corpus |
| `test_products.json` | Frozen held-out product IDs |
| `test_questions.jsonl` | 50 unique questions, five per held-out product |
| `rnn-verdict.pt` | Trained LSTM checkpoint |
| `gpt2-verdict/` | Fine-tuned GPT-2 checkpoint and tokenizer |
| `llm_cache.sqlite` | Optional existing LLM response cache |
| `gold_counts.json` | Independently annotated claim counts (Eval 4) |
| `gold_dealbreakers.json` | Independently annotated serious complaints (Eval 4) |

Before evaluation, confirm that all question product IDs belong to the frozen test set and that none were used for distillation. Review and approve the drafted questions before freezing them. The saved pilot included placeholder questions and is not a substitute for the held-out evaluation. Keep API keys in Colab secrets (`GROQ_API_KEY`); never commit keys or private data.

## 2. Reproduce the notebook evaluation

1. Open `notebooks/05_assistant_and_evaluation.ipynb` in Colab. Mount Drive and set `WORK` to the actual artifact directory.
2. Until the evaluation branch is merged, clone `evaluation-improvements` in the notebook setup rather than `main` (add `-b evaluation-improvements` to the existing `git clone` arguments). Restart the runtime if stale modules were imported. Verify the branch and the available files before proceeding.
3. Use the configured Groq model `openai/gpt-oss-120b`. Run the setup and loading cells, then start with `N_Q = 5`. Run cells individually and monitor uncached token usage. Preserve any original results before overwriting CSVs.
4. Eval 1 compares RNN, GPT-2 and LLM generators on identical retrieved inputs. Record faithfulness, readability, parameter counts and latency. Cached latency is not comparable with uncached model inference.
5. Eval 2 compares full HSO, plain RAG and plain LLM. Record faithfulness, readability, citation validity, quote support and paired bootstrap intervals. Retain the original raw-review-only scores as a separate baseline.
6. After the pilot works, set `N_Q = None` and rerun Eval 1 and Eval 2 on the frozen question set. The notebook uses the same test set for both. Keep results under versioned filenames or separate run directories and record the commit, configuration and sample size.
7. Export Eval 3 using the revised code below. Run Eval 4 only after gold annotations exist.

### Revised Eval 3 export

After `sys_res` has been produced by the revised Eval 2:

```python
texts = corpus.set_index('review_id').text.to_dict()
answers = [(r.id, r.system, r.answer) for r in sys_res.itertuples()]
contexts = sys_res.drop_duplicates('id').set_index('id')['reference_context'].to_dict()
n = faithfulness_sheet(
    answers, texts, WORK / 'faithfulness_sheet.csv',
    context_by_question=contexts,
)
print(n, 'sentences to label')
```

## 3. Evaluation changes on `evaluation-improvements`

| Commit | Change |
| --- | --- |
| `e75e5b3` | Shared judge reference context includes computed evidence and dealbreakers, explicitly labelled unverified. |
| `33fb3e3` | Optional reference context for the human faithfulness sheet. |
| `e09368a` | Preserve `reference_context` in evaluation results for downstream annotation. |
| `fecbf29` | Reproducible stratified sampling and reviewer allocation, with unit tests. |

All three systems receive the same expanded judge context. Computed evidence is **not independent ground truth**: consistency with computed claims and factual support from raw reviews are distinct. Report revised scores as diagnostic results; retain the original judge protocol for comparison and validate aggregate claims independently. Do not interpret a score increase alone as improved system accuracy.

## 4. Sample and distribute human annotations

Run from the repository root, substituting the actual working-directory path:

```bash
python scripts/sample_faithfulness.py \
  /path/to/hso/faithfulness_sheet.csv \
  /path/to/hso/test_questions.jsonl \
  /path/to/hso/annotation_sample \
  --seed 42
```

The output directory must not already exist. The script uses the standard library only. It selects up to 40 nonblank rows per system, prioritizing distinct questions, and then fills remaining slots without replacement. If any system has fewer than 40 available rows, it samples fewer rather than duplicating rows.

| System | Afeefah only | Anushka only | Shared |
| --- | ---: | ---: | ---: |
| Full HSO | 17 | 16 | 7 |
| Plain RAG | 16 | 17 | 7 |
| Plain LLM | 17 | 17 | 6 |
| Total | 50 | 50 | 20 |

The target is 120 distinct rows, 70 annotations per reviewer including 20 shared rows. These are proposed targets; report actual achieved counts and question coverage. Outputs:

- `sample_key.csv`: row IDs, system and assignment; keep separate during independent annotation.
- `afeefah_labels.csv` and `anushka_labels.csv`: reviewer-specific files without explicit system labels. Answer wording may still reveal the system.
- `sampling_summary.json`: seed, achieved allocation and question coverage.

## 5. Human scoring and gold labels

Independently mark `supported(y/n/partial)` as `y` (1), `partial` (0.5), or `n` (0). Judge factual claims against actual review evidence. For a nonfactual sentence or an aggregate that cannot yet be verified, leave the label blank and explain why in `notes`; do not treat missing evidence as proof of falsity. Resolve uncertain claims with raw corpus reviews. Record excluded/unresolved counts and reasons by system.

Join the two files on `row_id` and compute exact agreement on shared, independently scored rows before adjudication. Optionally report weighted Cohen's kappa with the overlap size. After resolving disagreements, count each unique row once and report the mean score and number of scored rows per system; do not treat the sample as a census of all answers. Keep the original labels. The existing sampling script allocates rows but does not merge or adjudicate completed annotations automatically.

For Eval 4, independently read relevant product reviews for approximately 20 frozen claims and count supporting reviews once per review. Inspect the full product review pool rather than only the model's retrieved candidates. Use the notebook's expected JSON formats:

```json
[{"product_id":"PRODUCT_ID","claim":"CLAIM_TEXT","manual_count":0}]
```

```json
[{"product_id":"PRODUCT_ID","review_id":"REVIEW_ID","category":"CATEGORY"}]
```

These are schema examples, not actual annotations. Use the implemented complaint category names and document the review scope. Report count MAE and exact-match rate, plus dealbreaker recall on the manually inspected scope. Inspect additional flags to establish precision; unreviewed flags are not automatically false positives. The current recall implementation checks review IDs; category-level agreement requires a separate check. Export the gold files to `WORK`, then run the notebook's Eval 4 cells.

## 6. Tests and validation

From the repository root, in the project environment:

```bash
PYTHONPATH=src python -m pytest tests/test_sample_faithfulness.py -v
PYTHONPATH=src python -m pytest -q
```

Five sampling unit tests passed locally on the branch. Earlier evaluation regression tests passed individually, but a pre-existing evidence-count metric test failed; investigate it before declaring the whole suite green. Real-data integration, full suite status and deployment on the instructor's machine remain to be verified. Do not merge solely on the basis of synthetic tests.

## 7. Reporting checklist

- Preserve the five-question pilot as preliminary: generator faithfulness RNN 1.0, GPT-2 1.6, LLM 4.6; system faithfulness full 2.2, plain RAG 4.8, plain LLM 1.2 (all on a 1–5 scale).
- Report the final held-out sample size, human labels, agreement, evidence-count error and dealbreaker metrics only after completion.
- Discuss small training set (89 training pairs, 10 validation pairs), LLM judge self-preference, caching, literal claim matching, and review-date splits (not ownership duration).
- Verify Docker/FastAPI endpoints and document how to access required data/model artifacts without exposing secrets.
- Update the report with final results and limitations. Confirm the instructor's final submission requirements and review the branch before merging.

Source: saved outputs and code in notebooks 01–05; evaluation branch changes listed above. Pilot metrics are from notebook 05, before revised evaluation validation.
