# Evaluation outputs

Raw outputs of the 50-question evaluation (50 held-out questions, 10 held-out products, Gemini `gemini-3.5-flash-lite`).

| File | Contents |
|---|---|
| `eval1_generators.csv` | Eval 1: RNN vs GPT-2 vs Gemini verdicts on identical retrieved inputs, with judge faithfulness and readability, parameters and latency (150 rows) |
| `eval2_systems.csv` | Eval 2: full HSO vs plain RAG vs plain LLM answers, with citation counts, quote support and judge scores (150 rows) |
| `eval4_evidence_counts.csv` | Eval 4: system evidence counts vs 15 hand-counted claims |

Summary: faithfulness (1-5) RNN 1.00, GPT-2 1.58, LLM 4.94; full HSO 4.36, plain RAG 4.96, plain LLM 1.28; evidence counts r = 0.81, mean absolute error 1.67.

Cached API latency in Eval 1 is not a valid benchmark.

## Gold labels and human validation

| Item | Status |
|---|---|
| `gold_counts.json` (15 claims) | TBD: add file |
| `gold_dealbreakers.json` (18 serious complaints) | TBD: add file |
| Human faithfulness sheets (120 sentences, 20 shared) | TBD: add labelled files, agreement and kappa |
| Dealbreaker recall / extra flags | TBD: fill from notebook 05 |
