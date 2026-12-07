# Evaluation outputs

Raw outputs of the 50-question evaluation (50 held-out questions, 10 held-out products, Gemini `gemini-3.5-flash-lite`).

| File | Contents |
|---|---|
| `eval1_generators.csv` | Eval 1: RNN vs GPT-2 vs Gemini verdicts on identical retrieved inputs, with judge faithfulness and readability, parameters and latency (150 rows) |
| `eval2_systems.csv` | Eval 2: full HSO vs plain RAG vs plain LLM answers, with citation counts, quote support and judge scores (150 rows) |
| `eval3_human_faithfulness.json` | Eval 3: summary of the human faithfulness labels (scores per system, agreement, kappa) |
| `eval4_evidence_counts.csv` | Eval 4: system evidence counts vs 15 hand-counted claims |
| `eval4_dealbreakers.json` | Eval 4: dealbreaker recall against the 18-complaint gold list, missed complaints and number of extra flags |

Cached API latency in Eval 1 is not a valid benchmark.

## Summary

| Evaluation | Result |
|---|---|
| Judge faithfulness, generators (1-5) | RNN 1.00, GPT-2 1.58, LLM 4.94 |
| Judge faithfulness, systems (1-5) | Full HSO 4.36, plain RAG 4.96, plain LLM 1.28 |
| Human faithfulness, systems (0-1) | Full HSO 0.79, plain RAG 0.87, plain LLM 0.32 (40 sentences each; overall 0.66) |
| Human agreement on 20 shared sentences | 60% exact agreement, Cohen's kappa 0.34, linear-weighted kappa 0.49 |
| Evidence counts vs 15 gold claims | Pearson r = 0.81, mean absolute error 1.67, within one review on 11 of 15 |
| Dealbreaker recall | 16 of 18 gold complaints (88.9%); 2 missed (both total failure); 52 extra flags not yet reviewed |

## Gold labels and human validation files

| File | Contents |
|---|---|
| `gold_counts.json` | 15 hand-counted claims for Eval 4 (counts drafted with AI assistance, spot-checked by a team member) |
| `gold_dealbreakers.json` | 18 serious complaints (17 total failure, 1 safety hazard) for the dealbreaker recall check. Built by keyword screening (55 candidate reviews), AI-assisted shortlisting and manual verification against the original reviews |
| `human_faithfulness_sample_120.xlsx` | The 120 sampled sentences (40 per system) with Anushka's labels and notes; 70 assigned to each author, 20 shared |
| `afeefah_labels_final.csv` | Afeefah's 70 labels (y / partial / n) with notes |

Scoring: y = 1, partial = 0.5, n = 0; the 20 shared sentences are averaged per sentence.

**Provenance and caveats.** Both annotators used AI help: Anushka labelled her 70 sentences herself and then had them checked by AI assistants, revising where she agreed; Afeefah's labels were AI-assisted and then reviewed by her. Annotators also saw additional reference reviews retrieved after the answers were generated, so the labels check support against the corpus, not strict grounding in the original retrieved context. Agreement is therefore between a human and an AI-assisted annotator, and the 20-sentence overlap is small. The 52 extra dealbreaker flags have not been reviewed, so precision is unknown. Because the gold candidates came from keyword screening, which resembles the system's own keyword-based detector, dealbreaker recall is probably optimistic.
