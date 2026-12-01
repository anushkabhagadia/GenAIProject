"""Regenerates notebooks/*.ipynb. Edit here, not in the .ipynb files, so diffs stay readable."""
import nbformat as nbf
from pathlib import Path

SETUP = '''# --- Colab setup (run once per session) ---------------------------------------------------
import os, sys, subprocess
from pathlib import Path
IN_COLAB = "google.colab" in sys.modules or Path("/content").exists()
if IN_COLAB:
    from google.colab import drive
    drive.mount("/content/drive")
    WORK = Path("/content/drive/MyDrive/hso"); WORK.mkdir(parents=True, exist_ok=True)   # persists across sessions
    REPO = Path("/content/honest-second-opinion")
    if not REPO.exists():
        # EITHER: !git clone https://github.com/<your-user>/honest-second-opinion {REPO}
        # OR:     unzip the repo into /content/honest-second-opinion
        raise SystemExit("Put the repo at /content/honest-second-opinion (see comment above), then re-run.")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "faiss-cpu", "sentence-transformers", "openai", "peft", "pyarrow"], check=True)
else:
    WORK, REPO = Path("data"), Path("..")
sys.path.insert(0, str(REPO / "src"))
os.environ["HSO_CACHE"] = str(WORK / "llm_cache.sqlite")   # LLM answers are cached on Drive: reruns are free
from hso.config import Config
cfg = Config(data_dir=WORK)
print("work dir:", WORK)'''

def nb(name, cells):
    n = nbf.v4.new_notebook()
    n.cells = [nbf.v4.new_markdown_cell(c[1]) if c[0] == "md" else nbf.v4.new_code_cell(c[1]) for c in cells]
    n.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    nbf.write(n, Path("notebooks") / name)

GEMINI_NOTE = ("**API key:** Colab left sidebar -> key icon -> add secret `GEMINI_API_KEY` -> turn **Notebook access ON**. "
               "Never paste a key into a cell.")

nb("01_data_and_retrieval.ipynb", [
 ("md", "# 01 - Data and retrieval  (milestone: Module 7)\nStream Amazon Reviews 2023, pick products with 100+ reviews, label early/late, down-weight junk, build the per-product FAISS index.\n\n"
        "**Runtime:** CPU is fine. A GPU only speeds up embedding."),
 ("code", SETUP),
 ("md", "## Build the corpus\nThe Hub repo uses a loading script that `datasets>=4` refuses, so we stream the raw JSONL instead (`hso.data.stream_raw_reviews`). "
        "It scans the first `scan_lines` lines only. **If this cell errors with a path/404, the repo layout changed: fix `RAW_PATH` in `src/hso/data.py`.** "
        "If it says no product has 100+ reviews, raise `scan_lines` or switch `category`."),
 ("code", "from hso.data import build_corpus, corpus_stats, save_corpus\ncfg.scan_lines = 3_000_000\ncorpus = build_corpus(cfg)\nsave_corpus(corpus, WORK / 'corpus.parquet')\ncorpus_stats(corpus)"),
 ("code", "import matplotlib.pyplot as plt\nper = corpus.groupby('product_id').size()\nfig, ax = plt.subplots(1, 3, figsize=(15, 3.5))\nper.hist(bins=40, ax=ax[0]); ax[0].set_title('reviews per product')\ncorpus.rating.value_counts().sort_index().plot.bar(ax=ax[1], title='rating distribution')\ncorpus.n_words.clip(upper=300).hist(bins=50, ax=ax[2]); ax[2].set_title('review length (words, clipped)')\nplt.tight_layout(); plt.show()\nprint('down-weighted (short/duplicate):', f'{(corpus.weight < 1).mean():.1%}')"),
 ("md", "## Index and sanity-check retrieval"),
 ("code", "from hso.retrieval import ReviewIndex, SentenceEmbedder\nindex = ReviewIndex(corpus, SentenceEmbedder(cfg.embed_model), cfg)\npid = corpus.groupby('product_id').size().idxmax()\nfor h in index.search(pid, 'stopped working after a few months', k=5):\n    print(f'{h.score:.2f} [{h.review_id}] ({h.rating:.0f}*, {h.period}) {h.text[:160]}')"),
 ("md", "**Check by eye:** are the top hits actually about the query? If retrieval is poor, nothing downstream can be good. Note 3-5 good and bad queries for the report."),
])

nb("02_distill_pairs.ipynb", [
 ("md", "# 02 - Distill training pairs  (needed by the RNN baseline and GPT-2)\nA large LLM writes short verdicts from retrieved reviews; we filter, hold out the test products, and export a spot-check sheet.\n\n" + GEMINI_NOTE),
 ("code", SETUP),
 ("code", "from hso.data import load_corpus\nfrom hso.retrieval import ReviewIndex, SentenceEmbedder\nfrom hso.llm import GeminiLLM\nfrom hso.evaluation import pick_test_products, product_cards\ncorpus = load_corpus(WORK / 'corpus.parquet')\nindex = ReviewIndex(corpus, SentenceEmbedder(cfg.embed_model), cfg)\nllm = GeminiLLM(cfg)\nllm.chat([{'role':'user','content':'Reply with the word: ready'}], max_tokens=10)"),
 ("md", "## Choose and freeze the 10 test products\nThese never appear in training. **Write their IDs down and commit them.** Then hand-write the 50 test questions (5 per product) using the cards below."),
 ("code", "import json\ntest_products = pick_test_products(corpus, 10, seed=0)\njson.dump(test_products, open(WORK / 'test_products.json', 'w'))\nprint(product_cards(corpus, test_products))"),
 ("md", "## Build pairs\n~5 questions per training product, verdicts batched 4 per request to stay inside free-tier request limits. Start with a small `train_products[:20]` to check quality and quota, then scale up."),
 ("code", "from hso.distill import split_products, build_pairs, save_jsonl, export_spotcheck\ntrain_products = split_products(index.products, test_products)\nprint(len(train_products), 'train products')\npairs = build_pairs(index, llm, train_products[:20], questions_per_product=5)\nprint(len(pairs), 'pairs; LLM calls:', llm.calls, 'cache hits:', llm.cache_hits)\nfor p in pairs[:3]: print(p['question'], '->', p['verdict'], '\\n')"),
 ("code", "# scale up once the sample looks right (re-running is cheap: cached calls cost nothing)\n# pairs = build_pairs(index, llm, train_products, questions_per_product=5)\nsave_jsonl(pairs, WORK / 'pairs.jsonl')\nexport_spotcheck(pairs, WORK / 'pairs_spotcheck.csv', n=100)"),
 ("md", "**Human step:** open `pairs_spotcheck.csv`, mark `faithful_y_n` for ~100 rows (split between you and Anushka). Report the pass rate. If it is below ~90%, tighten the prompt in `hso.generators.VERDICT_RULES` and rebuild before training anything."),
])

nb("03_evidence_and_dealbreakers.ipynb", [
 ("md", "# 03 - Evidence counts and dealbreakers  (milestone: Module 8)\n" + GEMINI_NOTE),
 ("code", SETUP),
 ("code", "from hso.data import load_corpus\nfrom hso.retrieval import ReviewIndex, SentenceEmbedder\nfrom hso.llm import GeminiLLM\nfrom hso.evidence import LLMTagger, count_evidence\nfrom hso.dealbreakers import LLMConfirmer, find_dealbreakers\ncorpus = load_corpus(WORK / 'corpus.parquet')\nindex = ReviewIndex(corpus, SentenceEmbedder(cfg.embed_model), cfg)\nllm = GeminiLLM(cfg); tagger = LLMTagger(llm); confirmer = LLMConfirmer(llm)"),
 ("md", "## Evidence counts on one product\nTry a claim; read the summary; then **read the reviews yourself** for the same claim. That manual count is your ground truth for the evaluation."),
 ("code", "import json\ntest_products = json.load(open(WORK / 'test_products.json'))\npid = test_products[0]\nev = count_evidence(index, pid, 'stopped working after a few months', tagger, cfg)\nprint(ev.summary(), '-', ev.trend())\nprint('unparsed LLM responses:', tagger.n_unparsed)\nfor rid in ev.support_ids[:5]:\n    r = corpus[corpus.review_id == rid].iloc[0]; print(f'[{rid}] ({r.period}) {r.text[:200]}')"),
 ("md", "### Check the prefilter's recall\n`sim_prefilter` cuts reviews before the LLM sees them. Lower it and see whether the count rises a lot; if so you were losing recall."),
 ("code", "for thr in (0.30, 0.20, 0.10):\n    c = cfg.__class__(**{**cfg.__dict__, 'sim_prefilter': thr})\n    e = count_evidence(index, pid, 'stopped working after a few months', tagger, c)\n    print(thr, e.supporting, 'of', e.total)"),
 ("md", "## Dealbreakers\nKeyword + negation guard, confirmed by the LLM (fails closed). Eyeball every flag and quote on a few products, then label real ones for the recall metric."),
 ("code", "rows = corpus[corpus.product_id == pid]\nfor d in find_dealbreakers(rows, cfg, confirmer, index, pid):\n    print(d.summary())\n    for q in d.quotes: print('   ', q['review_id'], q['quote'][:200])\nprint('unparsed confirmations:', confirmer.n_unparsed)"),
 ("md", "## Build the manual-count gold set (~20 claims)\nFill this in by reading reviews. Save as JSON; `evaluation.evidence_count_eval` consumes it."),
 ("code", "gold_counts = [\n    # {'product_id': 'B0...', 'claim': 'battery drains quickly', 'manual_count': 17},\n]\njson.dump(gold_counts, open(WORK / 'gold_counts.json', 'w'), indent=1)"),
])

nb("04_train_generators.ipynb", [
 ("md", "# 04 - Train the generators  (milestones: Module 7 RNN baseline, Module 9 GPT-2)\n**Runtime -> Change runtime type -> T4 GPU.** Same pairs, same input format for both models.\n\nRNN = from-scratch LSTM encoder-decoder. GPT-2 = full fine-tune; LoRA variant optional. Third generator is the LLM API (no training)."),
 ("code", SETUP),
 ("code", "import json, random\nfrom hso.distill import load_jsonl\nfrom hso.generators import RNNGenerator, GPT2Generator\npairs = load_jsonl(WORK / 'pairs.jsonl')\nrandom.Random(0).shuffle(pairs)\nn_val = max(50, len(pairs) // 10)\nval, train = pairs[:n_val], pairs[n_val:]\ntrain_xy = [(p['input'], p['verdict']) for p in train]\nprint(len(train), 'train /', len(val), 'val pairs')"),
 ("md", "## RNN baseline"),
 ("code", "rnn = RNNGenerator()\nrnn_hist = rnn.fit(train_xy, epochs=20)\nrnn.save(REPO / cfg.rnn_ckpt if not IN_COLAB else WORK / 'rnn-verdict.pt')\nfor p in val[:3]: print('GOLD:', p['verdict'], '\\nRNN :', rnn.generate(p['input']), '\\n')"),
 ("md", "## GPT-2 fine-tune\nLoss is computed on the verdict tokens only. Start with 2-3 epochs; watch for the model memorising the training verdicts (compare outputs on `val`)."),
 ("code", "gpt2 = GPT2Generator(cfg.gpt2_name, lora=False)\ngpt2_hist = gpt2.fit(train_xy, epochs=3, batch_size=8, lr=5e-5)\ngpt2.save(WORK / 'gpt2-verdict')\nfor p in val[:3]: print('GOLD:', p['verdict'], '\\nGPT2:', gpt2.generate(p['input']), '\\n')"),
 ("code", "# optional: LoRA variant (trains <1% of parameters; compare quality and training time)\n# gpt2_lora = GPT2Generator(cfg.gpt2_name, lora=True); gpt2_lora.fit(train_xy, epochs=3, lr=3e-4); gpt2_lora.save(WORK / 'gpt2-lora-verdict')"),
 ("code", "import matplotlib.pyplot as plt\nplt.plot(rnn_hist, label='RNN'); plt.plot(gpt2_hist, label='GPT-2'); plt.xlabel('epoch'); plt.ylabel('train loss'); plt.legend(); plt.show()"),
 ("md", "Loss curves are not the result. The result is the judged faithfulness/readability on the 50 test questions, in notebook 05."),
])

nb("05_assistant_and_evaluation.ipynb", [
 ("md", "# 05 - Assistant, comparisons and full evaluation  (milestones: Modules 10-12)\n" + GEMINI_NOTE + "\n\n**Before running the eval:** `test_questions.jsonl` must exist (50 hand-written questions). One JSON per line: "
        '`{"id":"q01","product_id":"B0...","question":"..."}`'),
 ("code", SETUP),
 ("code", "import json\nfrom hso.data import load_corpus\nfrom hso.retrieval import ReviewIndex, SentenceEmbedder\nfrom hso.llm import GeminiLLM\nfrom hso.evidence import LLMTagger\nfrom hso.dealbreakers import LLMConfirmer\nfrom hso.rag import Assistant\nfrom hso.compare import compare\ncorpus = load_corpus(WORK / 'corpus.parquet')\nindex = ReviewIndex(corpus, SentenceEmbedder(cfg.embed_model), cfg)\nllm = GeminiLLM(cfg)\nasst = Assistant(index, llm, LLMTagger(llm), LLMConfirmer(llm), cfg)\ntest_products = json.load(open(WORK / 'test_products.json'))"),
 ("md", "## Try the assistant"),
 ("code", "out = asst.ask('Does it hold up after a year of use?', test_products[0])\nprint(out.answer, '\\n')\nfor e in out.evidence: print('EVIDENCE:', e['summary'], '-', e['trend'])\nfor d in out.dealbreakers: print('DEALBREAKER:', d['summary'])\nprint('AUDIT:', out.audit)"),
 ("code", "c = compare(asst, 'Which one is more reliable long term?', test_products[:2])\nprint(c['aspects']); print(c['comparison']); print(c['audit'])"),
 ("md", "## Evaluation\n### 1. Three generators on identical input (RNN vs GPT-2 vs LLM)"),
 ("code", "from hso.evaluation import load_testset, eval_generators, eval_systems, paired_bootstrap, faithfulness_sheet, judge_agreement\nfrom hso.generators import RNNGenerator, GPT2Generator, LLMGenerator\ntestset = load_testset(WORK / 'test_questions.jsonl')\ngens = [RNNGenerator.load(WORK / 'rnn-verdict.pt'), GPT2Generator.load(WORK / 'gpt2-verdict'), LLMGenerator(llm)]\ngen_res = eval_generators(asst, llm, gens, testset)    # NOTE: judge = same model family as the LLM generator -> self-preference risk; spot-check by hand\ngen_res.groupby('generator')[['faithfulness', 'readability', 'latency_s']].mean().round(2)"),
 ("code", "print('unparsed judge rows:', gen_res.faithfulness.isna().sum())\nprint(gen_res.groupby('generator').params.first())\nimport numpy as np\npiv = gen_res.pivot(index='id', columns='generator', values='faithfulness')\nprint('GPT-2 vs LLM faithfulness:', paired_bootstrap(piv['gpt2'], piv['llm']))"),
 ("md", "### 2. Our system vs the two baselines"),
 ("code", "sys_res = eval_systems(asst, llm, testset)\nprint(sys_res.groupby('system')[['faithfulness', 'readability', 'n_citations', 'invalid_citations']].mean().round(2))\nprint(sys_res.groupby('system').quote_support.mean())\np = sys_res.pivot(index='id', columns='system', values='faithfulness')\nprint('full vs plain_rag:', paired_bootstrap(p['full'], p['plain_rag']))\nprint('full vs plain_llm:', paired_bootstrap(p['full'], p['plain_llm']))"),
 ("md", "### 3. Human faithfulness check (the primary metric)\nExports one row per answer sentence next to the review it cites. Split the rows between you and Anushka; both label ~10 shared rows to report agreement."),
 ("code", "texts = corpus.set_index('review_id').text.to_dict()\nanswers = [(r.id, r.system, r.answer) for r in sys_res.itertuples()]\nn = faithfulness_sheet(answers, texts, WORK / 'faithfulness_sheet.csv'); print(n, 'sentences to label')\n# after labelling:  from hso.evaluation import faithfulness_score; faithfulness_score(WORK / 'faithfulness_sheet.csv')"),
 ("md", "### 4. Evidence-count accuracy and dealbreaker recall\n`gold_counts.json` from notebook 03; `gold_dealbreakers.json` = `[{product_id, review_id, category}]` serious complaints you found by reading."),
 ("code", "from hso.evaluation import evidence_count_eval, dealbreaker_eval\nres = evidence_count_eval(index, asst.tagger, json.load(open(WORK / 'gold_counts.json')), cfg)\nprint({k: v for k, v in res.items() if k != 'table'}); res['table']"),
 ("code", "dres = dealbreaker_eval(asst, json.load(open(WORK / 'gold_dealbreakers.json')))\nprint(dres['recall'], 'recall;', dres['extra_flags_to_review'], 'extra flags to hand-label for precision'); dres['missed']"),
])
print("wrote", len(list(Path("notebooks").glob("*.ipynb"))), "notebooks")
