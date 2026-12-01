import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from hso.generators import GPT2Generator, LLMGenerator, RNNGenerator, count_params, format_input, timed
from hso.llm import MockLLM

# Two trivially separable "verdict" behaviours so a working trainer must learn them.
A_IN = format_input("does it lose suction", ["after months it lost suction and is weak", "suction fades fast", "great at first"])
B_IN = format_input("is it quiet", ["very quiet i can sleep", "barely makes noise", "silent motor"])
PAIRS = [(A_IN, "Reviewers report suction loss over time."), (B_IN, "Reviewers say it is quiet.")] * 24


def test_format_input_truncates_and_numbers():
    s = format_input("q?", ["w " * 100, "second"], max_passages=1, max_words_each=5)
    assert s.count("(1)") == 1 and "(2)" not in s and s.endswith("|| question: q?") and len(s.split()) < 20


def test_rnn_learns_tiny_mapping(tmp_path):
    g = RNNGenerator(emb=32, hidden=64, device="cpu")
    hist = g.fit(PAIRS, epochs=60, batch_size=8, lr=5e-3, log=lambda *_: None)
    assert hist[-1] < hist[0] * 0.5
    assert "suction" in g.generate(A_IN) and "quiet" in g.generate(B_IN)
    g.save(tmp_path / "rnn.pt")
    assert RNNGenerator.load(tmp_path / "rnn.pt", device="cpu").generate(A_IN) == g.generate(A_IN)
    assert count_params(g) > 0


def _tiny_gpt2(lora=False):
    from tokenizers import ByteLevelBPETokenizer
    from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast
    bpe = ByteLevelBPETokenizer()
    bpe.train_from_iterator([a + " verdict: " + b for a, b in PAIRS], vocab_size=300, special_tokens=["<|endoftext|>"])
    tok = PreTrainedTokenizerFast(tokenizer_object=bpe, eos_token="<|endoftext|>", pad_token="<|endoftext|>")
    torch.manual_seed(0)
    model = GPT2LMHeadModel(GPT2Config(vocab_size=len(tok), n_positions=512, n_embd=64, n_layer=2, n_head=2))
    return GPT2Generator(device="cpu", model=model, tokenizer=tok, lora=lora, max_new_tokens=16)


def test_gpt2_loss_only_on_verdict_tokens():
    g = _tiny_gpt2()
    ids, labels = g._encode_pair(A_IN, "Reviewers report suction loss.")
    n_prompt = sum(l == -100 for l in labels)
    assert n_prompt == len(g._prompt_ids(A_IN)) and labels[n_prompt:] == ids[n_prompt:]
    assert labels[-1] == g.tok.eos_token_id and all(l == -100 for l in labels[:n_prompt])


def test_gpt2_learns_tiny_mapping():
    g = _tiny_gpt2()
    hist = g.fit(PAIRS, epochs=12, batch_size=8, lr=3e-3, log=lambda *_: None)
    assert hist[-1] < hist[0] * 0.5
    out = g.generate(A_IN)
    assert isinstance(out, str) and "suction" in out.lower()


def test_gpt2_long_prompt_keeps_question():
    g = _tiny_gpt2(); g.max_prompt_tokens = 60
    ids = g._prompt_ids(format_input("does it lose suction", ["word " * 45] * 5))
    assert len(ids) <= 70
    assert "suction" in g.tok.decode(ids[-25:])


def test_gpt2_lora_trains_fewer_params():
    g = _tiny_gpt2(lora=True)
    trainable = sum(p.numel() for p in g.model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in g.model.parameters())
    assert 0 < trainable < total * 0.2
    g.fit(PAIRS[:8], epochs=1, batch_size=4, log=lambda *_: None)


def test_llm_generator_and_timing():
    gen = LLMGenerator(MockLLM(lambda m: "  Fine product.  "))
    outs, lat = timed(gen, [A_IN, B_IN])
    assert outs == ["Fine product.", "Fine product."] and lat >= 0
