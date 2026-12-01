"""The three verdict generators compared in the project (same input, short verdict out):

    RNNGenerator   - word-level LSTM encoder-decoder trained from scratch   (module 7 baseline)
    GPT2Generator  - GPT-2 fine-tuned on review->verdict pairs (full or LoRA) (module 9)
    LLMGenerator   - large LLM API, zero-shot                                 (reference)

All take the SAME string from `format_input`, so differences come from the model,
not from what it was shown. torch/transformers are imported lazily so the rest of
the package (and the unit tests) work without them.
"""
from __future__ import annotations

import json
import random
import re
import time
from collections import Counter
from pathlib import Path
from typing import Protocol

from .llm import LLM

VERDICT_RULES = (
    "Write a verdict of 1-2 sentences (max 40 words) answering the shopper's question using ONLY the review excerpts. "
    "Say plainly what reviewers report, mention any serious problem, and say 'reviews do not say' if the excerpts don't cover it. "
    "No marketing language, no facts that are not in the excerpts."
)


def format_input(question: str, passages: list[str], max_passages: int = 5, max_words_each: int = 45) -> str:
    """Serialise retrieved reviews + question. This exact string is every generator's input."""
    parts = []
    for i, p in enumerate(passages[:max_passages], 1):
        w = p.split()
        parts.append(f"({i}) " + " ".join(w[:max_words_each]))
    return "reviews: " + " ".join(parts) + f" || question: {question.strip()}"


class VerdictGenerator(Protocol):
    name: str
    def generate(self, model_input: str) -> str: ...


class LLMGenerator:
    name = "llm"

    def __init__(self, llm: LLM, system: str = VERDICT_RULES):
        self.llm, self.system = llm, system

    def generate(self, model_input: str) -> str:
        return self.llm.chat([{"role": "system", "content": self.system},
                              {"role": "user", "content": model_input}], temperature=0.0, max_tokens=120).strip()


# ----------------------------------------------------------------------------- RNN baseline
_TOK = re.compile(r"[a-z0-9]+|[^\sa-z0-9]", re.I)


def tokenize(s: str) -> list[str]:
    return [t.lower() for t in _TOK.findall(s)]


class RNNGenerator:
    """LSTM encoder-decoder, no attention, no pretraining: the 'what does pure sequence modelling buy us' baseline."""
    name = "rnn"
    PAD, BOS, EOS, UNK = "<pad>", "<bos>", "<eos>", "<unk>"

    def __init__(self, emb: int = 128, hidden: int = 256, max_vocab: int = 8000, max_in: int = 220, max_out: int = 48,
                 device: str | None = None, seed: int = 42):
        self.emb, self.hidden, self.max_vocab, self.max_in, self.max_out = emb, hidden, max_vocab, max_in, max_out
        self.seed, self._dev = seed, device
        self.stoi: dict[str, int] = {}
        self.itos: list[str] = []
        self.net = None

    # -- vocab / tensors
    def _build_vocab(self, texts: list[str]):
        c = Counter(t for s in texts for t in tokenize(s))
        self.itos = [self.PAD, self.BOS, self.EOS, self.UNK] + [w for w, _ in c.most_common(self.max_vocab - 4)]
        self.stoi = {w: i for i, w in enumerate(self.itos)}

    def _ids(self, s: str, limit: int) -> list[int]:
        return [self.stoi.get(t, 3) for t in tokenize(s)][:limit]

    def _make_net(self):
        import torch.nn as nn

        class Net(nn.Module):
            def __init__(s, v, e, h):
                super().__init__()
                s.emb = nn.Embedding(v, e, padding_idx=0)
                s.enc = nn.LSTM(e, h, batch_first=True)
                s.dec = nn.LSTM(e, h, batch_first=True)
                s.out = nn.Linear(h, v)

            def encode(s, x):
                _, st = s.enc(s.emb(x))
                return st

            def forward(s, x, y_in):
                st = s.encode(x)
                o, _ = s.dec(s.emb(y_in), st)
                return s.out(o)

        return Net(len(self.itos), self.emb, self.hidden)

    @property
    def device(self):
        import torch
        return self._dev or ("cuda" if torch.cuda.is_available() else "mps" if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available() else "cpu")

    def fit(self, pairs: list[tuple[str, str]], epochs: int = 15, batch_size: int = 32, lr: float = 2e-3, log=print):
        import torch
        import torch.nn as nn

        torch.manual_seed(self.seed); random.seed(self.seed)
        self._build_vocab([a for a, _ in pairs] + [b for _, b in pairs])
        self.net = self._make_net().to(self.device)
        opt = torch.optim.Adam(self.net.parameters(), lr=lr)
        lossf = nn.CrossEntropyLoss(ignore_index=0)
        data = [(self._ids(a, self.max_in), [1] + self._ids(b, self.max_out) + [2]) for a, b in pairs]
        hist = []
        for ep in range(epochs):
            random.shuffle(data)
            self.net.train(); tot = n = 0
            for s in range(0, len(data), batch_size):
                b = data[s:s + batch_size]
                X = self._pad([x or [3] for x, _ in b]); Y = self._pad([y for _, y in b])
                logits = self.net(X, Y[:, :-1])
                loss = lossf(logits.reshape(-1, logits.size(-1)), Y[:, 1:].reshape(-1))
                opt.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(self.net.parameters(), 1.0); opt.step()
                tot += loss.item(); n += 1
            hist.append(tot / max(n, 1)); log(f"epoch {ep + 1}/{epochs} loss {hist[-1]:.3f}")
        return hist

    def _pad(self, seqs):
        import torch
        m = max(len(s) for s in seqs)
        return torch.tensor([s + [0] * (m - len(s)) for s in seqs], dtype=torch.long, device=self.device)

    def generate(self, model_input: str) -> str:
        import torch
        self.net.eval()
        with torch.no_grad():
            x = self._pad([self._ids(model_input, self.max_in) or [3]])
            st = self.net.encode(x)
            tok, out = torch.tensor([[1]], device=self.device), []
            for _ in range(self.max_out):
                o, st = self.net.dec(self.net.emb(tok), st)
                logits = self.net.out(o[:, -1])
                for t in set(out[-3:]):  # cheap repetition guard: greedy LSTMs love loops
                    logits[0, t] -= 2.0
                nxt = int(logits.argmax(-1))
                if nxt == 2:
                    break
                out.append(nxt); tok = torch.tensor([[nxt]], device=self.device)
        return " ".join(self.itos[i] for i in out)

    def save(self, path):
        import torch
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save(dict(itos=self.itos, state=self.net.state_dict(),
                        hp=dict(emb=self.emb, hidden=self.hidden, max_in=self.max_in, max_out=self.max_out)), path)

    @classmethod
    def load(cls, path, device=None):
        import torch
        ck = torch.load(path, map_location="cpu")
        g = cls(device=device, **ck["hp"])
        g.itos = ck["itos"]; g.stoi = {w: i for i, w in enumerate(g.itos)}
        g.net = g._make_net(); g.net.load_state_dict(ck["state"]); g.net.to(g.device)
        return g


# ----------------------------------------------------------------------------- GPT-2
class GPT2Generator:
    """Causal-LM fine-tune. Loss is computed on the verdict tokens only (prompt positions masked with -100)."""
    name = "gpt2"
    PROMPT = "{inp}\nverdict:"

    def __init__(self, model_name: str = "gpt2", max_prompt_tokens: int = 380, max_new_tokens: int = 48,
                 lora: bool = False, lora_r: int = 8, device: str | None = None, model=None, tokenizer=None):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.tok = tokenizer or AutoTokenizer.from_pretrained(model_name)
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        self.model = model or AutoModelForCausalLM.from_pretrained(model_name)
        if lora:
            from peft import LoraConfig, get_peft_model
            self.model = get_peft_model(self.model, LoraConfig(r=lora_r, lora_alpha=16, lora_dropout=0.05,
                                                              target_modules=["c_attn"], fan_in_fan_out=True,
                                                              task_type="CAUSAL_LM"))
        self.max_prompt_tokens, self.max_new_tokens = max_prompt_tokens, max_new_tokens
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)

    def _prompt_ids(self, inp: str) -> list[int]:
        ids = self.tok(self.PROMPT.format(inp=inp))["input_ids"]
        if len(ids) > self.max_prompt_tokens:  # keep the END (question + 'verdict:'), trim the reviews
            tail = self.tok("\n" + inp.split("|| question:")[-1] + "\nverdict:")["input_ids"] if "|| question:" in inp else ids[-40:]
            ids = ids[: max(self.max_prompt_tokens - len(tail), 1)] + tail
        return ids

    def _encode_pair(self, inp: str, verdict: str) -> tuple[list[int], list[int]]:
        """(input_ids, labels): labels are -100 on the prompt so loss is on the verdict (+EOS) only."""
        p = self._prompt_ids(inp)
        v = self.tok(" " + verdict.strip())["input_ids"][: self.max_new_tokens] + [self.tok.eos_token_id]
        return p + v, [-100] * len(p) + v

    def fit(self, pairs: list[tuple[str, str]], epochs: int = 3, batch_size: int = 8, lr: float = 5e-5, seed: int = 42, log=print):
        import torch

        torch.manual_seed(seed); random.seed(seed)
        eos = self.tok.eos_token_id
        data = [self._encode_pair(inp, verdict) for inp, verdict in pairs]
        params = [q for q in self.model.parameters() if q.requires_grad]
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
        steps = epochs * ((len(data) + batch_size - 1) // batch_size)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / max(1, steps // 10)) * max(0.0, 1 - s / max(steps, 1)))
        use_amp = self.device == "cuda"
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
        hist = []
        for ep in range(epochs):
            random.shuffle(data); self.model.train(); tot = n = 0
            for s in range(0, len(data), batch_size):
                b = data[s:s + batch_size]; m = max(len(x) for x, _ in b)
                X = torch.tensor([x + [eos] * (m - len(x)) for x, _ in b], device=self.device)
                Y = torch.tensor([y + [-100] * (m - len(y)) for _, y in b], device=self.device)
                A = torch.tensor([[1] * len(x) + [0] * (m - len(x)) for x, _ in b], device=self.device)
                with torch.autocast("cuda", enabled=use_amp):
                    loss = self.model(input_ids=X, attention_mask=A, labels=Y).loss
                opt.zero_grad(); scaler.scale(loss).backward()
                scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(params, 1.0)
                scaler.step(opt); scaler.update(); sched.step()
                tot += loss.item(); n += 1
            hist.append(tot / max(n, 1)); log(f"epoch {ep + 1}/{epochs} loss {hist[-1]:.3f}")
        return hist

    def generate(self, model_input: str) -> str:
        import torch
        self.model.eval()
        ids = torch.tensor([self._prompt_ids(model_input)], device=self.device)
        with torch.no_grad():
            out = self.model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=self.max_new_tokens,
                                      do_sample=False, num_beams=3, no_repeat_ngram_size=3, early_stopping=True,
                                      pad_token_id=self.tok.eos_token_id)
        return self.tok.decode(out[0][ids.shape[1]:], skip_special_tokens=True).strip()

    def save(self, path):
        Path(path).mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(path); self.tok.save_pretrained(path)

    @classmethod
    def load(cls, path, device=None, **kw):
        return cls(model_name=str(path), device=device, **kw)


def timed(gen: VerdictGenerator, inputs: list[str]) -> tuple[list[str], float]:
    """(outputs, mean seconds per verdict) -- the latency half of the cost/latency comparison."""
    t0 = time.perf_counter()
    outs = [gen.generate(x) for x in inputs]
    return outs, (time.perf_counter() - t0) / max(len(inputs), 1)


def count_params(gen) -> int | None:
    net = getattr(gen, "net", None) or getattr(gen, "model", None)
    return sum(p.numel() for p in net.parameters()) if net is not None else None
