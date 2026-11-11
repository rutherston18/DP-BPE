"""Model-based reference for tokenizer utility: held-out bits per byte of a
small language model trained with the tokenizer.

Bits per byte (BPB) is comparable across tokenizers with different
vocabularies, because it is normalised by the text, not by the tokens, and it
needs no downstream task: it is the pre-training objective itself. It is used
here only as the yardstick against which the intrinsic metrics of
`dpbpe/utility_suite.py` are checked.

The LM corpora are drawn from the same domain but are disjoint from every
record that any tokenizer in this project could have seen (the candidate pools
and held-out sets of seeds 0-4), so no tokenizer gets credit for having
memorised the evaluation text.
"""
import math
import random
import time
from pathlib import Path

import numpy as np

from dpbpe import data

LM_SEEDS_EXCLUDED = range(5)
EXCLUDE_FIRST = 30000          # records per seed that tokenizers and utility evals may use
CACHE = data.RAW / "lm_cache"


# ---------------------------------------------------------------- corpora

def _smiles_lm_corpus(n_train, n_eval):
    allm = data.load_smiles(n=None, seed=0)
    seen = set()
    for s in LM_SEEDS_EXCLUDED:
        seen.update(data.load_smiles(n=EXCLUDE_FIRST, seed=s))
    rest = sorted(m for m in set(allm) if m not in seen)
    rng = random.Random("lm-smiles")
    rng.shuffle(rest)
    assert len(rest) >= n_train + n_eval, len(rest)
    # the evaluation set is the same whatever n_train is
    return rest[n_eval:n_eval + n_train], rest[:n_eval]


def _bgl_line_lm_corpus(n_train, n_eval, max_line_bytes=512):
    path = data.LOGHUB / "BGL.log"
    with open(path, errors="replace") as f:
        total = sum(1 for _ in f)
    excluded = set()
    for s in LM_SEEDS_EXCLUDED:
        excluded.update(random.Random(s).sample(range(total), data.BGL_POOL))
    rng = random.Random("lm-bgl-line")
    want = set()
    n_draw = max(n_train, 100000) + n_eval   # draw a fixed superset so smaller corpora are prefixes
    while len(want) < n_draw:
        i = rng.randrange(total)
        if i not in excluded:
            want.add(i)
    picked = {}
    with open(path, errors="replace") as f:
        for i, line in enumerate(f):
            if i in want:
                picked[i] = data._bgl_message(line, max_line_bytes)
    order = sorted(want)
    rng.shuffle(order)
    recs = [picked[i] for i in order]
    return recs[n_eval:n_eval + n_train], recs[:n_eval]   # same evaluation set whatever n_train is


def lm_corpus(domain, n_train=100000, n_eval=5000):
    """(train, eval) record lists for the LM yardstick, cached on disk."""
    CACHE.mkdir(parents=True, exist_ok=True)
    f = CACHE / f"v2-{domain}-train{n_train}-eval{n_eval}.txt"
    if f.exists():
        parts = f.read_text().split("\x1d")
        return parts[0].split("\x1e"), parts[1].split("\x1e")
    if domain == "smiles":
        tr, ev = _smiles_lm_corpus(n_train, n_eval)
    elif domain == "bgl-line":
        tr, ev = _bgl_line_lm_corpus(n_train, n_eval)
    else:
        raise ValueError(domain)
    f.write_text("\x1e".join(tr) + "\x1d" + "\x1e".join(ev))
    return tr, ev


# ---------------------------------------------------------------- encoding

def encode_stream(tokenizer, records):
    """Concatenate encoded records, each followed by an end-of-record id (=V)."""
    eos = len(tokenizer.vocab)
    remap = {}           # tokenizer ids may be sparse (batched trainer); make them dense
    for b, i in sorted(tokenizer.vocab.items(), key=lambda kv: kv[1]):
        remap[i] = len(remap)
    eos = len(remap)
    cache, out = {}, []
    nbytes = 0
    for r in records:
        b = r.encode("utf-8")
        ids = cache.get(b)
        if ids is None:
            ids = [remap[i] for i in tokenizer.encode(b)]
            cache[b] = ids
        out.extend(ids)
        out.append(eos)
        nbytes += len(b) + 1          # the end-of-record symbol is charged as one byte
    return np.array(out, dtype=np.int64), nbytes, eos + 1


# ---------------------------------------------------------------- model

def _model(vocab, d, n_layer, n_head, ctx, dropout):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
            self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
            self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
            self.drop = nn.Dropout(dropout)

        def forward(self, x):
            B, T, _ = x.shape
            q, k, v = self.qkv(self.ln1(x)).split(d, dim=2)
            q, k, v = (t.view(B, T, n_head, d // n_head).transpose(1, 2) for t in (q, k, v))
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True,
                                               dropout_p=dropout if self.training else 0.0)
            x = x + self.drop(self.proj(y.transpose(1, 2).reshape(B, T, d)))
            return x + self.drop(self.mlp(self.ln2(x)))

    class GPT(nn.Module):
        def __init__(self):
            super().__init__()
            self.tok = nn.Embedding(vocab, d)
            self.pos = nn.Embedding(ctx, d)
            self.blocks = nn.ModuleList(Block() for _ in range(n_layer))
            self.ln = nn.LayerNorm(d)
            self.drop = nn.Dropout(dropout)
            nn.init.normal_(self.tok.weight, std=0.02)
            nn.init.normal_(self.pos.weight, std=0.01)

        def forward(self, idx):
            T = idx.shape[1]
            x = self.drop(self.tok(idx) + self.pos.weight[:T])
            for b in self.blocks:
                x = b(x)
            return self.ln(x) @ self.tok.weight.T          # tied input/output embeddings

    return GPT()


def _window_nll(model, ids, ctx, device, stride=None, max_tokens=None):
    """Total NLL (nats) of `ids[1:]` scored with sliding windows; every token
    after the first is scored once, with at least ctx - stride tokens of
    context once the stream is long enough."""
    import torch
    import torch.nn.functional as F
    if max_tokens:
        ids = ids[:max_tokens]
    stride = stride or ctx // 2
    ev = torch.from_numpy(ids)
    windows = []
    for s in range(0, len(ids) - 1, stride):
        e = min(s + ctx + 1, len(ids))
        windows.append((s, e, 0 if s == 0 else ctx - stride))
        if e == len(ids):
            break
    nll, n = 0.0, 0
    with torch.no_grad():
        for i in range(0, len(windows), 64):
            chunk = windows[i:i + 64]
            L = max(e - s for s, e, _ in chunk)
            x = torch.zeros((len(chunk), L), dtype=torch.long)
            mask = torch.zeros((len(chunk), L - 1))
            for j, (s, e, first) in enumerate(chunk):
                x[j, : e - s] = ev[s:e]
                mask[j, first: e - s - 1] = 1
            x, mask = x.to(device), mask.to(device)
            logits = model(x[:, :-1])
            lp = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), x[:, 1:].reshape(-1),
                                 reduction="none").view(len(chunk), L - 1)
            nll += float((lp * mask).sum())
            n += int(mask.sum())
    return nll, n


def train_converged(train_ids, val_ids, eval_ids, eval_bytes, vocab, *, max_steps=4000, eval_every=200,
                    patience=3, ctx=128, d=128, n_layer=2, n_head=4, batch=64, lr=2e-3, dropout=0.1,
                    seed=0, device=None):
    """Train until the validation loss stops improving (early stopping), then
    report held-out bits per byte of the best checkpoint. This removes the
    dependence on a training budget: each tokenizer is judged by the best a
    model of this size can do with the same domain text."""
    import copy
    import torch
    import torch.nn.functional as F
    if device is None:
        device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = _model(vocab, d, n_layer, n_head, ctx, dropout).to(device)
    decay = [p for n, p in model.named_parameters() if p.dim() >= 2]
    no_decay = [p for n, p in model.named_parameters() if p.dim() < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.1},
                             {"params": no_decay, "weight_decay": 0.0}], lr=lr, betas=(0.9, 0.95))
    warm = 100
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, s / max_steps)))))
    data_t = torch.from_numpy(train_ids)
    n = len(train_ids) - ctx - 1
    best, best_state, best_step, bad = float("inf"), None, 0, 0
    history = []
    t0 = time.time()
    for step in range(1, max_steps + 1):
        model.train()
        starts = torch.from_numpy(rng.integers(0, n, size=batch))
        idx = torch.stack([data_t[s: s + ctx + 1] for s in starts]).to(device)
        logits = model(idx[:, :-1])
        loss = F.cross_entropy(logits.reshape(-1, vocab), idx[:, 1:].reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % eval_every == 0 or step == max_steps:
            model.eval()
            vn, vt = _window_nll(model, val_ids, ctx, device, stride=ctx, max_tokens=200_000)
            v = vn / vt
            history.append((step, v))
            if v < best - 1e-4:
                best, best_step, bad = v, step, 0
                best_state = {k: t.detach().to("cpu").clone() for k, t in model.state_dict().items()}
            else:
                bad += 1
                if bad >= patience:
                    break
    train_time = time.time() - t0
    model.load_state_dict(best_state)
    model.eval()
    nll, _ = _window_nll(model, eval_ids, ctx, device)
    return {"bpb": nll / math.log(2) / eval_bytes, "best_step": best_step, "steps_run": step,
            "train_time_s": train_time, "params": sum(p.numel() for p in model.parameters()),
            "train_tokens": len(train_ids), "val_curve": history,
            "epochs_at_best": best_step * batch * ctx / len(train_ids)}


def train_and_eval(train_ids, eval_ids, eval_bytes, vocab, *, budget_tokens, ctx=128, d=128,
                   n_layer=2, n_head=4, batch=64, lr=3e-3, dropout=0.1, seed=0, device=None):
    """Train for a fixed number of tokens, return held-out bits per byte."""
    import torch
    import torch.nn.functional as F
    if device is None:
        device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = _model(vocab, d, n_layer, n_head, ctx, dropout).to(device)
    decay = [p for n, p in model.named_parameters() if p.dim() >= 2]
    no_decay = [p for n, p in model.named_parameters() if p.dim() < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.1},
                             {"params": no_decay, "weight_decay": 0.0}], lr=lr, betas=(0.9, 0.95))
    steps = max(1, budget_tokens // (batch * ctx))
    warm = max(1, steps // 20)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, s / steps)))))
    data_t = torch.from_numpy(train_ids)
    n = len(train_ids) - ctx - 1
    t0 = time.time()
    model.train()
    for step in range(steps):
        starts = torch.from_numpy(rng.integers(0, n, size=batch))
        idx = torch.stack([data_t[s: s + ctx + 1] for s in starts]).to(device)
        logits = model(idx[:, :-1])
        loss = F.cross_entropy(logits.reshape(-1, vocab), idx[:, 1:].reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
    train_time = time.time() - t0

    # Sliding-window evaluation: every token after the first is scored once,
    # with at least ctx/2 tokens of context once the stream is long enough.
    model.eval()
    ev = torch.from_numpy(eval_ids)
    stride = ctx // 2
    nll = 0.0
    with torch.no_grad():
        windows = []
        for s in range(0, len(eval_ids) - 1, stride):
            e = min(s + ctx + 1, len(eval_ids))
            first = 0 if s == 0 else ctx - stride       # score only tokens not scored before
            windows.append((s, e, first))
            if e == len(eval_ids):
                break
        for i in range(0, len(windows), 64):
            chunk = windows[i:i + 64]
            L = max(e - s for s, e, _ in chunk)
            x = torch.full((len(chunk), L), 0, dtype=torch.long)
            mask = torch.zeros((len(chunk), L - 1))
            for j, (s, e, first) in enumerate(chunk):
                x[j, : e - s] = ev[s:e]
                mask[j, first: e - s - 1] = 1
            x, mask = x.to(device), mask.to(device)
            logits = model(x[:, :-1])
            lp = F.cross_entropy(logits.reshape(-1, vocab), x[:, 1:].reshape(-1),
                                 reduction="none").view(len(chunk), L - 1)
            nll += float((lp * mask).sum())
    bpb = nll / math.log(2) / eval_bytes
    return {"bpb": bpb, "steps": steps, "train_time_s": train_time,
            "params": sum(p.numel() for p in model.parameters()),
            "train_tokens": len(train_ids), "budget_tokens": budget_tokens,
            "epochs": steps * batch * ctx / len(train_ids)}
