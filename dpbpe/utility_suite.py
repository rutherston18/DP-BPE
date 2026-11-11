"""Task-independent utility of a trained tokenizer, beyond bytes per token.

Every metric here needs only the released tokenizer and text: the records it
was trained on (for the generalisation and support measures) and held-out
records from the same domain. None of them needs a downstream task. The
model-based reference (bits per byte of a small language model) lives in
`dpbpe/lm.py` and is used to check which of these intrinsic numbers track
what a model trained with the tokenizer actually achieves.

Families:
  compression     bytes per token (the existing metric), on held-out and train
  generalisation  how much of the training compression survives on new records
  vocabulary use  how many learned tokens are ever used on new records, and how
                  evenly the vocabulary is used (Renyi efficiency, Zouhar et al. 2023)
  code length     bits per byte of held-out text under a unigram model over the
                  tokenizer's own tokens, fitted on the training records
  support         which share of held-out text is carried by tokens that only a
                  handful of training records contain (ties utility to the
                  record-support quantity that governs leakage)
  alignment       whether token boundaries respect the domain's own units
                  (atoms for SMILES, word-like pieces for logs)
"""
import math
import re
from collections import Counter

import numpy as np

# Atom-level SMILES tokenisation of Schwaller et al. (2019), the standard
# reference segmentation for SMILES models. Multi-character atoms are bracket
# atoms ([nH], [C@@H], [O-]), the two-letter halogens Br and Cl, and two-digit
# ring closures (%10).
SMILES_ATOM_RE = re.compile(
    r"(\[[^\]]+]|Br?|Cl?|N|O|S|P|F|I|b|c|n|o|s|p|\(|\)|\.|=|#|-|\+|\\|\/|:|~|@|\?|>|\*|\$|%[0-9]{2}|[0-9])"
)
# Word-like pieces for log text, in the spirit of GPT-2 pre-tokenisation:
# a run of letters, a run of digits, a run of other symbols, or whitespace,
# each optionally led by one space.
LOG_UNIT_RE = re.compile(r" ?[A-Za-z]+| ?[0-9]+| ?[^\sA-Za-z0-9]+|\s+")


# ---------------------------------------------------------------- encoding

class Encoded:
    """Token sequences for a list of records, with a cache keyed on the record
    (log corpora repeat many lines verbatim)."""

    def __init__(self, tokenizer, records):
        cache = {}
        self.seqs, self.nbytes = [], []
        for r in records:
            b = r.encode("utf-8") if isinstance(r, str) else r
            ids = cache.get(b)
            if ids is None:
                ids = tokenizer.encode(b)
                cache[b] = ids
            self.seqs.append(ids)
            self.nbytes.append(len(b))
        self.total_bytes = int(sum(self.nbytes))
        self.total_tokens = int(sum(len(s) for s in self.seqs))

    def counts(self):
        c = Counter()
        for s in self.seqs:
            c.update(s)
        return c


def _id_to_bytes(tokenizer):
    inv = {}
    for b, i in tokenizer.vocab.items():
        inv[i] = b
    return inv


# ---------------------------------------------------------------- compression

def bytes_per_token(enc):
    return enc.total_bytes / enc.total_tokens if enc.total_tokens else 0.0


# ---------------------------------------------------------------- vocabulary use

def renyi_entropy_bits(counts, alpha):
    p = np.array(list(counts.values()), dtype=np.float64)
    p = p[p > 0] / p.sum()
    if alpha == 1:
        return float(-(p * np.log2(p)).sum())
    return float(np.log2((p ** alpha).sum()) / (1.0 - alpha))


def vocabulary_use(tokenizer, held, alphas=(1.0, 2.5)):
    """Learned tokens are the multi-byte ones; the 256 bytes are free and
    data-independent, so they are left out of the utilisation ratios."""
    c = held.counts()
    inv = _id_to_bytes(tokenizer)
    learned = [i for i, b in inv.items() if len(b) > 1]
    n_learned = len(learned)
    used = sum(1 for i in learned if c.get(i, 0) > 0)
    used5 = sum(1 for i in learned if c.get(i, 0) >= 5)
    V = len(tokenizer.vocab)
    out = {
        "learned_tokens": n_learned,
        "learned_used_frac": used / n_learned if n_learned else float("nan"),
        "learned_used5_frac": used5 / n_learned if n_learned else float("nan"),
        "dead_learned_tokens": n_learned - used,
    }
    for a in alphas:
        h = renyi_entropy_bits(c, a)
        key = "shannon" if a == 1 else f"renyi{a:g}"
        out[f"{key}_entropy_bits"] = h
        out[f"{key}_efficiency"] = h / math.log2(V) if V > 1 else float("nan")
    return out


# ---------------------------------------------------------------- code length

def unigram_code_length(train, held, vocab_size, add=0.5):
    """Bits per byte of held-out text under a unigram model over tokens,
    fitted on the tokenizer's own training records with add-`add` smoothing
    over the whole vocabulary plus an end-of-record symbol.

    This is the description length of new text under the simplest model a
    tokenizer defines. Fewer tokens per byte lower it; a vocabulary whose
    tokens are rare or never reused raises it, because their probability mass
    is wasted. The end-of-record symbol is charged once per record so that
    tokenizers are compared on the same bytes."""
    c = train.counts()
    eos = vocab_size
    n_train_tok = train.total_tokens + len(train.seqs)
    denom = n_train_tok + add * (vocab_size + 1)

    def lp(i, cnt):
        return math.log2((cnt + add) / denom)

    bits = 0.0
    hc = held.counts()
    for i, k in hc.items():
        bits -= k * lp(i, c.get(i, 0))
    bits -= len(held.seqs) * lp(eos, len(train.seqs))
    return bits / (held.total_bytes + len(held.seqs))


def bigram_code_length(train, held, vocab_size, d=0.75):
    """Bits per byte of held-out text under an interpolated Kneser-Ney bigram
    model over tokens, fitted on the training records. Each record is wrapped in
    begin/end symbols; the end symbol is charged as one byte, as above.

    A bigram model is the cheapest model that can exploit a token's context,
    so this measures how predictable the token stream is, not just how short
    it is (TokEval and Meister et al. 2026 report token n-gram entropies as
    predictors of LM bits per byte)."""
    BOS, EOS = vocab_size, vocab_size + 1
    big = Counter()
    ctx = Counter()
    for s in train.seqs:
        seq = [BOS] + list(s) + [EOS]
        big.update(zip(seq, seq[1:]))
    followers = Counter()       # N1+(v .)
    preceders = Counter()       # N1+(. w)
    for (v, w), c in big.items():
        ctx[v] += c
        followers[v] += 1
        preceders[w] += 1
    n_types = len(big)
    n_seen_w = len(preceders)
    V_out = vocab_size + 1      # any token or EOS can follow

    def p_low(w):
        return (max(preceders.get(w, 0) - d, 0) + d * n_seen_w / V_out) / n_types

    bits = 0.0
    for s in held.seqs:
        seq = [BOS] + list(s) + [EOS]
        for v, w in zip(seq, seq[1:]):
            cv = ctx.get(v, 0)
            if cv:
                p = (max(big.get((v, w), 0) - d, 0) + d * followers[v] * p_low(w)) / cv
            else:
                p = p_low(w)
            bits -= math.log2(p)
    return bits / (held.total_bytes + len(held.seqs))


def reachability(tokenizer):
    """Share of learned tokens that the tokenizer itself produces when asked to
    encode the token's own string (Land & Bartolo 2024). An unreachable token
    occupies a vocabulary slot and an embedding row but is never emitted for
    its own text; overlapping merges released together can create these."""
    inv = _id_to_bytes(tokenizer)
    learned = [(i, b) for i, b in inv.items() if len(b) > 1]
    ok = sum(1 for i, b in learned if tokenizer.encode(b) == [i])
    return ok / len(learned) if learned else float("nan")


# ---------------------------------------------------------------- record support

def _build_trie(tokens):
    root = {}
    for tid, b in tokens:
        node = root
        for ch in b:
            node = node.setdefault(ch, {})
        node[-1] = tid
    return root


def substring_support(tokenizer, train_records):
    """For every learned token, the number of training records that contain its
    byte string anywhere. This is the 'occurs in k records' of the support
    floor (Theorem 4.4), not a count inside one segmentation."""
    inv = _id_to_bytes(tokenizer)
    learned = [(i, b) for i, b in inv.items() if len(b) > 1]
    trie = _build_trie(learned)
    support = Counter()
    for r in train_records:
        data = r.encode("utf-8") if isinstance(r, str) else r
        seen = set()
        n = len(data)
        for s in range(n):
            node = trie
            j = s
            while j < n:
                node = node.get(data[j])
                if node is None:
                    break
                t = node.get(-1)
                if t is not None:
                    seen.add(t)
                j += 1
        support.update(seen)
    return {i: support.get(i, 0) for i, _ in learned}


def support_profile(tokenizer, train_records, held, ks=(2, 5, 10, 20)):
    """How much of the held-out encoding rests on low-support tokens.

    For each k: the share of learned tokens with support below k, the share of
    held-out token occurrences that are such tokens, and the share of held-out
    bytes they cover. If the last shares are small, the tokens that a single
    record can decide (the ones that leak) carry little of the utility."""
    sup = substring_support(tokenizer, train_records)
    inv = _id_to_bytes(tokenizer)
    hc = held.counts()
    n_occ = held.total_tokens
    out = {"support_median": float(np.median(list(sup.values()))) if sup else float("nan")}
    for k in ks:
        low = {i for i, s in sup.items() if s < k}
        occ = sum(hc.get(i, 0) for i in low)
        byt = sum(hc.get(i, 0) * len(inv[i]) for i in low)
        out[f"vocab_frac_support_lt{k}"] = len(low) / len(sup) if sup else float("nan")
        out[f"heldout_token_share_support_lt{k}"] = occ / n_occ if n_occ else float("nan")
        out[f"heldout_byte_share_support_lt{k}"] = byt / held.total_bytes if held.total_bytes else float("nan")
    return out, sup


# ---------------------------------------------------------------- alignment

def _unit_boundaries(text, unit_re):
    """Internal boundary offsets (in bytes) of the reference segmentation, and
    the byte spans of its multi-byte units."""
    # byte offset of every character position (texts are mostly ASCII)
    off = [0]
    for ch in text:
        off.append(off[-1] + len(ch.encode("utf-8")))
    bounds, spans = set(), []
    pos = 0
    for m in unit_re.finditer(text):
        for k in range(pos, m.start()):  # unmatched characters are units of their own
            bounds.add(off[k])
        s, e = off[m.start()], off[m.end()]
        bounds.add(s)
        if e - s > 1:
            spans.append((s, e))
        pos = m.end()
    for k in range(pos, len(text)):
        bounds.add(off[k])
    bounds.discard(0)
    bounds.discard(off[-1])
    return bounds, spans


def alignment(tokenizer, held_records, held, unit_re):
    """Boundary precision: the share of internal token boundaries that fall on
    a boundary of the reference segmentation (atoms or word-like pieces).
    Unit split rate: the share of multi-byte reference units (e.g. Cl, [nH])
    that a token boundary cuts. Merging whole units is allowed; cutting one is
    not. Tokens per unit is fragmentation measured in domain units."""
    inv = _id_to_bytes(tokenizer)
    tb_total = tb_good = 0
    units = units_split = 0
    n_units = 0
    for rec, ids in zip(held_records, held.seqs):
        text = rec if isinstance(rec, str) else rec.decode("utf-8", "ignore")
        ub, spans = _unit_boundaries(text, unit_re)
        n_units += len(ub) + 1
        cuts, off = [], 0
        for i in ids[:-1]:
            off += len(inv[i])
            cuts.append(off)
        tb_total += len(cuts)
        tb_good += sum(1 for c in cuts if c in ub)
        cutset = set(cuts)
        for s, e in spans:
            units += 1
            if any(c in cutset for c in range(s + 1, e)):
                units_split += 1
    return {
        "boundary_precision": tb_good / tb_total if tb_total else 1.0,
        "unit_split_rate": units_split / units if units else 0.0,
        "tokens_per_unit": held.total_tokens / n_units if n_units else float("nan"),
    }


# ---------------------------------------------------------------- driver

def full_report(tokenizer, train_records, held_records, domain):
    """All intrinsic metrics for one tokenizer. `domain` picks the reference
    segmentation: 'smiles' or 'logs'."""
    train = Encoded(tokenizer, train_records)
    held = Encoded(tokenizer, held_records)
    V = len(tokenizer.vocab)
    rep = {
        "vocab_size": V,
        "merges": len(tokenizer.merges),
        "bytes_per_token": bytes_per_token(held),
        "bytes_per_token_train": bytes_per_token(train),
    }
    rep["compression_gap"] = rep["bytes_per_token_train"] / rep["bytes_per_token"] - 1.0
    rep.update(vocabulary_use(tokenizer, held))
    rep["unigram_bits_per_byte"] = unigram_code_length(train, held, V)
    rep["bigram_bits_per_byte"] = bigram_code_length(train, held, V)
    rep["reachable_frac"] = reachability(tokenizer)
    c = held.counts()
    inv = _id_to_bytes(tokenizer)
    learned = [i for i, b in inv.items() if len(b) > 1]
    rep["learned_used25_frac"] = (sum(1 for i in learned if c.get(i, 0) >= 25) / len(learned)
                                  if learned else float("nan"))
    sp, _ = support_profile(tokenizer, train_records, held)
    rep.update(sp)
    unit_re = SMILES_ATOM_RE if domain == "smiles" else LOG_UNIT_RE
    rep.update(alignment(tokenizer, held_records, held, unit_re))
    return rep


# ---------------------------------------------------------------- code length at a stated data budget

def kn_code_lengths(fit_seqs, eval_seqs, eval_bytes, vocab_size, d=0.75):
    """Held-out bits per byte under interpolated Kneser-Ney models of order 1, 2
    and 3 over tokens, fitted on `fit_seqs` (lists of token ids, one per record).
    Each record is wrapped in two begin symbols and one end symbol; the end
    symbol is charged as one byte (`eval_bytes` must include it).
    Order 1 is add-1/2 unigram (the UCL of Definition 2.2 when fitted on the
    tokenizer's own training records)."""
    from collections import Counter, defaultdict
    BOS, EOS = vocab_size, vocab_size + 1
    V_out = vocab_size + 1
    uni, big, tri = Counter(), Counter(), Counter()
    for s in fit_seqs:
        seq = [BOS, BOS] + list(s) + [EOS]
        uni.update(seq[2:])
        big.update(zip(seq[1:], seq[2:]))
        tri.update(zip(seq, seq[1:], seq[2:]))
    n_uni = sum(uni.values())
    # continuation counts for the lower orders
    cont_w = Counter(w for (v, w) in big)                  # N1+(. w)
    n_big_types = len(big)
    cont_vw = Counter((v, w) for (u, v, w) in tri)         # N1+(. v w)
    cont_v = Counter()                                     # N1+(. v .)
    foll_cont_v = Counter()                                # N1+(v .) among continuation pairs
    for (v, w), c in cont_vw.items():
        cont_v[v] += c
        foll_cont_v[v] += 1
    ctx1, foll1 = Counter(), Counter()                     # c(v .), N1+(v .) on raw bigrams
    for (v, w), c in big.items():
        ctx1[v] += c
        foll1[v] += 1
    ctx2, foll2 = Counter(), Counter()                     # c(u v .), N1+(u v .)
    for (u, v, w), c in tri.items():
        ctx2[(u, v)] += c
        foll2[(u, v)] += 1
    n_seen_w = len(cont_w)

    def p1(w):
        return (max(cont_w.get(w, 0) - d, 0) + d * n_seen_w / V_out) / n_big_types

    def p2(v, w):
        cv = cont_v.get(v, 0)
        if not cv:
            return p1(w)
        return (max(cont_vw.get((v, w), 0) - d, 0) + d * foll_cont_v[v] * p1(w)) / cv

    def p3(u, v, w):
        c = ctx2.get((u, v), 0)
        if not c:
            return p2(v, w)
        return (max(tri.get((u, v, w), 0) - d, 0) + d * foll2[(u, v)] * p2(v, w)) / c

    def p2_top(v, w):                                      # bigram model: raw counts on top
        c = ctx1.get(v, 0)
        if not c:
            return p1(w)
        return (max(big.get((v, w), 0) - d, 0) + d * foll1[v] * p1(w)) / c

    bits = [0.0, 0.0, 0.0]
    denom = n_uni + 0.5 * V_out
    for s in eval_seqs:
        seq = [BOS, BOS] + list(s) + [EOS]
        for u, v, w in zip(seq, seq[1:], seq[2:]):
            bits[0] -= math.log2((uni.get(w, 0) + 0.5) / denom)
            bits[1] -= math.log2(p2_top(v, w))
            bits[2] -= math.log2(p3(u, v, w))
    return {f"kn{o}_bits_per_byte": b / eval_bytes for o, b in zip((1, 2, 3), bits)}
