"""Vocabulary expansion: keep a public base vocabulary free, pay only for the domain tail.

The construction from slide 19 of the proposal. Instead of running T noisy
merge-selection queries over the private corpus, we:

  1. Train a base BPE on PUBLIC data. This costs eps = 0 -- it touches no
     private record -- and it already captures the generic structure of the
     domain.
  2. Mine, from the private corpus, only the n-grams that the base tokenizer
     still fragments. These are the domain tail, and they are the only thing
     worth paying for.
  3. Admit them in ONE round of thresholded partition selection.

Why this is structurally better than the iterative mechanism: step 3 is a
single query round, not an adaptive sequence of ~32,000 of them, so there is no
composition blow-up. The privacy cost is one (eps, delta), not T of them.

Per-record contribution is bounded by construction: each record nominates at
most `per_record_cap` candidates, so the l0 sensitivity is that cap and the
Laplace scale follows directly from it.
"""
import math
from collections import Counter, defaultdict

import numpy as np


def _pieces(tok, data):
    inv = getattr(tok, "_inv_vocab", None)
    if inv is None:
        inv = {v: k for k, v in tok.vocab.items()}
        tok._inv_vocab = inv
    return [inv[i] for i in tok.encode(data)]


def public_bigram_prior(public_records, tok):
    """Bigram frequencies over PUBLIC data. Costs no privacy budget.

    Used to decide WHICH candidates each private record spends its limited
    nominations on. Generic structure is not sensitive, so ranking by a public
    signal concentrates the private budget on candidates that are likely to be
    shared -- and therefore likely to clear the threshold -- instead of wasting
    it on record-unique strings that never could.
    """
    prior = Counter()
    for rec in public_records:
        data = rec.encode("utf-8") if isinstance(rec, str) else rec
        pieces = _pieces(tok, data)
        for i in range(len(pieces) - 1):
            prior[pieces[i] + pieces[i + 1]] += 1
    return prior


def mine_candidates(records, tok, per_record_cap=8, policy="bigram",
                    max_span=8, min_bytes=2, prior=None):
    """Candidate n-grams, with each record nominating at most `per_record_cap`.

    `policy` matters more than it looks:

    - "bigram" nominates adjacent pairs of current tokens -- exactly the move
      BPE would make next. These recur across records, so their support counts
      are large enough to clear a privacy threshold.
    - "longest" nominates the longest fragmented spans. Those save the most
      tokens per occurrence but are almost always record-unique: on ZINC SMILES
      it produced 9,998 distinct candidates from 10,000 records, every count
      was ~1, and nothing could ever clear tau. Kept because that failure is
      itself a result -- it shows the domain tail is individually rare, which
      is precisely why it is dangerous to release.

    Returning at most `per_record_cap` per record bounds the l0 sensitivity,
    which is what the noise scale is calibrated to.
    """
    nominations = defaultdict(set)
    for rid, rec in enumerate(records):
        data = rec.encode("utf-8") if isinstance(rec, str) else rec
        pieces = _pieces(tok, data)
        if len(pieces) < 2:
            continue
        if policy == "bigram":
            cands = [pieces[i] + pieces[i + 1] for i in range(len(pieces) - 1)]
            counts = Counter(cands)
            if prior is not None:
                # Spend the record's nominations on the candidates most likely
                # to be shared, judged by public data alone.
                ranked = sorted(counts, key=lambda c: (-prior.get(c, 0), -counts[c], c))
            else:
                ranked = [c for c, _ in counts.most_common()]
        else:
            scored = []
            for i in range(len(pieces)):
                buf = pieces[i]
                for L in range(2, min(max_span, len(pieces) - i) + 1):
                    buf = buf + pieces[i + L - 1]
                    if len(buf) >= min_bytes:
                        scored.append((L - 1, buf))
            scored.sort(key=lambda t: (-t[0], t[1]))
            ranked = [c for _, c in scored]
        seen = set()
        for cand in ranked:
            if cand in seen or len(cand) < min_bytes:
                continue
            seen.add(cand)
            nominations[cand].add(rid)
            if len(seen) >= per_record_cap:
                break
    return nominations


def select_private(nominations, eps, delta, per_record_cap, n_add, rng):
    """One round of thresholded partition selection over the mined candidates.

    Each record contributes to at most `per_record_cap` candidates, so the l0
    sensitivity is that cap. Adding Lap(cap/eps) to every candidate's record
    count and releasing those clearing

        tau = 1 + (cap/eps) * ln(cap/(2 delta))

    gives (eps, delta)-DP for a SINGLE round. No composition: this is one query,
    not T of them.
    """
    b = per_record_cap / eps
    # Union bound over the <= cap candidates a record can create alone;
    # identical to the textbook 1/(2 delta) form at cap = 1.
    tau = 1.0 + b * math.log(per_record_cap / (2.0 * delta))
    cands = list(nominations.keys())
    counts = np.array([len(nominations[c]) for c in cands], dtype=np.float64)
    noisy = counts + rng.laplace(0.0, b, size=counts.shape[0])
    keep = np.where(noisy >= tau)[0]
    keep = keep[np.argsort(-noisy[keep])][:n_add]
    return ([cands[i] for i in keep],
            {"noise_b": b, "tau": tau, "eps": eps, "delta": delta,
             "per_record_cap": per_record_cap,
             "n_candidates": len(cands), "n_admitted": int(keep.size),
             "n_clearing_tau": int((noisy >= tau).sum())})


class ExpandedTokenizer:
    """Public base BPE plus a privately-selected set of whole tokens.

    Encoding takes the longest admitted token that matches at the current
    position; where none matches, it falls back to the base BPE over the
    uncovered span.
    """

    def __init__(self, base_tok, admitted):
        self.base = base_tok
        self.admitted = list(admitted)
        self.vocab = dict(base_tok.vocab)
        nxt = max(self.vocab.values()) + 1 if self.vocab else 0
        for t in self.admitted:
            if t not in self.vocab:
                self.vocab[t] = nxt
                nxt += 1
        self._by_len = defaultdict(set)
        for t in self.admitted:
            self._by_len[len(t)].add(t)
        self._maxlen = max(self._by_len) if self._by_len else 0
        self.meta = {}
        self.merge_stats = []

    def _match(self, data, i):
        for L in range(min(self._maxlen, len(data) - i), 1, -1):
            cand = data[i:i + L]
            if cand in self._by_len[L]:
                return cand
        return None

    def encode(self, text):
        data = text.encode("utf-8") if isinstance(text, str) else text
        out, buf, i, n = [], bytearray(), 0, len(data)
        while i < n:
            m = self._match(data, i)
            if m is None:
                buf.append(data[i]); i += 1
                continue
            if buf:
                out.extend(self.base.encode(bytes(buf))); buf = bytearray()
            out.append(self.vocab[m]); i += len(m)
        if buf:
            out.extend(self.base.encode(bytes(buf)))
        return out

    def token_strings(self):
        return set(self.vocab.keys())
