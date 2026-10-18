"""MIA via Frequency Estimation (Tong et al. 2026), at single-record granularity.

The idea: BPE only promotes a pair to a token once it is frequent enough. So if
one candidate accounts for most of a *rare* token's total frequency, that
candidate was probably needed for the token to exist at all.

Score for candidate D, maximised over tokens t in the target vocabulary:

    rtf(t, D) = count(t; D) / count(t; aux u D)      "relative term frequency"
    si(t)     = alpha * log(rank_t) + log(Z)          self-information / rarity
    score(D)  = max_t  rtf(t, D) * si(t)

`rank_t` is the token's id in the target vocabulary, which for BPE is its merge
order and therefore a proxy for rarity: late merges are rare tokens. The Zipf
exponent alpha is fitted on the token rank-frequency curve.

Why this may beat Vocabulary Overlap at record level: it is a MAX over tokens,
not a set-similarity ratio. Vocabulary Overlap's Jaccard divides by the size of
the whole filtered vocabulary, so a handful of record-specific tokens is
swamped. A max is not diluted by vocabulary size at all, and one record can own
a large share of a frontier token whose total support is only a few records.

Deviation from the reference implementation: we fit the Zipf exponent by
least squares on the log-log rank-frequency curve rather than via the
`powerlaw` package's synthetic-resampling path. Same quantity, far cheaper,
and it avoids their 10M-sample synthetic expansion.
"""
from collections import Counter

import numpy as np
from sklearn.metrics import roc_curve, auc


def encode_counts(tokenizer, records):
    """Token-id multiset for each record under the target tokenizer."""
    return [Counter(tokenizer.encode(r)) for r in records]


def fit_zipf(freqs):
    """Fit P(rank) ~ rank^-alpha by least squares on the log-log curve.

    Returns (alpha, xmin). `xmin` is the rank below which the power law is not
    trusted; we take the mode of the head conservatively at rank 1.
    """
    f = np.asarray(sorted([c for c in freqs if c > 0], reverse=True), dtype=float)
    if f.size < 10:
        return 1.0, 1.0
    ranks = np.arange(1, f.size + 1, dtype=float)
    # Drop the extreme head, which is not power-law distributed in BPE vocabs.
    lo = max(1, int(0.01 * f.size))
    x, y = np.log(ranks[lo:]), np.log(f[lo:])
    alpha = float(-np.polyfit(x, y, 1)[0])
    return max(alpha, 1e-3), float(ranks[lo])


def self_information(vocab_size, alpha, xmin):
    """si(rank) = alpha*log(rank) + log(Z), for ranks above xmin."""
    j = np.arange(int(xmin) + 1, vocab_size + 1, dtype=float)
    Z = float(np.sum(j ** (-alpha))) if j.size else 1.0
    ranks = np.arange(1, vocab_size + 1, dtype=float)
    return alpha * np.log(ranks) + np.log(max(Z, 1e-300))


def score_candidates(target_tokenizer, records, groups, aux_record_ids,
                     vocab_size=None):
    """Frequency-Estimation score per candidate group. Higher = more member-like.

    `aux_record_ids` is the adversary's auxiliary corpus: the records whose
    token counts they can already estimate (in practice the union of the shadow
    tokenizers' training sets).
    """
    V = vocab_size or len(target_tokenizer.vocab)
    per_record = encode_counts(target_tokenizer, records)

    # Adversary's frequency estimate over the auxiliary corpus.
    aux = np.zeros(V, dtype=np.float64)
    aux_set = set(int(i) for i in aux_record_ids)
    for rid in aux_set:
        for tid, c in per_record[rid].items():
            if tid < V:
                aux[tid] += c

    alpha, xmin = fit_zipf(aux)
    si = self_information(V, alpha, xmin)

    # Only tokens above xmin and actually observed carry rarity signal.
    usable = (np.arange(V) + 1 >= xmin + 1) & (aux > 0)

    scores = np.zeros(len(groups), dtype=np.float64)
    for gi, rec_ids in enumerate(groups):
        cnt = np.zeros(V, dtype=np.float64)
        in_aux = True
        for rid in rec_ids:
            rid = int(rid)
            if rid not in aux_set:
                in_aux = False
            for tid, c in per_record[rid].items():
                if tid < V:
                    cnt[tid] += c
        denom = aux + (0.0 if in_aux else cnt)
        m = usable & (cnt > 0) & (denom > 0)
        if not m.any():
            scores[gi] = 0.0
            continue
        scores[gi] = float(np.max((cnt[m] / denom[m]) * si[m]))
    return scores, {"alpha": alpha, "xmin": xmin, "usable_tokens": int(usable.sum())}


def evaluate(scores, member_ids, n_candidates, low_fpr=0.01):
    y = np.zeros(n_candidates, dtype=int)
    y[list(member_ids)] = 1
    fpr, tpr, _ = roc_curve(y, scores)
    below = np.where(fpr <= low_fpr)[0]
    return {"auc": float(auc(fpr, tpr)),
            "tpr_at_1pct_fpr": float(tpr[below[-1]]) if below.size else 0.0,
            "balanced_accuracy": float(np.max(1 - (fpr + (1 - tpr)) / 2)),
            "fpr": fpr.tolist(), "tpr": tpr.tolist()}
