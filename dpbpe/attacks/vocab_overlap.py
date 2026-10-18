"""MIA via Vocabulary Overlap (Tong et al. 2026), at single-record granularity.

Their version asks "was this corpus slice in the training mixture?"; the
candidate unit is a website with hundreds of documents. We keep the mechanics
identical and shrink the candidate unit to one record, which their formalism
permits -- nothing in the construction requires D to be large.

Per candidate record r:
  1. Split the shadow tokenizers into IN (trained with r) and OUT (without).
  2. A token is *distinctive* for r if it occurs only in IN vocabularies or
     only in OUT ones; tokens in both carry no signal and are excluded.
  3. Score each shadow vocabulary by Jaccard similarity to the target
     vocabulary, restricted to distinctive tokens.
  4. The score is (mean IN similarity - mean OUT similarity + 1) / 2:
     high when the target looks like the tokenizers that saw r.
"""
import numpy as np
from sklearn.metrics import roc_curve, auc


def build_matrices(shadow_tokenizers, shadow_members, target_tokenizer, n_records):
    """Pack vocabularies into boolean matrices over a shared token universe."""
    universe = set()
    for t in shadow_tokenizers:
        universe |= t.token_strings()
    universe |= target_tokenizer.token_strings()
    tokens = sorted(universe)
    index = {t: i for i, t in enumerate(tokens)}
    U, S = len(tokens), len(shadow_tokenizers)

    M = np.zeros((S, U), dtype=bool)
    for s, t in enumerate(shadow_tokenizers):
        idx = [index[x] for x in t.token_strings()]
        M[s, idx] = True

    A = np.zeros((S, n_records), dtype=bool)   # A[s, r]: shadow s trained on record r
    for s, members in enumerate(shadow_members):
        A[s, list(members)] = True

    Tv = np.zeros(U, dtype=bool)
    Tv[[index[x] for x in target_tokenizer.token_strings()]] = True
    return M, A, Tv


def score_records(M, A, Tv, chunk=256, progress=None):
    """Vocabulary-overlap score for every candidate record. Higher = more member-like."""
    S, U = M.shape
    R = A.shape[1]
    Mi = M.astype(np.int16)
    scores = np.zeros(R, dtype=np.float64)

    for lo in range(0, R, chunk):
        hi = min(lo + chunk, R)
        inm = A[:, lo:hi].T                                  # [c, S]
        c = hi - lo

        # Union of IN vocabularies and of OUT vocabularies, per candidate.
        tin = (inm.astype(np.int16) @ Mi) > 0                # [c, U]
        tout = ((~inm).astype(np.int16) @ Mi) > 0            # [c, U]
        keep = ~(tin & tout)                                 # distinctive tokens only

        tk = Tv[None, :] & keep                              # filtered target vocab
        tksum = tk.sum(1).astype(np.float64)                 # [c]

        jac = np.zeros((c, S), dtype=np.float64)
        for s in range(S):
            fv = M[s][None, :] & keep
            inter = (fv & tk).sum(1).astype(np.float64)
            union = fv.sum(1).astype(np.float64) + tksum - inter
            jac[:, s] = np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)

        nin = inm.sum(1).astype(np.float64)
        min_ = np.divide((jac * inm).sum(1), nin, out=np.zeros(c), where=nin > 0)
        nout = (~inm).sum(1).astype(np.float64)
        mout = np.divide((jac * ~inm).sum(1), nout, out=np.zeros(c), where=nout > 0)
        scores[lo:hi] = (min_ - mout + 1) / 2

        if progress:
            progress(hi, R)
    return scores


def evaluate(scores, member_ids, n_records, low_fpr=0.01):
    """ROC / AUC / TPR at low FPR, following Carlini et al. (2022)."""
    y_true = np.zeros(n_records, dtype=int)
    y_true[list(member_ids)] = 1
    fpr, tpr, _ = roc_curve(y_true, scores)
    roc_auc = auc(fpr, tpr)
    below = np.where(fpr <= low_fpr)[0]
    tpr_at = float(tpr[below[-1]]) if below.size else 0.0
    return {
        "auc": float(roc_auc),
        "tpr_at_1pct_fpr": tpr_at,
        "balanced_accuracy": float(np.max(1 - (fpr + (1 - tpr)) / 2)),
        "n_members": int(y_true.sum()),
        "n_non_members": int((1 - y_true).sum()),
        "fpr": fpr.tolist(),
        "tpr": tpr.tolist(),
    }


def score_records_hitrate(M, A, Tv, chunk=256):
    """Direct distinctive-token hit rate: a record-level alternative to Jaccard.

    Why this exists. Tong et al.'s score is a Jaccard similarity between whole
    vocabularies, restricted to distinctive tokens. At corpus granularity a
    candidate contributes hundreds of distinctive tokens, so that ratio moves.
    At record granularity a candidate contributes a handful -- our SMILES merge
    frontier is supported by as few as 2 records -- and those few tokens are
    swamped by the hundreds of shared tokens that remain in both sets after
    filtering. The Jaccard denominator washes the signal out.

    This statistic instead asks the question directly: of the tokens that are
    distinctive to r (present only in shadow tokenizers trained WITH r), what
    fraction does the target vocabulary actually contain? The OUT-distinctive
    hit rate is subtracted to control for base rates, so a record whose
    distinctive tokens are simply common scores near zero.

    A defense must be evaluated against the strongest available attack, so if
    this is stronger at record level it -- not the Jaccard version -- is the
    number the DP mechanism has to beat.
    """
    S, U = M.shape
    R = A.shape[1]
    Mi = M.astype(np.int16)
    scores = np.zeros(R, dtype=np.float64)

    for lo in range(0, R, chunk):
        hi = min(lo + chunk, R)
        inm = A[:, lo:hi].T
        tin = (inm.astype(np.int16) @ Mi) > 0
        tout = ((~inm).astype(np.int16) @ Mi) > 0

        dist_in = tin & ~tout          # tokens only ever seen with r
        dist_out = tout & ~tin         # tokens only ever seen without r

        nin = dist_in.sum(1).astype(np.float64)
        nout = dist_out.sum(1).astype(np.float64)
        hit_in = (dist_in & Tv[None, :]).sum(1).astype(np.float64)
        hit_out = (dist_out & Tv[None, :]).sum(1).astype(np.float64)

        rin = np.divide(hit_in, nin, out=np.zeros_like(hit_in), where=nin > 0)
        rout = np.divide(hit_out, nout, out=np.zeros_like(hit_out), where=nout > 0)
        scores[lo:hi] = rin - rout
    return scores


def distinctive_token_stats(M, A, chunk=256):
    """Diagnostic: how many distinctive tokens does a candidate even have?

    If this is ~0 the attack has no material to work with, and a null result
    says nothing about the mechanism -- only that the probe was blunt.
    """
    S, U = M.shape
    R = A.shape[1]
    Mi = M.astype(np.int16)
    n_in = np.zeros(R)
    for lo in range(0, R, chunk):
        hi = min(lo + chunk, R)
        inm = A[:, lo:hi].T
        tin = (inm.astype(np.int16) @ Mi) > 0
        tout = ((~inm).astype(np.int16) @ Mi) > 0
        n_in[lo:hi] = (tin & ~tout).sum(1)
    return {"mean_distinctive_tokens": float(n_in.mean()),
            "median": float(np.median(n_in)),
            "frac_with_zero": float((n_in == 0).mean()),
            "max": float(n_in.max())}


def record_token_matrix(records, groups, token_list, max_len=None):
    """Boolean [n_groups, U]: does token t occur as a substring of this candidate?

    This is the causal filter the plain distinctive-token test lacks. A token
    present in only one or two shadow vocabularies counts as "distinctive" for
    every record those shadows were trained on, whether or not that record had
    anything to do with it -- which is why the record-level diagnostic reports
    ~1250 distinctive tokens per record while the attack still reads chance.
    A record can only have *caused* a token that actually occurs inside it.
    """
    import numpy as np
    U = len(token_list)
    index = {t: i for i, t in enumerate(token_list)}
    if max_len is None:
        max_len = max((len(t) for t in token_list), default=1)
    out = np.zeros((len(groups), U), dtype=bool)
    for gi, rec_ids in enumerate(groups):
        hits = set()
        for rid in rec_ids:
            b = records[int(rid)]
            b = b.encode("utf-8") if isinstance(b, str) else b
            n = len(b)
            for i in range(n):
                for L in range(1, min(max_len, n - i) + 1):
                    j = index.get(b[i:i + L])
                    if j is not None:
                        hits.add(j)
        if hits:
            out[gi, list(hits)] = True
    return out


def score_records_causal(M, A, Tv, occurs, chunk=256):
    """Distinctive-token hit rate restricted to tokens the candidate contains.

    Same statistic as `score_records_hitrate`, but the distinctive sets are
    intersected with `occurs` (from `record_token_matrix`), so only tokens the
    candidate could plausibly have caused are counted.
    """
    import numpy as np
    Mi = M.astype(np.int16)
    R = A.shape[1]
    scores = np.zeros(R, dtype=np.float64)
    for lo in range(0, R, chunk):
        hi = min(lo + chunk, R)
        inm = A[:, lo:hi].T
        tin = (inm.astype(np.int16) @ Mi) > 0
        tout = ((~inm).astype(np.int16) @ Mi) > 0
        occ = occurs[lo:hi]
        dist_in = tin & ~tout & occ
        dist_out = tout & ~tin & occ
        nin = dist_in.sum(1).astype(np.float64)
        nout = dist_out.sum(1).astype(np.float64)
        hin = (dist_in & Tv[None, :]).sum(1).astype(np.float64)
        hout = (dist_out & Tv[None, :]).sum(1).astype(np.float64)
        rin = np.divide(hin, nin, out=np.zeros_like(hin), where=nin > 0)
        rout = np.divide(hout, nout, out=np.zeros_like(hout), where=nout > 0)
        scores[lo:hi] = rin - rout
    return scores
