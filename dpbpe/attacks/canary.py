"""Exposure of planted secrets (canaries).

The attacker knows the secret string and asks one question: did the
vocabulary learn it? A secret that was never trained on is a random string,
so the tokenizer splits " " + secret into many short pieces. A memorised one
comes out in very few tokens. Non-member canaries are all alike whatever
their r (r only matters if the record was trained on), so they are pooled as
the null distribution.

The flagging rule is fixed in advance -- " " + secret encodes to at most
`max_tokens` tokens -- so the measured false-positive rate is an honest one.
"""
from collections import defaultdict

import numpy as np

from dpbpe import accountant


def evaluate_group(tokenizer, canaries, member_mask, max_tokens=2):
    """Group canaries: a secret is 'learned' if ' ' + secret encodes to at most
    `max_tokens` tokens. Reported by the number of planted copies g, and by the
    number of copies that landed in member records (the secret's support)."""
    by_g, by_m = defaultdict(list), defaultdict(list)
    zero = []
    for c in canaries:
        n = len(tokenizer.encode(" " + c["secret"]))
        learned = n <= max_tokens
        m = int(sum(bool(member_mask[i]) for i in c["records"]))
        by_g[c["g"]].append(learned)
        by_m[m].append(learned)
        if m == 0:
            zero.append(learned)
    return {"max_tokens": max_tokens,
            "fpr_zero_member_copies": float(np.mean(zero)) if zero else None,
            "per_g": {str(g): {"n": len(v), "learned": float(np.mean(v))} for g, v in sorted(by_g.items())},
            "per_member_copies": {str(m): {"n": len(v), "learned": float(np.mean(v))}
                                  for m, v in sorted(by_m.items())}}


def evaluate(tokenizer, canaries, member_mask, max_tokens=2, delta=1e-6):
    ntok = np.array([len(tokenizer.encode(" " + c["secret"])) for c in canaries])
    is_mem = np.array([bool(member_mask[c["record"]]) for c in canaries])
    rs = np.array([c["r"] for c in canaries])
    flag = ntok <= max_tokens

    out_null = ntok[~is_mem]
    fpr = float(flag[~is_mem].mean()) if out_null.size else 0.0
    per_r = {}
    for r in sorted(set(rs.tolist())):
        m = is_mem & (rs == r)
        tpr = float(flag[m].mean()) if m.any() else 0.0
        per_r[str(r)] = {
            "n_members": int(m.sum()),
            "tpr": tpr,
            "member_median_tokens": float(np.median(ntok[m])) if m.any() else None,
            "member_single_token": float((ntok[m] == 1).mean()) if m.any() else None,
            "eps_lower_bound_95ci": accountant.empirical_epsilon_lower_bound(
                tpr, fpr, int(m.sum()), int(out_null.size), delta=delta),
        }
    return {"max_tokens": max_tokens, "n_non_members": int(out_null.size), "fpr": fpr,
            "non_member_median_tokens": float(np.median(out_null)) if out_null.size else None,
            "non_member_min_tokens": int(out_null.min()) if out_null.size else None,
            "per_r": per_r}
