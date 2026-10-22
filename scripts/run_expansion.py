#!/usr/bin/env python
"""Vocabulary-expansion DP-BPE: public base vocabulary + privately-selected tail.

Public base costs eps=0 (trained on a disjoint public slice). The private step
is ONE round of thresholded partition selection, so there is no composition
over merges -- the headline structural difference from the iterative mechanism.
"""
import argparse, json, sys, time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from dpbpe import accountant, data, utility
from dpbpe.bpe import BPETrainer
from dpbpe.expansion import (mine_candidates, select_private,
                             ExpandedTokenizer, public_bigram_prior)
from dpbpe.attacks import frequency_estimation

ROOT = Path(__file__).resolve().parent.parent


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n-records", type=int, default=20000)
    p.add_argument("--n-heldout", type=int, default=2000)
    p.add_argument("--n-public", type=int, default=20000)
    p.add_argument("--base-vocab", type=int, default=4096)
    p.add_argument("--n-add", type=int, default=4096)
    p.add_argument("--eps", type=float, default=1.0)
    p.add_argument("--delta", type=float, default=1e-6)
    p.add_argument("--per-record-cap", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--policy", default="bigram", choices=["bigram", "longest"])
    p.add_argument("--no-prior", action="store_true",
                   help="Rank nominations without the public prior (ablation).")
    p.add_argument("--baseline-only", action="store_true",
                   help="Public base vocabulary with no private expansion: the "
                        "eps=0 control. Should read chance.")
    p.add_argument("--corpus", default="smiles", choices=["smiles", "bgl"])
    p.add_argument("--record-unit", default="line", choices=["line", "node"])
    p.add_argument("--tag", default=None)
    a = p.parse_args()

    tag = a.tag or (f"exp-{a.policy}-base{a.base_vocab}-add{a.n_add}-eps{a.eps}-cap{a.per_record_cap}"
                    + ("-BASELINE" if a.baseline_only else ""))
    print(f"=== {tag} ===", flush=True)

    total = a.n_records + a.n_heldout + a.n_public
    kw = {"unit": a.record_unit} if a.corpus == "bgl" else {}
    allrecs = data.get_corpus(a.corpus, total, seed=a.seed, **kw)
    records = allrecs[: a.n_records]
    heldout = allrecs[a.n_records: a.n_records + a.n_heldout]
    public = allrecs[a.n_records + a.n_heldout:]
    R = len(records)
    print(f"private candidates {R}, held-out {len(heldout)}, public {len(public)}", flush=True)

    rng = np.random.default_rng(a.seed)
    member_ids = np.sort(rng.permutation(R)[: R // 2])
    members = [records[i] for i in member_ids]

    # Public base vocabulary: eps = 0, it never touches a private record.
    t0 = time.time()
    base = BPETrainer(vocab_size=a.base_vocab, clip_C=None, seed=a.seed).train(public)
    print(f"public base vocab {len(base.vocab)} trained in {time.time()-t0:.1f}s", flush=True)

    sel_info = None
    if a.baseline_only:
        tok = base
    else:
        t0 = time.time()
        prior = None if a.no_prior else public_bigram_prior(public, base)
        noms = mine_candidates(members, base, per_record_cap=a.per_record_cap,
                               policy=a.policy, prior=prior)
        print(f"mined {len(noms)} candidate n-grams in {time.time()-t0:.1f}s", flush=True)
        admitted, sel_info = select_private(noms, a.eps, a.delta, a.per_record_cap,
                                            a.n_add, rng)
        print(f"admitted {len(admitted)} of {sel_info['n_candidates']} "
              f"(tau={sel_info['tau']:.1f}, noise b={sel_info['noise_b']:.1f}, "
              f"{sel_info['n_clearing_tau']} cleared tau)", flush=True)
        tok = ExpandedTokenizer(base, admitted)

    groups = [np.array([i]) for i in range(R)]
    t0 = time.time()
    scores, fe_info = frequency_estimation.score_candidates(tok, records, groups, np.arange(R))
    res = frequency_estimation.evaluate(scores, member_ids, R)
    print(f"attack in {time.time()-t0:.1f}s", flush=True)

    util = utility.utility_report(tok, heldout)
    audit = accountant.empirical_epsilon_lower_bound(
        res["tpr_at_1pct_fpr"], 0.01, R // 2, R - R // 2, delta=a.delta)

    out = {"tag": tag, "config": vars(a), "selection": sel_info,
           "attack_frequency_estimation": res, "freq_est_info": fe_info,
           "utility": util,
           "accountant": None if a.baseline_only else {
               "eps": a.eps, "delta": a.delta, "rounds": 1,
               "note": "single-round partition selection; no composition over merges"},
           "audit": {"eps_lower_bound_95ci": audit}}
    (ROOT / "results").mkdir(exist_ok=True)
    with open(ROOT / "results" / f"{tag}.json", "w") as f:
        json.dump(out, f, indent=2)

    print("\n--- RESULT ---")
    print(f"[freq-est] AUC {res['auc']:.4f}  TPR@1%FPR {res['tpr_at_1pct_fpr']:.4f}")
    print(f"vocab size          : {util['vocab_size']}")
    print(f"bytes/token         : {util['bytes_per_token']:.4f}")
    print(f"tokens/record       : {util['tokens_per_record']:.2f}")
    print(f"vocab coverage      : {util['vocab_coverage']:.4f}")
    print(f"audited eps >=      : {audit:.3f}")
    if not a.baseline_only:
        print(f"claimed eps         : {a.eps} (delta={a.delta}, ONE round, no composition)")
    print(f"saved -> results/{tag}.json")


if __name__ == "__main__":
    main()
