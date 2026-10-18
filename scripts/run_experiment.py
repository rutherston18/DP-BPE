#!/usr/bin/env python
"""Record-level MIA experiment: train a target + shadow tokenizers, then attack.

Experiment 0 is this script with --mechanism vanilla: it measures whether a
single record leaves an attackable trace in an *undefended* BPE vocabulary.
The DP mechanisms run through the identical path, so the only thing that
changes between conditions is the merge-selection rule.
"""
import argparse, json, os, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from dpbpe import accountant, data, utility
from dpbpe.bpe import BPETrainer
from dpbpe.attacks import vocab_overlap, frequency_estimation
from dpbpe.selectors import Vanilla, LaplaceRNM, ThresholdedLaplaceRNM

ROOT = Path(__file__).resolve().parent.parent


def make_selector(cfg):
    m = cfg["mechanism"]
    if m == "vanilla":
        return Vanilla()
    if m == "laplace":
        return LaplaceRNM(b=cfg["noise_b"], clip_C=cfg["clip_C"])
    if m == "laplace_threshold":
        return ThresholdedLaplaceRNM(b=cfg["noise_b"], tau=cfg["tau"], clip_C=cfg["clip_C"])
    raise ValueError(f"unknown mechanism {m!r}")


def _train_one(job):
    cfg, records, member_ids, seed = job
    subset = [records[i] for i in member_ids]
    tok = BPETrainer(vocab_size=cfg["vocab_size"], selector=make_selector(cfg),
                     clip_C=cfg["clip_C"], seed=seed).train(subset)
    return tok.vocab, tok.merges, tok.meta, tok.merge_stats


def _rehydrate(packed):
    from dpbpe.bpe import BPETokenizer
    vocab, merges, meta, stats = packed
    t = BPETokenizer(vocab, merges)
    t.meta = meta
    t.merge_stats = stats
    return t


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--corpus", default="smiles", choices=["smiles", "logs"])
    p.add_argument("--n-records", type=int, default=10000)
    p.add_argument("--n-heldout", type=int, default=2000)
    p.add_argument("--vocab-size", type=int, default=4096)
    p.add_argument("--n-shadows", type=int, default=32)
    p.add_argument("--clip-C", type=int, default=0,
                   help="Record contribution bound C. 0 = no clipping (raw pair "
                        "frequency, the correct undefended baseline). Any C>0 is "
                        "already a defense.")
    p.add_argument("--mechanism", default="vanilla",
                   choices=["vanilla", "laplace", "laplace_threshold"])
    p.add_argument("--noise-b", type=float, default=1.0)
    p.add_argument("--tau", type=float, default=0.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--workers", type=int, default=min(12, os.cpu_count() or 4))
    p.add_argument("--tag", default=None)
    p.add_argument("--group-size", type=int, default=1,
                   help="Records per candidate unit. 1 = record-level (our threat model); "
                        "200 = corpus-slice level (reproduces Tong et al.). Sweeping this "
                        "measures where tokenizer MIA stops working.")
    p.add_argument("--log-repeats", type=int, default=1)
    p.add_argument("--log-unique-rate", type=float, default=1.0)
    a = p.parse_args()

    cfg = {"corpus": a.corpus, "n_records": a.n_records, "n_heldout": a.n_heldout,
           "vocab_size": a.vocab_size, "n_shadows": a.n_shadows, "clip_C": a.clip_C,
           "mechanism": a.mechanism, "noise_b": a.noise_b, "tau": a.tau, "seed": a.seed,
           "group_size": a.group_size}
    tag = a.tag or (f"{a.corpus}-{a.mechanism}-N{a.n_records}-V{a.vocab_size}"
                    f"-S{a.n_shadows}-G{a.group_size}-C{a.clip_C}-seed{a.seed}")
    print(f"=== {tag} ===", flush=True)

    kw = {}
    if a.corpus == "logs":
        kw = {"repeats": a.log_repeats, "unique_id_rate": a.log_unique_rate}
    allrecs = data.get_corpus(a.corpus, a.n_records + a.n_heldout, seed=a.seed, **kw)
    records = allrecs[: a.n_records]
    heldout = allrecs[a.n_records:]
    R = len(records)
    print(f"corpus: {R} candidate records, {len(heldout)} held-out "
          f"(mean {np.mean([len(r) for r in records]):.1f} bytes/record)", flush=True)

    # Candidate units are groups of G records. G=1 is the record-level threat
    # model; large G reproduces Tong et al.'s corpus-slice setting. Membership is
    # assigned per group, so a group is included or excluded as a whole.
    G = a.group_size
    n_groups = R // G
    groups = [np.arange(g * G, (g + 1) * G) for g in range(n_groups)]
    print(f"candidate units: {n_groups} groups of {G} record(s)", flush=True)

    rng = np.random.default_rng(a.seed)
    target_gids = np.sort(rng.permutation(n_groups)[: n_groups // 2])
    shadow_gids = [np.sort(rng.permutation(n_groups)[: n_groups // 2]) for _ in range(a.n_shadows)]

    def to_records(gids):
        return np.concatenate([groups[g] for g in gids]) if len(gids) else np.array([], dtype=int)

    target_members = to_records(target_gids)
    shadow_members = [to_records(g) for g in shadow_gids]

    t0 = time.time()
    jobs = [(cfg, records, target_members, a.seed * 100003)]
    jobs += [(cfg, records, m, a.seed * 100003 + 1 + i) for i, m in enumerate(shadow_members)]
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        packed = list(ex.map(_train_one, jobs))
    toks = [_rehydrate(x) for x in packed]
    target, shadows = toks[0], toks[1:]
    print(f"trained {len(toks)} tokenizers in {time.time()-t0:.1f}s "
          f"(target vocab {len(target.vocab)}, stop={target.meta.get('stopped_early')})", flush=True)

    t0 = time.time()
    M, A, Tv = vocab_overlap.build_matrices(shadows, shadow_gids, target, n_groups)
    print(f"token universe: {M.shape[1]} tokens across {M.shape[0]} shadows", flush=True)
    scores = vocab_overlap.score_records(M, A, Tv)
    res_vo = vocab_overlap.evaluate(scores, target_gids, n_groups)
    scores_hr = vocab_overlap.score_records_hitrate(M, A, Tv)
    res_hr = vocab_overlap.evaluate(scores_hr, target_gids, n_groups)
    diag = vocab_overlap.distinctive_token_stats(M, A)

    # Causal variant: restrict distinctive tokens to those actually occurring
    # inside the candidate. Without this the distinctive set is dominated by
    # shadow-idiosyncratic rare tokens the candidate had nothing to do with.
    tok_list = sorted(set().union(*[t.token_strings() for t in shadows],
                                  target.token_strings()))
    occurs = vocab_overlap.record_token_matrix(records, groups, tok_list)
    scores_c = vocab_overlap.score_records_causal(M, A, Tv, occurs)
    res_c = vocab_overlap.evaluate(scores_c, target_gids, n_groups)

    # Frequency Estimation: max over tokens of rtf * si. A max rather than a
    # set-similarity ratio, so it is not diluted by vocabulary size.
    aux_ids = np.arange(R)
    scores_fe, fe_info = frequency_estimation.score_candidates(
        target, records, groups, aux_ids)
    res_fe = frequency_estimation.evaluate(scores_fe, target_gids, n_groups)
    print(f"attacks in {time.time()-t0:.1f}s", flush=True)

    util = utility.utility_report(target, heldout)

    T = len(target.merges)
    acct = None
    if a.mechanism != "vanilla":
        eps0 = max(cfg["clip_C"], 1) / a.noise_b
        acct = accountant.total_epsilon(T, eps0)
        acct["eps0"] = eps0

    tail = [m["clipped_count"] for m in (target.merge_stats or [])][-20:]
    out = {"tag": tag, "config": cfg, "target_meta": target.meta,
           "n_groups": n_groups, "merge_frontier_counts_tail": tail,
           "merges_realised": T, "attack_vocab_overlap": res_vo,
           "attack_vocab_overlap_hitrate": res_hr, "distinctive_token_stats": diag,
           "attack_vocab_overlap_causal": res_c,
           "attack_frequency_estimation": res_fe, "freq_est_info": fe_info,
           "utility": util, "accountant": acct,
           "scores_summary": {"mean": float(scores.mean()), "std": float(scores.std()),
                              "min": float(scores.min()), "max": float(scores.max())}}

    (ROOT / "results").mkdir(exist_ok=True)
    path = ROOT / "results" / f"{tag}.json"
    with open(path, "w") as f:
        json.dump(out, f, indent=2)

    print("\n--- RESULT ---")
    print(f"[jaccard ] AUC {res_vo['auc']:.4f}  TPR@1%FPR {res_vo['tpr_at_1pct_fpr']:.4f}  "
          f"bal.acc {res_vo['balanced_accuracy']:.4f}")
    print(f"[hitrate ] AUC {res_hr['auc']:.4f}  TPR@1%FPR {res_hr['tpr_at_1pct_fpr']:.4f}  "
          f"bal.acc {res_hr['balanced_accuracy']:.4f}")
    print(f"[causal  ] AUC {res_c['auc']:.4f}  TPR@1%FPR {res_c['tpr_at_1pct_fpr']:.4f}  "
          f"bal.acc {res_c['balanced_accuracy']:.4f}")
    print(f"[freq-est] AUC {res_fe['auc']:.4f}  TPR@1%FPR {res_fe['tpr_at_1pct_fpr']:.4f}  "
          f"bal.acc {res_fe['balanced_accuracy']:.4f}   (alpha={fe_info['alpha']:.2f}, "
          f"usable={fe_info['usable_tokens']})")
    print(f"distinctive tokens/candidate: mean {diag['mean_distinctive_tokens']:.1f} "
          f"median {diag['median']:.0f} zero-frac {diag['frac_with_zero']:.3f} max {diag['max']:.0f}")
    print(f"bytes/token         : {util['bytes_per_token']:.4f}")
    print(f"tokens/record       : {util['tokens_per_record']:.2f}")
    print(f"vocab coverage      : {util['vocab_coverage']:.4f}")
    print(f"merge frontier tail : {tail[-8:]}  (clipped counts of last merges)")
    if acct:
        print(f"epsilon (best)      : {acct['best']:.2f} via {acct['which']} (eps0={acct['eps0']:.2e}, T={T})")
    print(f"saved -> {path}")


if __name__ == "__main__":
    main()
