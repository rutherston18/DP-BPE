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
        return ThresholdedLaplaceRNM(b=cfg["noise_b"], tau=cfg["tau"], clip_C=cfg["clip_C"],
                                     noisy_threshold=cfg.get("noisy_threshold", False))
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
    p.add_argument("--corpus", default="smiles", choices=["smiles", "logs", "bgl"])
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
    p.add_argument("--attacks", default="all", choices=["all", "freq", "shadow"],
                   help="'freq' runs Frequency Estimation only and skips shadow "
                        "training entirely (it needs no shadows), which makes "
                        "large-V runs cheap. 'shadow' runs the shadow-based attacks only.")
    p.add_argument("--group-size", type=int, default=1,
                   help="Records per candidate unit. 1 = record-level (our threat model); "
                        "200 = corpus-slice level (reproduces Tong et al.). Sweeping this "
                        "measures where tokenizer MIA stops working.")
    p.add_argument("--log-repeats", type=int, default=1)
    p.add_argument("--log-unique-rate", type=float, default=1.0)
    p.add_argument("--record-unit", default="line", choices=["line", "node"],
                   help="BGL only: one log line, or one machine's lines, per record.")
    p.add_argument("--lines-per-node", type=int, default=8)
    p.add_argument("--max-line-bytes", type=int, default=512)
    p.add_argument("--noisy-threshold", action="store_true",
                   help="laplace_threshold: compare against tau + Lap(b), not tau.")
    p.add_argument("--target-eps", type=float, default=None,
                   help="laplace_threshold: derive b and tau so that the MAX number of "
                        "requested merges is (target-eps, target-delta)-DP.")
    p.add_argument("--target-delta", type=float, default=1e-6)
    a = p.parse_args()

    cfg = {"corpus": a.corpus, "n_records": a.n_records, "n_heldout": a.n_heldout,
           "vocab_size": a.vocab_size, "n_shadows": a.n_shadows, "clip_C": a.clip_C,
           "mechanism": a.mechanism, "noise_b": a.noise_b, "tau": a.tau, "seed": a.seed,
           "group_size": a.group_size, "noisy_threshold": a.noisy_threshold,
           "target_eps": a.target_eps, "target_delta": a.target_delta}
    if a.corpus == "bgl":
        cfg.update(record_unit=a.record_unit, lines_per_node=a.lines_per_node,
                   max_line_bytes=a.max_line_bytes)

    # Public bound on distinct byte pairs one record can introduce: its length - 1.
    k_max = None
    if a.corpus == "bgl":
        k_max = data.max_record_bytes("bgl", unit=a.record_unit, lines_per_node=a.lines_per_node,
                                      max_line_bytes=a.max_line_bytes) - 1
    T_max = a.vocab_size - 256
    if a.mechanism == "laplace_threshold" and a.target_eps is not None:
        if k_max is None:
            raise SystemExit("--target-eps needs a public record-length bound (use --corpus bgl)")
        prm = accountant.threshold_params_for_target(a.target_eps, a.target_delta, T_max,
                                                     max(a.clip_C, 1), k_max, a.noisy_threshold)
        a.noise_b, a.tau = prm["b"], prm["tau"]
        cfg.update(noise_b=a.noise_b, tau=a.tau, delta_prime=prm["delta_prime"])
        print(f"derived b={a.noise_b:.2f} tau={a.tau:.1f} for eps={a.target_eps} "
              f"delta={a.target_delta} over T_max={T_max} ({prm['composition']})", flush=True)
    tag = a.tag or (f"{a.corpus}-{a.mechanism}-N{a.n_records}-V{a.vocab_size}"
                    f"-S{a.n_shadows}-G{a.group_size}-C{a.clip_C}-seed{a.seed}")
    print(f"=== {tag} ===", flush=True)

    kw = {}
    if a.corpus == "logs":
        kw = {"repeats": a.log_repeats, "unique_id_rate": a.log_unique_rate}
    if a.corpus == "bgl":
        kw = {"unit": a.record_unit, "lines_per_node": a.lines_per_node,
              "max_line_bytes": a.max_line_bytes}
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

    need_shadows = a.attacks in ("all", "shadow")
    t0 = time.time()
    jobs = [(cfg, records, target_members, a.seed * 100003)]
    if need_shadows:
        jobs += [(cfg, records, m, a.seed * 100003 + 1 + i) for i, m in enumerate(shadow_members)]
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        packed = list(ex.map(_train_one, jobs))
    toks = [_rehydrate(x) for x in packed]
    target, shadows = toks[0], toks[1:]
    print(f"trained {len(toks)} tokenizers in {time.time()-t0:.1f}s "
          f"(target vocab {len(target.vocab)}, stop={target.meta.get('stopped_early')})", flush=True)

    t0 = time.time()
    res_vo = res_hr = res_c = res_fe = None
    diag = fe_info = None

    if need_shadows:
        M, A, Tv = vocab_overlap.build_matrices(shadows, shadow_gids, target, n_groups)
        print(f"token universe: {M.shape[1]} tokens across {M.shape[0]} shadows", flush=True)
        res_vo = vocab_overlap.evaluate(vocab_overlap.score_records(M, A, Tv), target_gids, n_groups)
        res_hr = vocab_overlap.evaluate(vocab_overlap.score_records_hitrate(M, A, Tv), target_gids, n_groups)
        diag = vocab_overlap.distinctive_token_stats(M, A)
        tok_list = sorted(set().union(*[t.token_strings() for t in shadows],
                                      target.token_strings()))
        res_c = vocab_overlap.evaluate(
            vocab_overlap.score_records_causal(M, A, Tv, records, groups, tok_list),
            target_gids, n_groups)

    if a.attacks in ("all", "freq"):
        scores_fe, fe_info = frequency_estimation.score_candidates(
            target, records, groups, np.arange(R))
        res_fe = frequency_estimation.evaluate(scores_fe, target_gids, n_groups)
    print(f"attacks in {time.time()-t0:.1f}s", flush=True)

    util = utility.utility_report(target, heldout)

    # Record the audit alongside the claim: an accountant gives an upper bound
    # on epsilon, a measured attack gives a lower bound, and the pair is what
    # tells you whether the accounting is trustworthy.
    T = len(target.merges)
    acct = None
    audit_delta = 1e-6
    if a.mechanism == "laplace_threshold" and k_max is not None:
        C = max(cfg["clip_C"], 1)
        dp = cfg.get("delta_prime", 1e-6) or 1e-6
        # Strict: charge every requested merge (the stopping point is data-dependent).
        # Realised: charge only merges made, plus the stop step if it happened.
        T_real = T + (1 if target.meta.get("stopped_early") else 0)
        acct = {"strict": accountant.threshold_claim(T_max, a.noise_b, a.tau, C, k_max,
                                                     a.noisy_threshold, dp),
                "realised": accountant.threshold_claim(T_real, a.noise_b, a.tau, C, k_max,
                                                       a.noisy_threshold, dp),
                "k_max": k_max}
        acct["best"] = acct["strict"]["eps"]
        acct["which"] = "strict"
        acct["eps0"] = C / a.noise_b
        audit_delta = acct["strict"]["delta"]
    elif a.mechanism != "vanilla":
        eps0 = max(cfg["clip_C"], 1) / a.noise_b
        acct = accountant.total_epsilon(T, eps0)
        acct["eps0"] = eps0

    audit = None
    if res_fe:
        audit = {
            "attack": "frequency_estimation", "delta_used": audit_delta,
            "eps_lower_bound_95ci": accountant.empirical_epsilon_lower_bound(
                res_fe["tpr_at_1pct_fpr"], 0.01,
                res_fe.get("n_members") or n_groups // 2,
                res_fe.get("n_non_members") or n_groups // 2, delta=audit_delta),
        }

    tail = [m["clipped_count"] for m in (target.merge_stats or [])][-20:]
    out = {"tag": tag, "config": cfg, "target_meta": target.meta,
           "n_groups": n_groups, "merge_frontier_counts_tail": tail,
           "merges_realised": T, "attacks_run": a.attacks,
           "attack_vocab_overlap": res_vo,
           "attack_vocab_overlap_hitrate": res_hr, "distinctive_token_stats": diag,
           "attack_vocab_overlap_causal": res_c,
           "attack_frequency_estimation": res_fe, "freq_est_info": fe_info,
           "utility": util, "accountant": acct, "audit": audit,
           "merge_frontier_median": float(np.median(tail)) if tail else None}

    (ROOT / "results").mkdir(exist_ok=True)
    path = ROOT / "results" / f"{tag}.json"
    with open(path, "w") as f:
        json.dump(out, f, indent=2)

    print("\n--- RESULT ---")
    for lab, r in [("jaccard ", res_vo), ("hitrate ", res_hr),
                   ("causal  ", res_c), ("freq-est", res_fe)]:
        if r:
            print(f"[{lab}] AUC {r['auc']:.4f}  TPR@1%FPR {r['tpr_at_1pct_fpr']:.4f}  "
                  f"bal.acc {r['balanced_accuracy']:.4f}")
    if diag:
        print(f"distinctive tokens/candidate: mean {diag['mean_distinctive_tokens']:.1f} "
              f"median {diag['median']:.0f} zero-frac {diag['frac_with_zero']:.3f} max {diag['max']:.0f}")
    print(f"bytes/token         : {util['bytes_per_token']:.4f}")
    print(f"tokens/record       : {util['tokens_per_record']:.2f}")
    print(f"vocab coverage      : {util['vocab_coverage']:.4f}")
    print(f"merge frontier tail : {tail[-8:]}  (clipped counts of last merges)")
    if audit:
        print(f"audited eps >=      : {audit['eps_lower_bound_95ci']:.3f}  (95% CI, from Freq-Est)")
    if acct and "strict" in acct:
        for k in ("strict", "realised"):
            c = acct[k]
            print(f"claim [{k:8s}]   : eps {c['eps']:.3f} delta {c['delta']:.2e} (T={c['T']}, "
                  f"stop-step cost {c['stop_step_cost']:.3f}, ignoring it {c['eps_ignoring_stop_step']:.3f})")
    elif acct:
        print(f"epsilon (best)      : {acct['best']:.2f} via {acct['which']} (eps0={acct['eps0']:.2e}, T={T})")
    print(f"saved -> {path}")


if __name__ == "__main__":
    main()
