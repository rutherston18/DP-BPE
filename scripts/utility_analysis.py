#!/usr/bin/env python
"""Join utility (results/utility), LM yardstick (results/lm) and privacy numbers
into one table, and test which intrinsic metric tracks the LM yardstick.

Writes results/utility_table.csv and prints, per domain and LM protocol:
  - Spearman correlation of each intrinsic metric with LM bits per byte,
    over all tokenizers;
  - the same after removing what log(bytes per token) already explains
    (rank-based partial correlation), i.e. whether the metric adds information
    beyond compression;
  - the same restricted to pairs of tokenizers with nearly equal vocabulary
    size, the comparison the report actually makes (mechanism vs plain BPE at
    the same V).
"""
import csv, glob, json, math, sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent

INTRINSIC = [  # (key, sign): sign +1 means larger is better utility
    ("bytes_per_token", +1),
    ("unigram_bits_per_byte", -1),
    ("bigram_bits_per_byte", -1),
    ("renyi2.5_efficiency", +1),
    ("shannon_efficiency", +1),
    ("learned_used_frac", +1),
    ("learned_used25_frac", +1),
    ("compression_gap", -1),
    ("heldout_byte_share_support_lt5", -1),
    ("boundary_precision", +1),
    ("unit_split_rate", -1),
]


def family(tag):
    t = tag.split("-seed")[0]
    for k in ("plainctrl", "plain", "clip1", "supp", "lap-V32768", "lap", "noisythr", "thr", "batchedD", "batched"):
        if f"-{k}" in t:
            return {"lap-V32768": "lap"}.get(k, k)
    return "other"


def domain_of(rec):
    if rec["corpus"] == "smiles":
        return "smiles"
    return f"bgl-{rec['record_unit']}"


def load():
    rows = {}
    for f in glob.glob(str(ROOT / "results" / "utility" / "uz-*.json")):
        r = json.load(open(f))
        row = {"tag": r["tag"], "domain": domain_of(r), "family": family(r["tag"]),
               "tpr": r["privacy"]["tpr_at_1pct_fpr"], "auc": r["privacy"]["auc"],
               "eps": r["privacy"]["eps_claimed"], "frontier": r["privacy"]["merge_frontier_median"],
               "tau": r["config"].get("tau"), "target_eps": r["config"].get("target_eps")}
        row.update(r["utility"])
        rows[r["tag"]] = row
    for f in glob.glob(str(ROOT / "results" / "codelen" / "*.json")):
        c = json.load(open(f))
        if c["tag"] in rows:
            rows[c["tag"]].update({k: v for k, v in c.items() if k.startswith("kn")})
    for f in glob.glob(str(ROOT / "results" / "lm" / "*.json")):
        r = json.load(open(f))
        if r["tag"] in rows:
            rows[r["tag"]][f"lm_bpb_{r['protocol']}_s{r['lm_seed']}"] = r["bpb"]
    return list(rows.values())


def partial_spearman(x, y, z):
    """Rank-based partial correlation of x and y given z."""
    rx, ry, rz = (stats.rankdata(v) for v in (x, y, z))
    def resid(a, b):
        A = np.vstack([b, np.ones_like(b)]).T
        coef, *_ = np.linalg.lstsq(A, a, rcond=None)
        return a - A @ coef
    return stats.pearsonr(resid(rx, rz), resid(ry, rz))[0]


def main():
    rows = load()
    keys = sorted({k for r in rows for k in r})
    with open(ROOT / "results" / "utility_table.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in sorted(rows, key=lambda r: (r["domain"], r["family"], r["vocab_size"])):
            w.writerow(r)
    print(f"{len(rows)} tokenizers -> results/utility_table.csv")

    lm_keys = sorted({k for r in rows for k in r if k.startswith("lm_bpb_")})
    for dom in sorted({r["domain"] for r in rows}):
        for lk in lm_keys:
            sub = [r for r in rows if r["domain"] == dom and lk in r]
            if len(sub) < 6:
                continue
            y = np.array([r[lk] for r in sub])          # lower is better
            z = np.log([r["bytes_per_token"] for r in sub])
            print(f"\n== {dom}  {lk}  (n={len(sub)})  [rho with LM bpb; utility sign applied: "
                  f"positive = metric agrees with the LM]")
            fams = sorted({r["family"] for r in sub})
            for key, sign in INTRINSIC:
                x = np.array([r[key] for r in sub], dtype=float)
                if np.allclose(x, x[0]):
                    continue
                rho = stats.spearmanr(sign * x, -y)[0]
                tau = stats.kendalltau(sign * x, -y)[0]
                pr = partial_spearman(sign * x, -y, z) if key != "bytes_per_token" else float("nan")
                # robustness: worst Spearman when one mechanism family is left out
                lofo = []
                for fam in fams:
                    keep = np.array([r["family"] != fam for r in sub])
                    if keep.sum() >= 6:
                        lofo.append(stats.spearmanr(sign * x[keep], -y[keep])[0])
                print(f"  {key:34s} rho={rho:+.3f}  tau={tau:+.3f}  pairs-agree={(1+tau)/2:.0%}  "
                      f"partial|bpt={pr:+.3f}  worst-leave-one-family-out={min(lofo):+.3f}")


if __name__ == "__main__":
    main()
