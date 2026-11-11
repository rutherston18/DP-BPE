#!/usr/bin/env python
"""Does a model-free utility number agree with a converged language model?

Two questions, kept apart because they have different answers:

 A. Across vocabulary sizes: does the metric rank tokenizers of different V
    the way the converged LM does? (This depends on the model's data budget.)
 B. At a fixed vocabulary size: does the metric judge a private mechanism
    against plain BPE of the same V the way the LM does? This is the comparison
    the report makes. For each non-plain tokenizer t we compute its excess over
    the plain-BPE curve at V_t (log-V interpolation) under the metric and under
    the LM, and report sign agreement and Spearman between the excesses.

Inputs: results/utility/*.json, results/codelen/*.json, results/lm/*converged*.json
"""
import glob, json, math, sys
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
LOWER_BETTER = {"bytes_per_token": False}


def family(tag):
    t = tag.split("-seed")[0]
    for k in ("plain", "clip1", "supp", "lap", "noisythr", "thr", "batchedD", "batched"):
        if f"-{k}" in t:
            return k
    return "bytes" if tag.startswith("bytes-") else "other"


def load(lm_proto):
    rows = {}
    for f in glob.glob(str(ROOT / "results" / "lm" / f"*--{lm_proto}--s0.json")):
        d = json.load(open(f))
        rows[d["tag"]] = {"tag": d["tag"], "domain": d["domain"], "lm": d["bpb"], "family": family(d["tag"])}
    for tag, r in rows.items():
        u = ROOT / "results" / "utility" / f"{tag}.json"
        if u.exists():
            uu = json.load(open(u))["utility"]
            r.update({k: uu[k] for k in ("bytes_per_token", "unigram_bits_per_byte", "bigram_bits_per_byte",
                                         "renyi2.5_efficiency", "learned_used25_frac", "unit_split_rate",
                                         "vocab_size")})
        elif tag.startswith("bytes-"):
            r.update({"bytes_per_token": 1.0, "vocab_size": 256})
        c = ROOT / "results" / "codelen" / f"{tag}.json"
        if c.exists():
            r.update({k: v for k, v in json.load(open(c)).items() if k.startswith("kn")})
    return list(rows.values())


def oriented(r, key):
    """Metric oriented so that larger = better utility (as the LM's -bpb)."""
    v = r.get(key)
    if v is None:
        return None
    if key in ("bytes_per_token", "renyi2.5_efficiency", "learned_used25_frac"):
        return v
    return -v


def interp_plain(plain, V, key):
    pts = sorted((p["vocab_size"], p[key]) for p in plain if p.get(key) is not None)
    xs = [math.log(v) for v, _ in pts]
    ys = [y for _, y in pts]
    lv = math.log(V)
    if lv < xs[0] or lv > xs[-1]:
        return None
    return float(np.interp(lv, xs, ys))


def main():
    proto = sys.argv[1] if len(sys.argv) > 1 else "converged20k"
    budget = "20k" if "20k" in proto else "100k"
    rows = load(proto)
    keys = ["bytes_per_token", "unigram_bits_per_byte", f"kn1_bits_per_byte_{budget}",
            f"kn2_bits_per_byte_{budget}", f"kn3_bits_per_byte_{budget}", "bigram_bits_per_byte",
            "renyi2.5_efficiency", "learned_used25_frac", "unit_split_rate"]
    for dom in sorted({r["domain"] for r in rows}):
        sub = [r for r in rows if r["domain"] == dom]
        print(f"\n=== {dom}  yardstick={proto}  n={len(sub)}")
        print("A. across all tokenizers: Spearman with -LM bpb (+1 = same ranking)")
        for k in keys:
            pts = [(oriented(r, k), -r["lm"]) for r in sub if oriented(r, k) is not None]
            if len(pts) > 5:
                rho = stats.spearmanr(*zip(*pts))[0]
                print(f"   {k:30s} rho={rho:+.2f}  (n={len(pts)})")
        plain = [r for r in sub if r["family"] == "plain"]
        mech = [r for r in sub if r["family"] not in ("plain", "bytes")]
        print("B. at fixed V: excess over plain BPE of the same V, metric vs LM")
        lm_ex = {}
        for r in mech:
            base = interp_plain(plain, r["vocab_size"], "lm")
            if base is not None:
                lm_ex[r["tag"]] = -(r["lm"] - base)
        for k in keys:
            if k == "unit_split_rate" and dom != "smiles":
                continue
            pairs = []
            for r in mech:
                if r["tag"] not in lm_ex or r.get(k) is None:
                    continue
                base = interp_plain(plain, r["vocab_size"], k)
                if base is None:
                    continue
                m_ex = oriented(r, k) - (base if k in ("bytes_per_token", "renyi2.5_efficiency", "learned_used25_frac") else -base)
                pairs.append((m_ex, lm_ex[r["tag"]], r["tag"]))
            if len(pairs) >= 4:
                agree = np.mean([np.sign(a) == np.sign(b) for a, b, _ in pairs])
                rho = stats.spearmanr([a for a, _, _ in pairs], [b for _, b, _ in pairs])[0]
                print(f"   {k:30s} sign agrees {agree:.0%}  rho={rho:+.2f}  (n={len(pairs)})")
        print("   LM excess over plain at same V (negative = worse than plain):")
        for t, v in sorted(lm_ex.items(), key=lambda kv: kv[1]):
            print(f"      {t[3:-6]:30s} {v:+.3f} bits/byte")


if __name__ == "__main__":
    main()
