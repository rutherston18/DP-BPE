#!/usr/bin/env python
"""Score saved tokenizers with the task-independent utility suite.

For each tag, reads results/<tag>.json (the run's config and attack results)
and results/tokenizers/<tag>.json (the released merge list), rebuilds the exact
training members and a larger held-out set from the same pool, and writes
results/utility/<tag>.json.

The held-out set extends the run's own 2,000 held-out records with further
records of the same pool, none of which any tokenizer of that seed saw.
"""
import argparse, json, sys, time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from dpbpe import data, utility_suite
from dpbpe.bpe import BPETokenizer


def corpus_kwargs(cfg):
    if cfg["corpus"] == "bgl":
        return {"unit": cfg.get("record_unit", "line"), "lines_per_node": cfg.get("lines_per_node", 8),
                "max_line_bytes": cfg.get("max_line_bytes", 512), "node_id": cfg.get("node_id", "keep")}
    return {}


def members_of(cfg):
    """Exactly the member split of scripts/run_experiment.py for group size 1."""
    n, seed = cfg["n_records"], cfg["seed"]
    assert cfg.get("group_size", 1) == 1 and not cfg.get("canary_r")
    rng = np.random.default_rng(seed)
    if cfg.get("split", "half") == "bernoulli":
        coins = np.random.default_rng([seed, 20231])
        return np.flatnonzero(coins.random(n) < 0.5)
    return np.sort(rng.permutation(n)[: n // 2])


def domain_of(cfg):
    return "smiles" if cfg["corpus"] == "smiles" else "logs"


def load_split(cfg, n_heldout):
    recs = data.get_corpus(cfg["corpus"], cfg["n_records"] + n_heldout, seed=cfg["seed"],
                           **corpus_kwargs(cfg))
    members = members_of(cfg)
    train = [recs[i] for i in members]
    held = recs[cfg["n_records"]: cfg["n_records"] + n_heldout]
    return train, held


def main():
    p = argparse.ArgumentParser()
    p.add_argument("tags", nargs="+")
    p.add_argument("--heldout", type=int, default=10000)
    p.add_argument("--force", action="store_true")
    a = p.parse_args()
    out_dir = ROOT / "results" / "utility"
    out_dir.mkdir(parents=True, exist_ok=True)
    for tag in a.tags:
        out = out_dir / f"{tag}.json"
        if out.exists() and not a.force:
            print(f"skip {tag}")
            continue
        t0 = time.time()
        run = json.load(open(ROOT / "results" / f"{tag}.json"))
        cfg = run["config"]
        tok = BPETokenizer.load(ROOT / "results" / "tokenizers" / f"{tag}.json")
        n_ho = a.heldout if cfg["corpus"] != "bgl" or cfg.get("record_unit") == "line" else min(a.heldout, 4000)
        train, held = load_split(cfg, n_ho)
        # Reconstruction check: the run's own held-out records are the first
        # n_heldout of ours, so its bytes per token must come back exactly.
        own = utility_suite.Encoded(tok, held[: cfg["n_heldout"]])
        bpt_check = utility_suite.bytes_per_token(own)
        stored = run["utility"]["bytes_per_token"]
        if abs(bpt_check - stored) > 1e-9:
            raise SystemExit(f"{tag}: held-out reconstruction mismatch {bpt_check} vs {stored}")
        rep = utility_suite.full_report(tok, train, held, domain_of(cfg))
        fe = run.get("attack_frequency_estimation") or {}
        res = {"tag": tag, "config": cfg,
               "mechanism": cfg["mechanism"], "corpus": cfg["corpus"],
               "record_unit": cfg.get("record_unit", "molecule" if cfg["corpus"] == "smiles" else "line"),
               "privacy": {"auc": fe.get("auc"), "tpr_at_1pct_fpr": fe.get("tpr_at_1pct_fpr"),
                           "eps_claimed": (run.get("accountant") or {}).get("best"),
                           "merge_frontier_median": run.get("merge_frontier_median")},
               "n_train": len(train), "n_heldout": len(held), "utility": rep}
        json.dump(res, open(out, "w"), indent=2)
        print(f"{tag}: V={rep['vocab_size']} bpt={rep['bytes_per_token']:.3f} "
              f"ucl={rep['unigram_bits_per_byte']:.3f} used={rep['learned_used_frac']:.3f} "
              f"renyi={rep['renyi2.5_efficiency']:.3f} bprec={rep['boundary_precision']:.3f} "
              f"low<5={rep['heldout_byte_share_support_lt5']:.4f} ({time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
