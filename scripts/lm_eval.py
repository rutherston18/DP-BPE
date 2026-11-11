#!/usr/bin/env python
"""Bits per byte of a small language model trained with each saved tokenizer.

  lm_eval.py TAG [TAG ...] [--protocol compute|data] [--lm-seed S]

compute: every model trains on the same number of tokens (same compute), so a
         tokenizer that compresses more lets the model read more text.
data:    every model makes the same number of passes over the same text, so
         compression buys less compute and no extra text.

Writes results/lm/<tag>--<protocol>--s<seed>.json. The special tag
'bytes-<domain>' is the byte-level tokenizer (no merges).
"""
import argparse, json, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from dpbpe import lm
from dpbpe.bpe import BPETokenizer

PROTOCOLS = {
    # compute: tokens processed in training.  data: bytes of text read in training.
    "compute": {"smiles": 4_000_000, "bgl-line": 8_000_000},
    "data": {"smiles": 16_000_000, "bgl-line": 16_000_000},
}


def domain_of(run):
    cfg = run["config"]
    if cfg["corpus"] == "smiles":
        return "smiles"
    if cfg["corpus"] == "bgl" and cfg.get("record_unit", "line") == "line":
        return "bgl-line"
    raise SystemExit("LM yardstick is defined for SMILES and BGL lines only")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("tags", nargs="+")
    p.add_argument("--protocol", default="converged", choices=list(PROTOCOLS) + ["converged"])
    p.add_argument("--lm-seed", type=int, default=0)
    p.add_argument("--n-train", type=int, default=100000)
    p.add_argument("--force", action="store_true")
    p.add_argument("--max-steps", type=int, default=3000)
    p.add_argument("--eval-every", type=int, default=250)
    a = p.parse_args()
    out_dir = ROOT / "results" / "lm"
    out_dir.mkdir(parents=True, exist_ok=True)
    for tag in a.tags:
        proto = a.protocol + (f"{a.n_train // 1000}k" if a.protocol == "converged" else "")
        out = out_dir / f"{tag}--{proto}--s{a.lm_seed}.json"
        if out.exists() and not a.force:
            print(f"skip {tag}")
            continue
        if tag.startswith("bytes-"):
            domain = tag[len("bytes-"):]
            tok = BPETokenizer({bytes([i]): i for i in range(256)}, [])
        else:
            run = json.load(open(ROOT / "results" / f"{tag}.json"))
            domain = domain_of(run)
            tok = BPETokenizer.load(ROOT / "results" / "tokenizers" / f"{tag}.json")
        tr, ev = lm.lm_corpus(domain, n_train=a.n_train)
        t0 = time.time()
        tr_ids, tr_bytes, vocab = lm.encode_stream(tok, tr)
        ev_ids, ev_bytes, _ = lm.encode_stream(tok, ev)
        enc_time = time.time() - t0
        if a.protocol == "converged":
            # last 5% of the LM training records are the early-stopping split
            n_val = len(tr) // 20
            fit_ids, _, vocab = lm.encode_stream(tok, tr[:-n_val])
            val_ids, _, _ = lm.encode_stream(tok, tr[-n_val:])
            res = lm.train_converged(fit_ids, val_ids, ev_ids, ev_bytes, vocab, seed=a.lm_seed, max_steps=a.max_steps,
                                     eval_every=a.eval_every, patience=4)
        else:
            if a.protocol == "compute":
                budget = PROTOCOLS["compute"][domain]
            else:
                budget = int(PROTOCOLS["data"][domain] * len(tr_ids) / tr_bytes)
            res = lm.train_and_eval(tr_ids, ev_ids, ev_bytes, vocab, budget_tokens=budget, seed=a.lm_seed)
        # Learnability (Gowda & May 2020): share of learned tokens the model sees
        # at least n times in its training text. Ids 0-255 are the bytes, the
        # last id is the end-of-record symbol.
        import numpy as np
        cnt = np.bincount(tr_ids, minlength=vocab)[256:vocab - 1]
        for n in (10, 100, 1000):
            res[f"learnable_c{n}"] = float((cnt >= n).mean()) if len(cnt) else float("nan")
        res.update({"tag": tag, "domain": domain, "protocol": proto, "lm_seed": a.lm_seed,
                    "vocab": vocab, "lm_train_bytes": tr_bytes, "eval_bytes": ev_bytes,
                    "lm_bytes_per_token": tr_bytes / len(tr_ids), "encode_time_s": enc_time})
        json.dump(res, open(out, "w"), indent=2)
        print(f"{tag} [{a.protocol}, s{a.lm_seed}]: bpb={res['bpb']:.4f} V={vocab} steps={res.get('steps', res.get('best_step'))} "
              f"epochs={res.get('epochs', res.get('epochs_at_best', 0)):.2f} train {res['train_time_s']:.0f}s enc {enc_time:.0f}s", flush=True)


if __name__ == "__main__":
    main()
