#!/usr/bin/env python
"""Code length of the LM evaluation text under unigram / KN-bigram / KN-trigram
models over each tokenizer's tokens, fitted on the first N records of the LM
training text (N = 20k and 100k by default): the model-free counterpart of the
LM yardstick at the same data budget. Writes results/codelen/<tag>.json."""
import json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from dpbpe import lm, utility_suite as us
from dpbpe.bpe import BPETokenizer

budgets = [20000, 100000]
out_dir = ROOT / "results" / "codelen"; out_dir.mkdir(parents=True, exist_ok=True)
for tag in sys.argv[1:]:
    f = out_dir / f"{tag}.json"
    if f.exists():
        continue
    if tag.startswith("bytes-"):
        domain = tag[6:]; tok = BPETokenizer({bytes([i]): i for i in range(256)}, [])
    else:
        cfg = json.load(open(ROOT / "results" / f"{tag}.json"))["config"]
        domain = "smiles" if cfg["corpus"] == "smiles" else "bgl-line"
        tok = BPETokenizer.load(ROOT / "results" / "tokenizers" / f"{tag}.json")
    tr, ev = lm.lm_corpus(domain, n_train=100000)
    enc_tr = us.Encoded(tok, tr); enc_ev = us.Encoded(tok, ev)
    res = {"tag": tag, "domain": domain}
    for n in budgets:
        r = us.kn_code_lengths(enc_tr.seqs[:n], enc_ev.seqs, enc_ev.total_bytes + len(enc_ev.seqs), len(tok.vocab))
        res.update({f"{k}_{n // 1000}k": v for k, v in r.items()})
    json.dump(res, open(f, "w"), indent=1)
    print(tag, {k: round(v, 4) for k, v in res.items() if k.startswith("kn")}, flush=True)
