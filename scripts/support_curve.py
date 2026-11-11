#!/usr/bin/env python
"""The support-utility curve: plain BPE with clipping C=1, stopped as soon as
the best remaining pair is contained in fewer than k training records.

With C=1 the count behind a merge is the number of records that contain the
pair, and the largest count can only fall as training proceeds, so "stop at
support k" is plain BPE at a particular vocabulary size V_k. By Proposition
4.7 every token of that tokenizer occurs in at least k training records. By
Theorem 4.4 no data-grounded (eps, delta)-DP trainer can reliably learn a
token supported by fewer than k_min(eps, delta) records. So the curve, read at
k = k_min, is a reference for the utility that DP leaves on the table by
necessity, and the distance from a DP mechanism to the curve is what that
mechanism loses on top.

  support_curve.py <corpus> emit   -> prints run_experiment jobs for each k
"""
import json, math, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from dpbpe.bpe import BPETokenizer

KS = [1, 2, 3, 5, 8, 14, 20, 30, 50, 100, 200, 500, 1000, 2000]
BASE = {
    "smiles": "--corpus smiles --n-records 20000 --n-heldout 2000",
    "bgl-line": "--corpus bgl --record-unit line --n-records 20000 --n-heldout 2000",
}


def k_min(eps, delta):
    return math.ceil(math.log(1 + (math.exp(eps) - 1) / (2 * delta)) / eps)


def vocab_at_support(corpus, seed=1):
    tok = BPETokenizer.load(ROOT / "results" / "tokenizers" / f"uz-{corpus}-clip1-V32768-seed{seed}.json")
    counts = tok.merge_counts
    assert counts and all(a >= b for a, b in zip(counts, counts[1:])), "counts must be non-increasing"
    out = {}
    for k in KS:
        n = sum(1 for c in counts if c >= k)
        out[k] = 256 + n
    return out


def main():
    corpus, cmd = sys.argv[1], sys.argv[2]
    seed = int(sys.argv[3]) if len(sys.argv) > 3 else 1
    vk = vocab_at_support(corpus, seed)
    if cmd == "emit":
        seen = set()
        for k, V in vk.items():
            if V in seen or V <= 256:
                continue
            seen.add(V)
            tag = f"uz-{corpus}-supp-k{k}-seed{seed}"
            if (ROOT / "results" / "tokenizers" / f"{tag}.json").exists():
                continue
            print(f".venv/bin/python scripts/run_experiment.py {BASE[corpus]} --attacks freq --workers 1 "
                  f"--save-tokenizer --seed {seed} --vocab-size {V} --clip-C 1 --mechanism vanilla --tag {tag}")
    elif cmd == "show":
        for k, V in vk.items():
            print(k, V)
        print("k_min(eps, 1e-6):", {e: k_min(e, 1e-6) for e in (1, 2, 4, 8)})


if __name__ == "__main__":
    main()
