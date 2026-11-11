"""Batched DP-BPE: release many merges per round instead of one per step.

The per-merge mechanism asks T adaptive questions, so its noise grows like
sqrt(T). This mechanism asks only R << T: in each round every pair's record
support is measured once, Gaussian noise is added, and every pair that clears
a threshold is released together.

One round, given the merges released so far (public state):
  1. Segment every record with the current merge list.
  2. Each record nominates the distinct adjacent pairs it contains, at most k0
     of them (a uniformly random subset if it has more). The choice uses only
     that record and its own coins.
  3. h(p) = number of records that nominated p.
  4. Every pair with h(p) > 0 gets h(p) + N(0, sigma^2). Pairs whose noisy
     count is at least tau are released, with their noisy counts.
  5. Post-processing: sort the released pairs by noisy count, keep the top
     `per_round`, append them to the merge list.

Privacy (see `accountant.batched_claim` and the report): adding a record
changes at most k0 coordinates of h by 1 each, so the L2 sensitivity is
sqrt(k0) and a round is (k0 / 2 sigma^2)-zCDP on the pairs both datasets
share; pairs that exist only because of the added record each have count 1
and clear tau with probability Phi-bar((tau - 1) / sigma).
"""
import math
from collections import Counter

import numpy as np

from dpbpe.bpe import BPETokenizer


class BatchedDPTrainer:
    def __init__(self, vocab_size, rounds, k0, sigma, tau, per_round=None, seed=0, disjoint=False):
        """`disjoint=True` keeps, within a round, only merges that cannot compete
        for the same token occurrence: a released pair (u, v) is deferred if u is
        the right half, or v the left half, of a pair already kept this round
        (they would overlap on 'x u v' / 'u v y'). Deferred pairs are counted
        again next round on the new segmentation. The choice uses only the
        released pairs and their noisy counts, so it is post-processing and the
        privacy guarantee is unchanged. This is the 'disjoint pairs' step of the
        original proposal (slide 19)."""
        self.disjoint = bool(disjoint)
        self.vocab_size = int(vocab_size)
        self.rounds = int(rounds)
        self.k0 = int(k0)
        self.sigma = float(sigma)
        self.tau = float(tau)
        cap = self.vocab_size - 256
        self.per_round = int(per_round) if per_round else int(math.ceil(cap / self.rounds))
        self.seed = seed

    def train(self, records):
        noise_rng = np.random.default_rng([int(self.seed), 101])
        pick_rng = np.random.default_rng([int(self.seed), 202])
        raw = [r.encode("utf-8") if isinstance(r, str) else r for r in records]

        vocab = {bytes([i]): i for i in range(256)}
        id_to_bytes = [bytes([i]) for i in range(256)]
        merges, merge_stats, per_round_log = [], [], []

        for rnd in range(self.rounds):
            if len(vocab) >= self.vocab_size:
                break
            tok = BPETokenizer(vocab, merges)
            h = Counter()
            for rec in raw:
                ids = tok.encode(rec)
                pairs = sorted(set(zip(ids, ids[1:])))
                if len(pairs) > self.k0:
                    keep = pick_rng.choice(len(pairs), size=self.k0, replace=False)
                    pairs = [pairs[i] for i in keep]
                h.update(pairs)

            keys = sorted(h)                       # fixed order before drawing noise
            counts = np.array([h[k] for k in keys], dtype=np.float64)
            noisy = counts + noise_rng.normal(0.0, self.sigma, size=len(keys)) if self.sigma > 0 else counts
            cleared = np.flatnonzero(noisy >= self.tau)
            order = cleared[np.argsort(-noisy[cleared], kind="stable")]

            added = deferred = 0
            used_left, used_right = set(), set()
            for i in order:
                if added >= self.per_round or len(vocab) >= self.vocab_size:
                    break
                a, b = keys[i]
                if self.disjoint:
                    if a in used_right or b in used_left:
                        deferred += 1
                        continue
                    used_left.add(a)
                    used_right.add(b)
                new_tok = id_to_bytes[a] + id_to_bytes[b]
                merges.append((id_to_bytes[a], id_to_bytes[b]))
                if new_tok not in vocab:           # two pairs can spell the same string
                    vocab[new_tok] = len(id_to_bytes)
                    id_to_bytes.append(new_tok)
                merge_stats.append({"step": len(merges) - 1, "round": rnd,
                                    "clipped_count": int(counts[i]), "noisy_count": float(noisy[i])})
                added += 1
            per_round_log.append({"round": rnd, "candidates": len(keys),
                                  "cleared": int(len(cleared)), "added": added, "deferred": deferred})

        # The DP release is the ordered merge list (and the noisy counts of the
        # released pairs). `merge_stats[*]["clipped_count"]` and `round_log` hold
        # exact, un-noised counts: they are diagnostics for the experiments and
        # must not be published with the tokenizer.
        tok = BPETokenizer(vocab, merges)
        tok.meta = {
            "vocab_size_requested": self.vocab_size, "vocab_size_realised": len(vocab),
            "merges_requested": self.vocab_size - 256, "merges_realised": len(merges),
            "clip_C": 1, "seed": self.seed, "stopped_early": None,
            "selector": "batched_gaussian" + ("_disjoint" if self.disjoint else ""),
            "rounds": self.rounds, "k0": self.k0,
            "sigma": self.sigma, "tau": self.tau, "per_round": self.per_round,
            "round_log": per_round_log, "eps_per_step": 0.0,
        }
        tok.merge_stats = merge_stats
        return tok
