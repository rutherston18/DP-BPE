"""Byte-level BPE with record-level contribution bounding and pluggable merge selection.

Differences from a stock BPE trainer, both needed for the DP analysis:

1. The merge statistic is *record-clipped*:
       count_C(u,v) = sum_r min(count_r(u,v), C)
   With C=1 this binarises presence and the statistic becomes "how many records
   contain this pair". Clipping is what makes the per-coordinate sensitivity
   Dinf = C finite; raw BPE has unbounded sensitivity because one record can
   repeat a pair arbitrarily often.

2. Merge selection is delegated to a `Selector`, so vanilla BPE and the DP
   variants run through exactly the same training path and differ only in the
   selection rule. This keeps the comparison honest.
"""
import heapq
from collections import Counter
import numpy as np

GROWTH = 1.5


class BPETrainer:
    def __init__(self, vocab_size, selector=None, clip_C=None, seed=0, verbose=False):
        """`clip_C=None` means NO record-level clipping: the merge statistic is the
        raw pair frequency, exactly as in stock BPE. That is the correct
        undefended baseline. Any integer C applies the contribution bound
        count_C(u,v) = sum_r min(count_r(u,v), C), which is already a defense and
        belongs to the mechanism, not the baseline."""
        from .selectors import Vanilla
        self.vocab_size = int(vocab_size)
        self.selector = selector if selector is not None else Vanilla()
        self.clip_C = None if clip_C in (None, 0) else int(clip_C)
        self.seed = int(seed)
        self.verbose = verbose

    # ---------- internal pair-histogram bookkeeping ----------

    def _pair_slot(self, pair):
        idx = self._pair_index.get(pair)
        if idx is None:
            idx = len(self._pair_list)
            self._pair_index[pair] = idx
            self._pair_list.append(pair)
            if idx >= self._counts.shape[0]:
                new_cap = max(int(self._counts.shape[0] * GROWTH), idx + 1024)
                grown = np.zeros(new_cap, dtype=np.int64)
                grown[: self._counts.shape[0]] = self._counts
                self._counts = grown
                self._occ.extend({} for _ in range(new_cap - len(self._occ)))
        return idx

    @staticmethod
    def _seq_pairs(seq):
        c = Counter()
        for a, b in zip(seq, seq[1:]):
            c[(a, b)] += 1
        return c

    def _detach(self, rid):
        """Remove record `rid`'s contribution from the histogram."""
        for pair, cnt in self._seq_pairs(self._seqs[rid]).items():
            idx = self._pair_index[pair]
            occ = self._occ[idx]
            prev = occ.pop(rid, 0)
            self._counts[idx] -= prev if self.clip_C is None else min(prev, self.clip_C)

    def _attach(self, rid):
        """Add record `rid`'s contribution back into the histogram."""
        for pair, cnt in self._seq_pairs(self._seqs[rid]).items():
            idx = self._pair_slot(pair)
            self._occ[idx][rid] = cnt
            self._counts[idx] += cnt if self.clip_C is None else min(cnt, self.clip_C)

    @staticmethod
    def _apply_merge(seq, a, b, new_id):
        out = []
        i, n = 0, len(seq)
        while i < n:
            if i < n - 1 and seq[i] == a and seq[i + 1] == b:
                out.append(new_id)
                i += 2
            else:
                out.append(seq[i])
                i += 1
        return out

    # ---------- training ----------

    def train(self, records):
        """Train on `records` (list of str or bytes). Returns a `BPETokenizer`."""
        rng = np.random.default_rng(self.seed)

        raw = [r.encode("utf-8") if isinstance(r, str) else r for r in records]

        # Byte-level alphabet: all 256 bytes are always in the vocabulary, so the
        # base vocab is data-independent and costs no privacy budget.
        vocab = {bytes([i]): i for i in range(256)}
        id_to_bytes = [bytes([i]) for i in range(256)]

        self._seqs = [list(r) for r in raw]
        self._pair_index = {}
        self._pair_list = []
        self._counts = np.zeros(4096, dtype=np.int64)
        self._occ = [{} for _ in range(4096)]

        for rid in range(len(self._seqs)):
            self._attach(rid)

        merges = []
        merge_stats = []
        n_merges = self.vocab_size - 256
        stopped_early = None

        for step in range(n_merges):
            n = len(self._pair_list)
            counts = self._counts[:n]
            alive = counts > 0
            if not alive.any():
                stopped_early = "no candidate pairs remain"
                break

            choice = self.selector.select(counts, alive, rng)
            if choice is None:
                stopped_early = f"selector returned no pair at step {step}"
                break

            a, b = self._pair_list[choice]
            true_count = int(self._counts[choice])
            new_id = len(id_to_bytes)
            new_tok = id_to_bytes[a] + id_to_bytes[b]
            id_to_bytes.append(new_tok)
            vocab[new_tok] = new_id
            merges.append((id_to_bytes[a], id_to_bytes[b]))
            merge_stats.append({"step": step, "clipped_count": true_count,
                                "rank": int((counts > true_count).sum())})

            # Rewrite only the records that actually contain this pair.
            affected = list(self._occ[choice].keys())
            for rid in affected:
                self._detach(rid)
                self._seqs[rid] = self._apply_merge(self._seqs[rid], a, b, new_id)
                self._attach(rid)

            if self.verbose and step % 500 == 0:
                print(f"  step {step:6d}  count={true_count:8d}  pairs={n}", flush=True)

        tok = BPETokenizer(vocab, merges)
        tok.meta = {
            "vocab_size_requested": self.vocab_size,
            "vocab_size_realised": len(vocab),
            "merges_requested": n_merges,
            "merges_realised": len(merges),
            "clip_C": self.clip_C,
            "seed": self.seed,
            "stopped_early": stopped_early,
            **self.selector.describe(),
        }
        tok.merge_stats = merge_stats
        return tok


class BPETokenizer:
    """A trained byte-level BPE tokenizer: a vocabulary plus an ordered merge list."""

    def __init__(self, vocab, merges):
        self.vocab = vocab                      # bytes -> id
        self.merges = merges                    # ordered list of (bytes, bytes)
        self._ranks = {p: i for i, p in enumerate(merges)}
        self.meta = {}
        self.merge_stats = []

    def encode(self, text):
        data = text.encode("utf-8") if isinstance(text, str) else text
        if not data:
            return []
        parts = [bytes([c]) for c in data]
        n = len(parts)
        prev = [i - 1 for i in range(n)]
        nxt = [i + 1 for i in range(n)]
        alive = [True] * n
        heap = []
        for i in range(n - 1):
            r = self._ranks.get((parts[i], parts[i + 1]))
            if r is not None:
                heap.append((r, i, i + 1))
        heapq.heapify(heap)
        while heap:
            r, i, j = heapq.heappop(heap)
            if not alive[i] or j >= n or not alive[j] or nxt[i] != j:
                continue
            if self._ranks.get((parts[i], parts[j])) != r:
                continue
            parts[i] = parts[i] + parts[j]
            alive[j] = False
            k = nxt[j]
            nxt[i] = k
            if k < n:
                prev[k] = i
            p = prev[i]
            if p >= 0 and alive[p]:
                rr = self._ranks.get((parts[p], parts[i]))
                if rr is not None:
                    heapq.heappush(heap, (rr, p, i))
            if k < n and alive[k]:
                rr = self._ranks.get((parts[i], parts[k]))
                if rr is not None:
                    heapq.heappush(heap, (rr, i, k))
        return [self.vocab[parts[i]] for i in range(n) if alive[i]]

    def token_strings(self):
        """Vocabulary as a set of tokens, for the overlap attack."""
        return set(self.vocab.keys())

    def save(self, path):
        import json
        with open(path, "w") as f:
            json.dump({
                "vocab": {k.hex(): v for k, v in self.vocab.items()},
                "merges": [[a.hex(), b.hex()] for a, b in self.merges],
                "meta": self.meta,
                # Exact (un-noised) count behind each merge. A diagnostic for
                # experiments only; it is not part of any private release.
                "merge_counts": [m.get("clipped_count") for m in (self.merge_stats or [])],
            }, f)

    @classmethod
    def load(cls, path):
        import json
        with open(path) as f:
            d = json.load(f)
        vocab = {bytes.fromhex(k): v for k, v in d["vocab"].items()}
        merges = [(bytes.fromhex(a), bytes.fromhex(b)) for a, b in d["merges"]]
        tok = cls(vocab, merges)
        tok.meta = d.get("meta", {})
        tok.merge_counts = d.get("merge_counts") or []
        return tok

    def truncated(self, n_merges):
        """The tokenizer made of the first `n_merges` merges (plain BPE stopped
        early). Only valid for trainers that add one new token per merge."""
        merges = self.merges[:n_merges]
        vocab = {bytes([i]): i for i in range(256)}
        for a, b in merges:
            vocab.setdefault(a + b, len(vocab))
        t = BPETokenizer(vocab, merges)
        t.meta = dict(self.meta, truncated_to=n_merges)
        return t
