"""Merge-selection rules for BPE training.

A selector decides which candidate pair to merge at each step, given the
(optionally record-clipped) pair histogram. Vanilla BPE is the exact argmax;
the DP variants perturb that choice.

Privacy note on `LaplaceRNM`: for *monotone* counting queries -- where adding
one record can only increase counts -- report-noisy-max with Laplace(Dinf/eps0)
is eps0-DP per step, and crucially that guarantee does NOT degrade with k, the
number of distinct pairs a single record touches. Only the per-coordinate bound
Dinf = C enters. This is why we release the argmax rather than the whole noisy
histogram: releasing the histogram would cost an l1 sensitivity of k*C.
"""
import numpy as np


class Selector:
    """Base: pick an index into `counts` (restricted to `alive`)."""
    name = "base"
    #: per-step epsilon charged by this selector (0.0 for non-private)
    eps_per_step = 0.0

    def select(self, counts, alive, rng):
        raise NotImplementedError

    def describe(self):
        return {"selector": self.name, "eps_per_step": self.eps_per_step}


class Vanilla(Selector):
    """Exact argmax. Ties broken by lowest pair index for determinism."""
    name = "vanilla"

    def select(self, counts, alive, rng):
        masked = np.where(alive, counts, -1)
        best = int(np.argmax(masked))
        return best if masked[best] > 0 else None


class LaplaceRNM(Selector):
    """Report-noisy-max with Laplace noise: the naive iterative DP baseline.

    `b` is the Laplace scale. Under the monotone-counting-query RNM result this
    is eps0-DP per step with eps0 = clip_C / b. Candidate pairs are still
    restricted to those present in the data, so this is NOT yet a complete DP
    mechanism -- the candidate universe itself is data-dependent (Obstacle 2).
    `ThresholdedLaplaceRNM` is the version that addresses that.
    """
    name = "laplace_rnm"

    def __init__(self, b, clip_C=1):
        if b <= 0:
            raise ValueError("Laplace scale b must be positive")
        self.b = float(b)
        self.clip_C = clip_C
        self.eps_per_step = clip_C / float(b)

    def select(self, counts, alive, rng):
        n = counts.shape[0]
        noisy = counts.astype(np.float64) + rng.laplace(0.0, self.b, size=n)
        noisy[~alive] = -np.inf
        best = int(np.argmax(noisy))
        return best if np.isfinite(noisy[best]) else None

    def describe(self):
        return {"selector": self.name, "b": self.b, "clip_C": self.clip_C,
                "eps_per_step": self.eps_per_step}


class ThresholdedLaplaceRNM(LaplaceRNM):
    """Laplace RNM that additionally requires the noisy count to clear tau.

    This is the private-partition-selection device (Korolova'09, Gopi'20,
    Desfontaines'22): a pair is admitted only when
        clipped_count + Lap(2C/eps) >= tau,
    which is what buys the (eps, delta) guarantee over a data-dependent
    candidate universe. If nothing clears tau the merge loop stops early, so
    the realised vocabulary can be smaller than `vocab_size` -- that shortfall
    is itself a utility measurement, not a bug.

    With `noisy_threshold=False` (the original, Exp 8) tau is a constant. Then
    the STOP outcome -- every noisy count below tau -- has probability
    prod_i F(tau - c_i), and one record shifts every pair it touches, so the
    stop step is only (k*C/b)-DP for a record with k pairs, not (C/b)-DP.
    `noisy_threshold=True` compares against tau + Lap(b) instead, which makes
    STOP an ordinary noised RNM candidate with a constant (hence monotone)
    count, and restores the C/b per-step bound.
    """
    name = "laplace_rnm_threshold"

    def __init__(self, b, tau, clip_C=1, noisy_threshold=False):
        super().__init__(b, clip_C)
        self.tau = float(tau)
        self.noisy_threshold = bool(noisy_threshold)

    def select(self, counts, alive, rng):
        n = counts.shape[0]
        noisy = counts.astype(np.float64) + rng.laplace(0.0, self.b, size=n)
        noisy[~alive] = -np.inf
        best = int(np.argmax(noisy))
        bar = self.tau + (rng.laplace(0.0, self.b) if self.noisy_threshold else 0.0)
        if not np.isfinite(noisy[best]) or noisy[best] < bar:
            return None
        return best

    def describe(self):
        d = super().describe()
        d["tau"] = self.tau
        d["noisy_threshold"] = self.noisy_threshold
        return d


class MinSupport(Selector):
    """Exact argmax, but stop as soon as the best remaining pair has a count
    below k. With clipping C = 1 the count is the number of records that
    contain the pair, so every token is supported by at least k records
    (Prop. 4.7): Tong et al.'s minimum-count defence, made per record. Not DP."""
    name = "min_support"

    def __init__(self, k):
        self.k = float(k)

    def select(self, counts, alive, rng):
        masked = np.where(alive, counts, -1)
        best = int(np.argmax(masked))
        return best if masked[best] >= self.k else None

    def describe(self):
        return {"selector": self.name, "eps_per_step": 0.0, "min_support": self.k}
