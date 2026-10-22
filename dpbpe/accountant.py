"""Composition accountants over T adaptive merge steps.

Caveat worth keeping in view: these compose the *merge-selection* queries only.
They do not by themselves account for the data-dependent candidate universe --
that is what the threshold in ThresholdedLaplaceRNM is for, and it is the
source of the delta term.
"""
import math


def basic(T, eps0):
    """Basic (linear) composition."""
    return T * eps0


def advanced(T, eps0, delta_prime=1e-6):
    """Advanced composition (Dwork-Rothblum-Vadhan)."""
    return math.sqrt(2 * T * math.log(1 / delta_prime)) * eps0 + T * eps0 * (math.exp(eps0) - 1)


def total_epsilon(T, eps0, delta_prime=1e-6):
    """Report both and the one you would actually quote (the min)."""
    b = basic(T, eps0)
    a = advanced(T, eps0, delta_prime)
    return {"basic": b, "advanced": a, "best": min(a, b),
            "which": "advanced" if a < b else "basic", "delta_prime": delta_prime}


def eps0_for_target(T, eps_target, delta_prime=1e-6, mode="advanced"):
    """Invert composition: the per-step eps0 that lands on `eps_target` overall."""
    lo, hi = 1e-14, 50.0
    f = (lambda e: advanced(T, e, delta_prime)) if mode == "advanced" else (lambda e: basic(T, e))
    for _ in range(300):
        mid = (lo + hi) / 2
        if f(mid) < eps_target:
            lo = mid
        else:
            hi = mid
    return lo


def laplace_scale_for_target(T, eps_target, clip_C=1, delta_prime=1e-6, mode="advanced"):
    """The Laplace scale b that a target total epsilon forces you to use."""
    e0 = eps0_for_target(T, eps_target, delta_prime, mode)
    return {"eps0": e0, "b": clip_C / e0, "noise_sd": (clip_C / e0) * math.sqrt(2)}


def partition_threshold(eps, delta):
    """One-shot partition-selection threshold tau = 1 + ln(1/(2 delta))/eps.

    Whether this transfers to an adaptive merge sequence is an open question
    for the project; this returns the one-shot value as a starting point.
    """
    return 1.0 + math.log(1.0 / (2 * delta)) / eps


def empirical_epsilon_lower_bound(tpr, fpr, n_members, n_non_members,
                                  delta=0.0, alpha=0.05):
    """Lower-bound the TRUE epsilon of a mechanism from a measured attack.

    Any (eps, delta)-DP mechanism obeys, for every membership test,
        TPR <= e^eps * FPR + delta
    so observing a (TPR, FPR) pair certifies
        eps >= ln( (TPR - delta) / FPR ).

    To keep this a bound rather than a point estimate we first take a
    Clopper-Pearson lower confidence limit on TPR and an upper limit on FPR at
    level `alpha`, so sampling noise cannot manufacture a violation.

    This is the auditing direction (Jagielski et al., Nasr et al.): an
    accountant gives an UPPER bound on epsilon, this gives a LOWER bound, and
    if the lower bound exceeds the claimed upper bound the accounting is wrong
    -- not merely loose.
    """
    from scipy.stats import beta
    k_t = int(round(tpr * n_members))
    k_f = int(round(fpr * n_non_members))
    tpr_lo = beta.ppf(alpha / 2, k_t, n_members - k_t + 1) if k_t > 0 else 0.0
    fpr_hi = (beta.ppf(1 - alpha / 2, k_f + 1, n_non_members - k_f)
              if k_f < n_non_members else 1.0)
    if not (tpr_lo > delta) or fpr_hi <= 0:
        return 0.0
    return float(math.log((tpr_lo - delta) / fpr_hi))


def admission_delta(tau, b, clip_C=1):
    """Probability that a pair supported by a SINGLE record clears the threshold.

    With Laplace(b) noise and threshold tau, a pair whose true clipped count is
    clip_C is admitted when its noise exceeds tau - clip_C, which for
    tau > clip_C happens with probability 0.5 * exp(-(tau - clip_C)/b).

    This is exactly the delta of slide 16: the probability that a token unique
    to one record is released. It is the quantity tau has to buy, and it shows
    why tau must be large relative to b -- at tau = b the single-record
    admission probability is still about 18%.
    """
    if tau <= clip_C:
        return 0.5
    return 0.5 * math.exp(-(tau - clip_C) / b)


def new_pair_tail(t, b, noisy_threshold):
    """P(C + Lap(b) >= tau [+ Lap(b)]) for t = tau - C >= 0."""
    if t <= 0:
        return 0.5
    if noisy_threshold:  # tail of the difference of two Laplace(b)
        return 0.5 * math.exp(-t / b) * (1 + t / (2 * b))
    return 0.5 * math.exp(-t / b)


def threshold_claim(T, b, tau, clip_C, k_max, noisy_threshold, delta_prime=1e-6):
    """(eps, delta) of T adaptive steps of thresholded Laplace RNM.

    Per step: eps0 = C/b (monotone RNM; clipped counts only grow when a record
    is added). delta0 = k_max * new_pair_tail: the chance that any of the at
    most k_max pairs that exist only because of the added record clears the
    bar. On the complement the outputs on D and D+r coincide exactly.

    Without a noisy threshold the stop step is not C/b-DP (see
    ThresholdedLaplaceRNM); it happens at most once, so we add its worst-case
    cost k_max*C/b to the total and report it separately.
    """
    eps0 = clip_C / b
    d0 = min(1.0, k_max * new_pair_tail(tau - clip_C, b, noisy_threshold))
    tot = total_epsilon(T, eps0, delta_prime)
    stop_cost = 0.0 if noisy_threshold else k_max * clip_C / b
    eps = tot["best"] + stop_cost
    delta = T * d0 + (delta_prime if tot["which"] == "advanced" else 0.0)
    return {"eps": eps, "delta": min(delta, 1.0), "eps0": eps0, "delta0": d0, "T": T,
            "composition": tot["which"], "stop_step_cost": stop_cost,
            "eps_ignoring_stop_step": tot["best"]}


def threshold_params_for_target(eps, delta, T_max, clip_C, k_max, noisy_threshold):
    """Noise b and threshold tau that make T_max steps (eps, delta)-DP.

    Half of delta goes to advanced composition's delta', half to the T_max
    per-step new-pair terms; whichever of basic/advanced composition allows
    the smaller noise is used. The stop-step cost of a NON-noisy threshold is
    deliberately not budgeted here: that is the naive design we audit, and
    `threshold_claim` reports the corrected total alongside it.
    """
    best = None
    for mode, dp in (("basic", 0.0), ("advanced", delta / 2)):
        d0 = (delta - dp) / T_max
        lo, hi = 1e-3, 1e9  # bisect on b: eps is decreasing in b
        for _ in range(200):
            b = math.sqrt(lo * hi)
            e0 = clip_C / b
            e = (basic(T_max, e0) if mode == "basic" else advanced(T_max, e0, dp))
            lo, hi = (lo, b) if e <= eps else (b, hi)
        b = hi
        # smallest tau with k_max * tail(tau - C) <= d0
        tlo, thi = 0.0, 1e12
        for _ in range(200):
            t = (tlo + thi) / 2
            tlo, thi = (tlo, t) if k_max * new_pair_tail(t, b, noisy_threshold) <= d0 else (t, thi)
        cand = {"b": b, "tau": clip_C + thi, "composition": mode, "delta_prime": dp}
        if best is None or cand["b"] < best["b"]:
            best = cand
    return best


def tau_for_delta(delta, b, clip_C=1):
    """Smallest threshold achieving a target single-record admission probability."""
    if delta >= 0.5:
        return float(clip_C)
    return clip_C + b * math.log(1.0 / (2.0 * delta))
