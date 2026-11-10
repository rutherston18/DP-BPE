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
    is added). delta0 = e^eps0 * k_max * new_pair_tail: k_max * tail bounds the
    chance that any of the at most k_max pairs that exist only because of the
    added record clears the bar; on the complement D+r behaves like RNM over
    D's pairs. The e^eps0 factor comes from the D -> D+r direction.

    Without a noisy threshold the stop step is not C/b-DP (see
    ThresholdedLaplaceRNM); it happens at most once, so we add its worst-case
    cost k_max*C/b to the total and report it separately.
    """
    eps0 = clip_C / b
    d0 = min(1.0, math.exp(eps0) * k_max * new_pair_tail(tau - clip_C, b, noisy_threshold))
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
        # smallest tau with e^eps0 * k_max * tail(tau - C) <= d0
        tlo, thi = 0.0, 1e12
        k_eff = math.exp(clip_C / b) * k_max
        for _ in range(200):
            t = (tlo + thi) / 2
            tlo, thi = (tlo, t) if k_eff * new_pair_tail(t, b, noisy_threshold) <= d0 else (t, thi)
        cand = {"b": b, "tau": clip_C + thi, "composition": mode, "delta_prime": dp}
        if best is None or cand["b"] < best["b"]:
            best = cand
    return best


def tau_for_delta(delta, b, clip_C=1):
    """Smallest threshold achieving a target single-record admission probability."""
    if delta >= 0.5:
        return float(clip_C)
    return clip_C + b * math.log(1.0 / (2.0 * delta))


def one_run_pvalue(eps, n_correct, n_guesses, m, delta=0.0):
    """Upper bound on P[at least n_correct of n_guesses are right] under (eps, delta)-DP.

    Steinke, Nasr, Jagielski (NeurIPS 2023), Corollary 5.4. Setting: each of m
    candidates is included independently with probability 1/2, the mechanism
    is run ONCE, and the auditor (who sees only the output) makes n_guesses
    guesses and abstains on the rest. Then

        P[W >= v] <= f(v) + 2 m delta * max_{1<=i<=m} (f(v-i) - f(v)) / i,
        f(v) = P[Binomial(n_guesses, e^eps / (e^eps + 1)) >= v].
    """
    from scipy.stats import binom
    import numpy as np
    p = math.exp(eps) / (math.exp(eps) + 1.0)
    v, r = int(n_correct), int(n_guesses)
    f = lambda x: binom.sf(np.asarray(x) - 1, r, p)   # P[Bin >= x]; equals 1 for x <= 0
    fv = float(f(v))
    if delta <= 0 or v <= 0:
        return min(1.0, fv)
    i = np.arange(1, min(m, v) + 1)                    # beyond i = v the ratio only shrinks
    slope = float(np.max((f(v - i) - fv) / i))
    return min(1.0, fv + 2.0 * m * delta * slope)


def one_run_eps_lower_bound(n_correct, n_guesses, m, delta=0.0, alpha=0.05):
    """Largest eps that the observed guesses reject at level alpha (0 if none)."""
    if n_guesses == 0 or one_run_pvalue(0.0, n_correct, n_guesses, m, delta) >= alpha:
        return 0.0
    lo, hi = 0.0, 30.0
    if one_run_pvalue(hi, n_correct, n_guesses, m, delta) < alpha:
        return hi
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if one_run_pvalue(mid, n_correct, n_guesses, m, delta) < alpha else (lo, mid)
    return lo


ONE_RUN_FRACTIONS = (0.005, 0.01, 0.02, 0.05, 0.10, 0.20, 0.40)


def one_run_audit(scores, is_member, delta=0.0, alpha=0.05, fractions=ONE_RUN_FRACTIONS):
    """One-run audit from attack scores: guess "member" for the top-k scores.

    k is tried at a FIXED grid of fractions of the candidate pool, and the
    confidence level is Bonferroni-corrected over that grid, so picking the
    best k afterwards cannot manufacture a violation. The result is a valid
    (1 - alpha) lower bound on eps only when membership was assigned by
    independent fair coin flips (--split bernoulli).
    """
    import numpy as np
    scores = np.asarray(scores, dtype=float)
    is_member = np.asarray(is_member, dtype=bool)
    m = len(scores)
    order = np.argsort(-scores, kind="stable")
    a = alpha / len(fractions)
    best = {"eps_lower_bound": 0.0, "n_guesses": 0, "n_correct": 0}
    for fr in fractions:
        k = max(1, int(round(fr * m)))
        v = int(is_member[order[:k]].sum())
        e = one_run_eps_lower_bound(v, k, m, delta, a)
        if e > best["eps_lower_bound"]:
            best = {"eps_lower_bound": e, "n_guesses": k, "n_correct": v}
    best.update(m=m, delta_used=delta, alpha=alpha, grid=list(fractions),
                n_members=int(is_member.sum()))
    return best


# ---------------------------------------------------------------- batched rounds
def zcdp_to_eps(rho, delta):
    """rho-zCDP implies (rho + 2 sqrt(rho ln(1/delta)), delta)-DP (Bun & Steinke 2016, Prop. 1.3)."""
    return rho + 2.0 * math.sqrt(rho * math.log(1.0 / delta))


def batched_claim(rounds, k0, sigma, tau, delta_zcdp):
    """(eps, delta) of `rounds` rounds of the batched Gaussian mechanism.

    On the pairs both datasets share, each round is a Gaussian mechanism with
    L2 sensitivity sqrt(k0): rho_round = k0 / (2 sigma^2), and rounds compose
    additively. Pairs that exist only because of the added record number at
    most k0 per round, each with count 1; beta bounds the chance that any of
    them is ever released. Total: (eps, delta_zcdp + e^eps * beta).
    """
    from scipy.stats import norm
    rho_round = k0 / (2.0 * sigma * sigma)
    rho = rounds * rho_round
    eps = zcdp_to_eps(rho, delta_zcdp)
    beta = rounds * k0 * float(norm.sf((tau - 1.0) / sigma))
    return {"eps": eps, "delta": min(1.0, delta_zcdp + math.exp(eps) * beta), "rho": rho,
            "rho_round": rho_round, "beta": beta, "delta_zcdp": delta_zcdp,
            "rounds": rounds, "k0": k0, "sigma": sigma, "tau": tau}


def batched_params_for_target(eps, delta, rounds, k0):
    """Noise sigma and threshold tau that make `rounds` rounds (eps, delta)-DP.

    Half of delta pays for the zCDP-to-DP conversion, half for the new-pair
    event (which is multiplied by e^eps in the final bound).
    """
    from scipy.stats import norm
    d1 = delta / 2.0
    L = math.log(1.0 / d1)
    rho = (math.sqrt(L + eps) - math.sqrt(L)) ** 2          # solves rho + 2 sqrt(rho L) = eps
    sigma = math.sqrt(rounds * k0 / (2.0 * rho))
    tail = (delta / 2.0) / (math.exp(eps) * rounds * k0)
    tau = 1.0 + sigma * float(norm.isf(tail))
    return {"sigma": sigma, "tau": tau, "rho": rho, "delta_zcdp": d1}


def group_privacy_delta(k, eps, delta):
    """delta of a group of k records under (eps, delta)-DP: delta * sum_{i<k} e^{i eps}."""
    return delta * math.expm1(k * eps) / math.expm1(eps)


def min_support_floor(eps, delta, p=0.5):
    """Smallest support k at which a token can be output with probability p.

    Group privacy: remove the k records that contain a token and a trainer
    that only emits tokens present in its data cannot output it. So under
    (eps, delta)-DP the token is output with probability at most
    delta * (e^{k eps} - 1) / (e^eps - 1), whatever the mechanism.
    """
    k = 1
    while group_privacy_delta(k, eps, delta) < p:
        k += 1
    return k
