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
