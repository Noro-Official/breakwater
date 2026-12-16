"""Robustness balls around a conditional separation (PACER Recovery Theory Thm 5).

For a fixed schedule let P be the joint law of the decoder input and the target bit, and theta(P, Q) the
angle arccos of the Bhattacharyya overlap with an alternative law Q. With g(r) = arcsin(sqrt(r)): if every
decoder of the split circuit has risk at least l and a fixed decoder of the held circuit has risk at most
u < l under the reference laws, then for alternatives at angles theta_C, theta_B,

    inf_D R_QC(D) >= sin^2([g(l) - theta_C]+),   R_QB(D0) <= sin^2(min(pi/2, g(u) + theta_B)),

and separation survives whenever theta_C + theta_B < g(l) - g(u). A change of binary kernels p_i -> p'_i at
fixed history costs angle at most -sum log cos(g(p_i) - g(p'_i)) in -log overlap (`kernel_budget`).

V14's d = 9 impact 79 (l = 0.0009970, u = 0.0003401) admits equal radii of 0.0065 radians.
"""

from __future__ import annotations

import math
from collections.abc import Iterable


def g(r: float) -> float:
    """The angle g(r) = arcsin(sqrt(r)), r clipped to [0, 1]."""
    return math.asin(math.sqrt(min(max(r, 0.0), 1.0)))


def separation_margin(l: float, u: float) -> float:
    """Total angle a separation can absorb.

    Parameters
    ----------
    l : float
        Lower bound on every split decoder's risk.
    u : float
        Upper bound on the held decoder's risk.

    Returns
    -------
    float
        g(l) - g(u), the largest theta_C + theta_B that keeps l above u.
    """
    return g(l) - g(u)


def perturbed_bounds(l: float, u: float, theta_c: float, theta_b: float) -> tuple[float, float]:
    """Risk bounds under perturbed laws (Recovery Theory Thm 5).

    Parameters
    ----------
    l, u : float
        Reference bounds: split floor and held risk.
    theta_c, theta_b : float
        Angles of the alternative laws for the split and held circuits.

    Returns
    -------
    tuple of float
        ``(sin^2([g(l) - theta_C]+), sin^2(min(pi/2, g(u) + theta_B)))``: the lower bound for every split
        decoder and the upper bound for the held decoder.
    """
    lo = math.sin(max(g(l) - theta_c, 0.0)) ** 2
    hi = math.sin(min(math.pi / 2, g(u) + theta_b)) ** 2
    return lo, hi


def equal_radius(l: float, u: float) -> float:
    """Largest equal radius theta_C = theta_B that keeps the separation strict.

    Parameters
    ----------
    l, u : float
        Split floor and held risk.

    Returns
    -------
    float
        Half the separation margin (an exclusive bound).
    """
    return separation_margin(l, u) / 2


def kernel_budget(changes: Iterable[tuple[float, float]]) -> float:
    """Angle implied by changing binary kernels, worst case over histories.

    Parameters
    ----------
    changes : iterable of (float, float)
        Pairs (p, p') of kernel probabilities before and after the change.

    Returns
    -------
    float
        theta with cos(theta) = prod cos(g(p) - g(p')).
    """
    s = 0.0
    for p, q in changes:
        s += -math.log(math.cos(g(p) - g(q)))
    return math.acos(math.exp(-s))


def certify(l: float, u: float, theta_c: float, theta_b: float) -> dict:
    """Whether a separation survives perturbations of the given radii (Recovery Theory Thm 5).

    Parameters
    ----------
    l, u : float
        Split floor and held risk under the reference laws.
    theta_c, theta_b : float
        Radii of the alternative laws for the split and held circuits.

    Returns
    -------
    dict
        ``split_lower``, ``held_upper``, ``separated`` (theta_C + theta_B < g(l) - g(u)), ``ratio_lower``
        and ``margin``.
    """
    lo, hi = perturbed_bounds(l, u, theta_c, theta_b)
    return {
        "split_lower": lo,
        "held_upper": hi,
        "separated": theta_c + theta_b < separation_margin(l, u),
        "ratio_lower": lo / hi if hi > 0 else math.inf,
        "margin": separation_margin(l, u),
    }
