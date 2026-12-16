"""How much of a merge record a controller must keep (PACER V14 Sec. V, Supplementary Note 5).

m tracks of n reports each; a fixed binary linear summary of rank k retains A H x. Results:

- the largest restricted temporal distance at rank k is min(n, k + 1) (n >= 3), so n - 1 summary bits
  preserve distance n (`max_distance`, `min_rank`);
- for odd n and identical independent report errors pr, every minimum-rank summary has optimal risk
  R_min = E_n(Q_m(pr)) against R_full = Q_m(E_n(pr)) with the whole record, a ratio approaching
  m^((n-1)/2) at low noise (`summary_risks`);
- if parities must stay within g groups of tracks, distance n costs g (n - 1) symbols; with fan-in at most
  b tracks per parity, between ceil(m (n-1) / b) and ceil(m / b) (n - 1) (`fan_in_bounds`).

`minimum_rank_risk` checks the closed forms by brute force over every fault string for tiny cases: the full
record against the aligned minimum-rank summary (temporal differences of spatial XORs), which V14's
classification shows is every minimum-rank solution up to permutations that leave the risk unchanged.
"""

from __future__ import annotations

import math
from itertools import product

import numpy as np
from scipy.stats import binom


def max_distance(n: int, k: int) -> int:
    """Largest restricted temporal distance of a rank-k summary (V14 Eq. 11).

    Parameters
    ----------
    n : int
        Reports per track, at least 3.
    k : int
        Rank of the summary.

    Returns
    -------
    int
        min(n, k + 1).
    """
    if n < 3:
        raise ValueError("the classification holds for n >= 3")
    return min(n, k + 1)


def min_rank(n: int, distance: int | None = None) -> int:
    """Fewest linear summary bits that preserve a restricted distance.

    Parameters
    ----------
    n : int
        Reports per track.
    distance : int, optional
        Distance to preserve, in [1, n] (default n).

    Returns
    -------
    int
        distance - 1.
    """
    D = n if distance is None else distance
    if not 1 <= D <= n:
        raise ValueError("distance must lie in [1, n]")
    return D - 1


def Q(m: int, pr: float) -> float:
    """Probability that the XOR of m independent flips of probability pr is odd (V14 Eq. 12).

    Parameters
    ----------
    m : int
    pr : float

    Returns
    -------
    float
    """
    return 0.5 * (1 - (1 - 2 * pr) ** m)


def E(n: int, pr: float) -> float:
    """Majority failure Pr{Bin(n, pr) > n/2} (V14 Eq. 13).

    Parameters
    ----------
    n : int
        Odd number of reports.
    pr : float

    Returns
    -------
    float
    """
    return float(binom.sf(n // 2, n, pr))


def summary_risks(m: int, n: int, pr: float) -> dict:
    """Optimal risk with a minimum-rank summary and with the full record (V14 Eqs. 14-16).

    Parameters
    ----------
    m : int
        Number of tracks.
    n : int
        Odd number of reports per track.
    pr : float
        Report error probability, identical and independent.

    Returns
    -------
    dict
        ``R_min``, ``R_full``, ``ratio``, ``asymptotic_ratio`` (m^((n-1)/2)), ``bits_min`` and ``bits_full``.
    """
    if n % 2 == 0:
        raise ValueError("the closed forms need odd n")
    r_min, r_full = E(n, Q(m, pr)), Q(m, E(n, pr))
    return {
        "R_min": r_min,
        "R_full": r_full,
        "ratio": r_min / r_full if r_full > 0 else math.inf,
        "asymptotic_ratio": m ** ((n - 1) / 2),
        "bits_min": n - 1,
        "bits_full": m * (n - 1),
    }


def fan_in_bounds(m: int, n: int, b: int) -> tuple[int, int]:
    """Symbols needed to preserve distance n when each parity touches at most b tracks.

    Parameters
    ----------
    m, n, b : int
        Tracks, reports per track and fan-in limit.

    Returns
    -------
    tuple of int
        ``(ceil(m (n-1) / b), ceil(m / b) (n - 1))``.
    """
    return math.ceil(m * (n - 1) / b), math.ceil(m / b) * (n - 1)


def minimum_rank_risk(m: int, n: int, pr: float) -> dict:
    """Brute force for tiny m, n: optimal risk of every distance-preserving rank-(n-1) kernel and of the full
    record. Exponential in m (n - 1); meant as a check of the closed forms.

    Parameters
    ----------
    m, n : int
        Tracks and reports per track, with m (n - 1) <= 10.
    pr : float
        Report error probability.

    Returns
    -------
    dict
        ``R_full`` and ``R_min_aligned``.
    """
    dim = m * (n - 1)
    if dim > 10:
        raise ValueError("brute force only for m (n - 1) <= 10")
    # fault strings x (m * n bits), their difference syndrome H x and logical label (xor of first bits)
    xs = np.array(list(product([0, 1], repeat=m * n)), np.int8).reshape(-1, m, n)
    w = xs.sum((1, 2))
    prob = pr**w * (1 - pr) ** (m * n - w)
    syn = (xs[:, :, 1:] ^ xs[:, :, :-1]).reshape(len(xs), -1)
    lab = xs[:, :, 0].sum(1) % 2

    def risk(keys):
        tot = 0.0
        for kkey in np.unique(keys):
            sel = keys == kkey
            p1 = prob[sel & (lab == 1)].sum()
            p0 = prob[sel & (lab == 0)].sum()
            tot += min(p0, p1)
        return tot

    full = risk(syn @ (1 << np.arange(dim)))
    agg = np.zeros((len(xs), n - 1), np.int8)
    for j in range(m):
        agg ^= syn[:, j * (n - 1) : (j + 1) * (n - 1)]
    mr = risk(agg @ (1 << np.arange(n - 1)))
    return {"R_full": float(full), "R_min_aligned": float(mr)}
