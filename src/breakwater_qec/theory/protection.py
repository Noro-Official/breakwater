"""Lower bounds on how many sites must be protected at fabrication (PACER Recovery Theory Thm 6).

A disturbance z arrives after fabrication; the controller knows it and picks a schedule s from a menu. For
each (z, s), W_zs is a set of sites whose report tracks stay ambiguous (each with conditional orientation risk
at least u_zs on an event of probability gamma_zs > 2 eps) unless protected. At most

    b_zs = floor(log(1 - 2 eps / gamma_zs) / log(1 - 2 u_zs))

of them may stay unprotected. Then any protected set P meeting eps must, for every z, admit some s with
|W_zs minus P| <= b_zs.

`required_unprotected` gives b; `lp_lower_bound` solves the dual weighting of the hand-checkable certificate
(weights y_z with every site charged at most 1) and returns a lower bound on K*; `exact_minimum` searches
small instances exhaustively. Together they bracket the protection count for a finite menu. `isolated_frontier`
is the exactly solvable case of m identical tracks.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from itertools import combinations


def required_unprotected(eps: float, u: float, gamma: float = 1.0) -> int | float:
    """The most witness tracks that may stay unprotected (Recovery Theory Thm 6).

    Parameters
    ----------
    eps : float
        Target risk.
    u : float
        Conditional orientation risk of an unprotected witness track.
    gamma : float, optional
        Probability of the event on which that risk holds (default 1).

    Returns
    -------
    int or float
        b = floor(log(1 - 2 eps / gamma) / log(1 - 2 u)); infinite if u <= 0 or gamma <= 2 eps, 0 if
        u >= 1/2.
    """
    if gamma <= 2 * eps or u <= 0:
        return math.inf
    if u >= 0.5:
        return 0
    return math.floor(math.log(1 - 2 * eps / gamma) / math.log(1 - 2 * u))


def isolated_frontier(m: int, eps: float, e_T: float) -> int:
    """Protection count for m identical parallel tracks, the exactly solvable case.

    Parameters
    ----------
    m : int
        Number of tracks.
    eps : float
        Target risk.
    e_T : float
        Optimal error of an unprotected track.

    Returns
    -------
    int
        K* = (m - b)+.
    """
    b = required_unprotected(eps, e_T, 1.0)
    return 0 if b == math.inf else max(m - int(b), 0)


@dataclass(frozen=True)
class Option:
    """One schedule s for a disturbance: its witness sites and how many may stay unprotected."""

    witnesses: frozenset
    b: int | float


def lp_lower_bound(menu: dict) -> dict:
    """Linear-programming lower bound on the protection count K*.

    Maximises sum_z y_z min_s (|W_zs| - b_zs)+ subject to, for each site i, the sum of y_z over the
    disturbances whose options touch i being at most 1.

    Parameters
    ----------
    menu : dict
        ``{z: [Option, ...]}``, the schedules available for each disturbance.

    Returns
    -------
    dict
        ``bound`` (ceil of the optimum), ``value`` and the ``weights`` y_z.
    """
    from scipy.optimize import linprog

    zs = list(menu)
    need = []
    sites: set = set()
    for z in zs:
        opts = menu[z]
        need.append(min(max(len(o.witnesses) - o.b, 0) for o in opts) if opts else 0)
        for o in opts:
            sites |= set(o.witnesses)
    sites_l = sorted(sites, key=str)
    if not zs or not sites_l:
        return {"bound": 0, "weights": {}}
    A = [[1.0 if any(i in o.witnesses for o in menu[z]) else 0.0 for z in zs] for i in sites_l]
    res = linprog(
        [-float(x) if math.isfinite(x) else 0.0 for x in need],
        A_ub=A,
        b_ub=[1.0] * len(sites_l),
        bounds=[(0, None)] * len(zs),
        method="highs",
    )
    val = -res.fun if res.success else 0.0
    return {
        "bound": math.ceil(val - 1e-9),
        "value": val,
        "weights": dict(zip(zs, res.x, strict=True)) if res.success else {},
    }


def exact_minimum(menu: dict, max_size: int | None = None) -> tuple[int, frozenset] | None:
    """Smallest protected set satisfying every disturbance, by exhaustive search.

    Exponential in the number of sites; for small instances and for checking `lp_lower_bound`.

    Parameters
    ----------
    menu : dict
        ``{z: [Option, ...]}``.
    max_size : int, optional
        Largest set to try.

    Returns
    -------
    tuple of (int, frozenset) or None
        The size and one minimum set, or None if none exists up to `max_size`.
    """
    sites = sorted({i for opts in menu.values() for o in opts for i in o.witnesses}, key=str)
    top = len(sites) if max_size is None else min(max_size, len(sites))
    for k in range(top + 1):
        for P in combinations(sites, k):
            Ps = set(P)
            if all(any(len(o.witnesses - Ps) <= o.b for o in opts) for opts in menu.values()):
                return k, frozenset(P)
    return None
