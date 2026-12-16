"""Optimal risk of a parity of recovering report tracks (PACER V14 Sec. IV; Recovery Theory Thm 1).

A track is a string of n reports whose absolute orientation is unknown: the detectors see only temporal
differences, so the decoder learns the pair {f, complement of f} of flip strings and must guess which one
happened. With independent report flips of probability q_t, write b_t = |1 - 2 q_t|, a_t = arctanh(b_t),

    I = sum_t log cosh a_t,      V = sum_t a_t^2.

The optimal orientation error of the track is (Theorem 1)

    e = 1/2 exp(-I) E0[exp(-|S|)],   S = sum_t a_t Z_t,  Z_t independent uniform signs,

bounded by 1/2 exp(-I - sqrt(V)) <= e <= 1/2 exp(-I). A logical bit that is the parity of m independent
tracks has optimal risk (V14 Eq. 5)

    R = 1/2 [1 - prod_j (1 - 2 e_j)].

`track_error` computes e exactly for short tracks (enumeration) and to a stated relative accuracy otherwise
(a lattice dynamic programme over S with a reported error bound). A report with q_t = 0 or 1 resolves its
track: e = 0.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

_ENUMERATE_MAX = 18
_GRID_MAX = 2_000_000


def _weights(q: npt.ArrayLike) -> np.ndarray:
    q = np.asarray(q, float)
    if np.any((q < 0) | (q > 1)):
        raise ValueError("report flip probabilities must lie in [0, 1]")
    b = np.abs(1 - 2 * q)
    with np.errstate(divide="ignore"):
        return np.arctanh(np.minimum(b, 1.0))


def evidence(q: npt.ArrayLike) -> tuple[float, float]:
    """Evidence a track's reports carry about its orientation.

    Parameters
    ----------
    q : array_like
        Report flip probabilities q_t, each in [0, 1].

    Returns
    -------
    tuple of float
        ``(I, V)``: the complement-Bhattacharyya exponent I = sum_t log cosh a_t and the variance proxy
        V = sum_t a_t^2, with a_t = arctanh|1 - 2 q_t|. Both are infinite if some report is perfect.
    """
    a = _weights(q)
    if np.any(np.isinf(a)):
        return math.inf, math.inf
    # log cosh a = a + log1p(exp(-2a)) - log 2, stable for large a
    lc = a + np.log1p(np.exp(-2 * a)) - math.log(2)
    return float(lc.sum()), float((a**2).sum())


@dataclass(frozen=True)
class TrackError:
    """A track's optimal orientation error with Theorem 1's bounds.

    Attributes
    ----------
    value : float
        The optimal error e.
    lower, upper : float
        Theorem 1's finite bounds 1/2 exp(-I - sqrt(V)) and 1/2 exp(-I).
    method : str
        ``"enumeration"``, ``"lattice"``, ``"perfect report"`` or ``"no information"``.
    rel_accuracy : float
        Bound on |value / exact - 1| from the method (0 for exact methods).
    """

    value: float
    lower: float  # Theorem 1 finite bounds
    upper: float
    method: str
    rel_accuracy: float  # bound on |value / exact - 1| from the method (0 for enumeration)


def track_error(q: npt.ArrayLike, rel_accuracy: float = 1e-3) -> TrackError:
    """Optimal orientation error of one track with independent report flips (Theorem 1).

    Exact by enumeration for up to 18 informative reports, otherwise a lattice dynamic programme accurate to
    `rel_accuracy`.

    Parameters
    ----------
    q : array_like
        Report flip probabilities q_t, each in [0, 1].
    rel_accuracy : float, optional
        Target relative accuracy of the lattice method (default 1e-3).

    Returns
    -------
    TrackError

    Raises
    ------
    ValueError
        If a probability lies outside [0, 1].
    """
    a = _weights(q)
    if np.any(np.isinf(a)):
        return TrackError(0.0, 0.0, 0.0, "perfect report", 0.0)
    I, V = evidence(q)
    lo, hi = 0.5 * math.exp(-I - math.sqrt(V)), 0.5 * math.exp(-I)
    a = a[a > 0]
    n = len(a)
    if n == 0:
        return TrackError(0.5, 0.5, 0.5, "no information", 0.0)
    if n <= _ENUMERATE_MAX:
        signs = 1 - 2 * ((np.arange(2**n)[:, None] >> np.arange(n)) & 1)
        m = float(np.exp(-np.abs(signs @ a)).mean())
        return TrackError(0.5 * math.exp(-I) * m, lo, hi, "enumeration", 0.0)
    # Lattice DP: round each a_t to a multiple of h. |S - S_h| <= sum |a - a_h| <= n h / 2, so
    # exp(-|S|) changes by a factor within exp(+-n h / 2).
    h = 2 * math.log1p(rel_accuracy) / n
    k = np.rint(a / h).astype(np.int64)
    while 2 * int(k.sum()) + 1 > _GRID_MAX:
        h *= (2 * int(k.sum()) + 1) / _GRID_MAX * 1.01
        k = np.rint(a / h).astype(np.int64)
    size = 2 * int(k.sum()) + 1
    off = size // 2
    dist = np.zeros(size)
    dist[off] = 1.0
    reach = 0  # occupied cells lie in [off - reach, off + reach]
    for kk in np.sort(k):
        if kk == 0:
            continue
        a0, b0 = off - reach, off + reach + 1
        reach += kk
        new = np.zeros(2 * reach + 1)
        seg = dist[a0:b0]
        new[2 * kk :] += 0.5 * seg
        new[: len(seg)] += 0.5 * seg
        dist[off - reach : off + reach + 1] = new
    s = (np.arange(size) - off) * h
    m = float((dist * np.exp(-np.abs(s))).sum())
    err = math.expm1(n * h / 2)
    return TrackError(0.5 * math.exp(-I) * m, lo, hi, "lattice", err)


def parity_risk(errors: Sequence[float]) -> float:
    """Optimal error of the parity of independent tracks (V14 Eq. 5).

    Parameters
    ----------
    errors : sequence of float
        Orientation errors e_j of the tracks, clipped to [0, 1/2].

    Returns
    -------
    float
        R = 1/2 [1 - prod_j (1 - 2 e_j)].
    """
    e = np.clip(np.asarray(errors, float), 0, 0.5)
    # 1 - prod(1 - 2e) computed stably
    return float(-0.5 * np.expm1(np.log1p(-2 * e).sum())) if np.all(e < 0.5) else 0.5


def per_track_target(eps: float, m: int) -> float:
    """Per-track error target for a parity of identical tracks (Recovery Theory Thm 2).

    Parameters
    ----------
    eps : float
        Target parity risk.
    m : int
        Number of tracks.

    Returns
    -------
    float
        The u with ``parity_risk([u] * m) == eps``.
    """
    return 0.5 * (1 - (1 - 2 * eps) ** (1 / m))


def vulnerable_bound(gamma: float, k: int, h: float) -> float:
    """Lower bound on every deadline policy's risk from vulnerable tracks (Recovery Theory Eq. 4).

    Parameters
    ----------
    gamma : float
        Probability that at least k tracks are vulnerable.
    k : int
        Number of vulnerable tracks.
    h : float
        Vulnerability threshold on I_j + sqrt(V_j).

    Returns
    -------
    float
        1/2 gamma [1 - (1 - exp(-h))^k].
    """
    return 0.5 * gamma * (1 - (1 - math.exp(-h)) ** k)


def count_vulnerable(q_tracks: Sequence[npt.ArrayLike], h: float) -> int:
    """Count the vulnerable tracks of one latent record, the k of Recovery Theory Eq. (4).

    Few vulnerable tracks mean the many-track (log m) laws do not apply.

    Parameters
    ----------
    q_tracks : sequence of array_like
        Report flip probabilities of each track.
    h : float
        Vulnerability threshold.

    Returns
    -------
    int
        Number of tracks with I_j + sqrt(V_j) <= h.
    """
    c = 0
    for q in q_tracks:
        I, V = evidence(q)
        if I + math.sqrt(V) <= h:
            c += 1
    return c


# --- recovery profiles -----------------------------------------------------------------------------------


@dataclass(frozen=True)
class RecoveryProfile:
    """Report flip probability q(t) for t = 0, 1, ... rounds after the track opens.

    Bias b(t) = 1 - 2 q(t). Two built-in families:

    - `power(c, beta, tau, b0)`: b(t) = min(1, b0 + c (t/tau)^beta), the onset class of Recovery Theory
      Sec. 2 (b0 = 0 is the saturated start);
    - `exponential(q0, tau, t0)`: q(t) = q0 exp(-(t + t0)/tau), the V14 T6 channel is
      exponential(0.16, 30, 2).
    """

    q: Callable[[np.ndarray], np.ndarray]
    name: str = "custom"
    tau: float | None = None
    c: float | None = None
    beta: float | None = None
    b0: float = 0.0

    def flips(self, n: int) -> np.ndarray:
        """Report flip probabilities q(0), ..., q(n - 1), clipped to [0, 1/2]."""
        return np.clip(np.asarray(self.q(np.arange(n, dtype=float)), float), 0.0, 0.5)

    @staticmethod
    def power(c: float, beta: float, tau: float, b0: float = 0.0) -> RecoveryProfile:
        """Power-law onset: bias b(t) = min(1, b0 + c (t/tau)^beta) (Recovery Theory Sec. 2).

        Parameters
        ----------
        c, beta : float
            Onset amplitude and exponent.
        tau : float
            Recovery time, rounds.
        b0 : float, optional
            Bias of the first report (default 0, the saturated start).

        Returns
        -------
        RecoveryProfile
        """

        def q(t):
            return 0.5 * (1 - np.minimum(1.0 - 1e-15, b0 + c * (t / tau) ** beta))

        return RecoveryProfile(q, f"power(c={c}, beta={beta}, tau={tau}, b0={b0})", tau, c, beta, b0)

    @staticmethod
    def exponential(q0: float, tau: float, t0: float = 0.0) -> RecoveryProfile:
        """Exponential recovery q(t) = q0 exp(-(t + t0)/tau).

        With q0 = 1/2 and t0 = 0 this is the saturated start, b ~ t/tau (c = beta = 1), and Theorem 2's laws
        apply.

        Parameters
        ----------
        q0 : float
            Flip probability at t = -t0.
        tau : float
            Recovery time, rounds.
        t0 : float, optional
            Offset of the first report, rounds (default 0).

        Returns
        -------
        RecoveryProfile
        """

        def q(t):
            return q0 * np.exp(-(t + t0) / tau)

        b0 = 1 - 2 * q0 * math.exp(-t0 / tau)
        if q0 == 0.5 and t0 == 0:
            return RecoveryProfile(q, f"exponential(q0={q0}, tau={tau}, t0={t0})", tau, 1.0, 1.0, 0.0)
        return RecoveryProfile(q, f"exponential(q0={q0}, tau={tau}, t0={t0})", tau, None, None, b0)

    @staticmethod
    def v14_t6() -> RecoveryProfile:
        """PACER V14's synthetic report channel T6, q(t) = 0.16 exp(-(t + 2)/30).

        Returns
        -------
        RecoveryProfile
            ``exponential(0.16, 30, 2)``.
        """
        return RecoveryProfile.exponential(0.16, 30.0, 2.0)

    @staticmethod
    def from_samples(q: Sequence[float], name: str = "measured") -> RecoveryProfile:
        """A measured profile.

        Parameters
        ----------
        q : sequence of float
            Flip probability for rounds 0, 1, ...; rounds beyond the last sample repeat it.
        name : str, optional
            Label used in reports.

        Returns
        -------
        RecoveryProfile
        """
        arr = np.asarray(q, float)

        def f(t):
            return arr[np.minimum(t.astype(int), len(arr) - 1)]

        return RecoveryProfile(f, name)


def risk_at(profile: RecoveryProfile, m: int, n: int, rel_accuracy: float = 1e-3) -> float:
    """Optimal parity risk of m identical tracks observed for n reports.

    Parameters
    ----------
    profile : RecoveryProfile
        Report channel shared by every track.
    m : int
        Number of tracks.
    n : int
        Reports per track.
    rel_accuracy : float, optional
        Passed to `track_error`.

    Returns
    -------
    float
        Theorem 1's track error combined by V14 Eq. (5).
    """
    e = track_error(profile.flips(n), rel_accuracy).value
    return parity_risk([e] * m)
