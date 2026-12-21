"""How long a logical measurement must stay open under a recovering report channel.

`required_hold(profile, m, eps)` answers in the isolated-track model of PACER V14 Sec. IV and the Recovery
Theory: m independent tracks share a recovery profile q(t), and the measurement closes after n reports. It
returns

- `exact`: the smallest n whose optimal parity risk is at most eps (Theorem 1, computed);
- `bracket`: (lo, hi) from Theorem 1's finite bounds alone, valid for any profile and initial bias. The exact
  value lies inside; in V14's regime the bracket is narrow (a round or two);
- `asymptotic`: Theorem 2's limiting law where its hypotheses apply (power-law onset), with L = log(1/(2u)),
  u the per-track target: n ~ (tau^(p-1) L / A)^(1/p), p = 2 beta + 1, A = c^2 / (2p). At finite targets
  this is the usable form; the boxed n* = (6 tau^2 log m)^(1/3) drops eps and was found to give only 45-81%
  of the exact hold, so it is reported separately as `n_star` for reference only;
- `fixed_bias`: the bounded-time law n ~ L / (-log(1 - b0^2)/2) when the first report already carries bias
  b0 (Theorem 2, initial-bias crossover). V14's T6 channel is in this regime, which is why its required hold
  barely depends on distance.

The asymptotic laws are reported with the regime they assume; at V14's scale (tau ~ 21-36, d <= 17) only the
exact value and the bracket should be quoted. None of this prices the extra exposure of holding: a longer
hold also adds data and frame errors (V14 Sec. VI), so the isolated-model hold is a lower bound on what a
circuit needs, not a recommended schedule by itself.

`seam_dead_time` gives the empirical extra hold caused by hidden seam data faults (single data errors that
flip two neighbouring merged checks), from exact-decoder studies of the strip model (`theory.strip`).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from .tracks import RecoveryProfile, evidence, parity_risk, per_track_target, track_error


@dataclass(frozen=True)
class HoldRequirement:
    """Reports a merge needs, from `required_hold`.

    Attributes
    ----------
    exact : int or None
        Smallest n meeting the target (Theorem 1, computed); None if not reached by `n_max`.
    bracket : tuple
        ``(lo, hi)`` from Theorem 1's finite bounds; `exact` lies inside. ``hi`` is None if not reached.
    asymptotic : float or None
        Theorem 2's law at finite eps, where its hypotheses hold.
    n_star : float or None
        The bare asymptotic n*, for reference only.
    fixed_bias : float or None
        The bounded-time law when the first report already carries bias.
    m, eps, profile
        The inputs.
    notes : tuple of str
        Which regime applies and which numbers to quote.
    """

    exact: int | None
    bracket: tuple[int, int | None]
    asymptotic: float | None
    n_star: float | None
    fixed_bias: float | None
    m: int
    eps: float
    profile: str
    notes: tuple[str, ...]

    def report(self) -> str:
        """The requirement as plain text, with its notes."""
        lines = [
            f"Required reports for parity risk <= {self.eps:g} with m = {self.m} tracks, {self.profile}:",
            f"  exact (Theorem 1):          {self.exact if self.exact is not None else 'not reached'}",
            f"  finite-bound bracket:       [{self.bracket[0]}, {self.bracket[1] if self.bracket[1] is not None else 'not reached'}]",
        ]
        if self.asymptotic is not None:
            lines.append(f"  Theorem 2 law (finite eps): {self.asymptotic:.1f}")
        if self.n_star is not None:
            lines.append(
                f"  n* = (2p tau^2beta log m / c^2)^(1/p): {self.n_star:.1f} (asymptotic reference only)"
            )
        if self.fixed_bias is not None:
            lines.append(f"  fixed-initial-bias law:     {self.fixed_bias:.1f}")
        lines += [f"  note: {n}" for n in self.notes]
        return "\n".join(lines)


def _first(pred, n_max: int, lo: int = 0, hi: int | None = None) -> int | None:
    """Smallest n in (lo, n_max] with pred(n) true, for a monotone predicate: doubling from lo, then
    bisection (so an expensive predicate is never evaluated far beyond the answer)."""
    if hi is None:
        step, hi = 1, lo + 1
        while hi <= n_max and not pred(hi):
            lo, step = hi, step * 2
            hi = lo + step
        if hi > n_max:
            if not pred(n_max):
                return None
            hi = n_max
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if pred(mid):
            hi = mid
        else:
            lo = mid
    return hi


def required_hold(
    profile: RecoveryProfile,
    m: int,
    eps: float,
    n_max: int | None = None,
    rel_accuracy: float = 1e-3,
) -> HoldRequirement:
    """Reports needed before m identical recovering tracks determine their parity with risk <= eps.

    Brackets the answer with Theorem 1's O(n) finite bounds first and computes the exact risk only inside
    the bracket.

    Parameters
    ----------
    profile : RecoveryProfile
        Report channel shared by every track.
    m : int
        Number of tracks (d + 1 for the ZZ seam of PACER's CNOT).
    eps : float
        Target parity risk, 0 < eps < 1/2.
    n_max : int, optional
        Largest n to try (default 10 tau, at least 64; 10,000 without tau).
    rel_accuracy : float, optional
        Passed to `track_error`.

    Returns
    -------
    HoldRequirement

    Raises
    ------
    ValueError
        If eps is outside (0, 1/2) or m < 1.
    """
    if not (0 < eps < 0.5) or m < 1:
        raise ValueError("need 0 < eps < 1/2 and m >= 1")
    if n_max is None:
        n_max = int(10 * profile.tau) if profile.tau else 10_000
        n_max = max(n_max, 64)
    u = per_track_target(eps, m)
    L = math.log(1 / (2 * u))

    def exact_ok(n):
        return parity_risk([track_error(profile.flips(n), rel_accuracy).value] * m) <= eps

    def upper_ok(n):  # e <= 1/2 exp(-I): risk with this e is an upper bound
        I, _ = evidence(profile.flips(n))
        return parity_risk([0.5 * math.exp(-I)] * m) <= eps

    def lower_ok(n):  # e >= 1/2 exp(-I - sqrt V)
        I, V = evidence(profile.flips(n))
        return parity_risk([0.5 * math.exp(-I - math.sqrt(V))] * m) <= eps

    hi = _first(upper_ok, n_max)
    lo = _first(lower_ok, n_max) or n_max
    # the exact answer lies in [lo, hi]: bisect there only
    if hi is None:
        exact = _first(exact_ok, n_max, lo=lo - 1)
    else:
        exact = _first(exact_ok, hi, lo=lo - 1, hi=hi) if lo < hi else hi
    notes: list[str] = []
    asym = n_star = fixed = None
    if profile.c is not None and profile.beta is not None and profile.tau is not None and profile.b0 == 0:
        p = 2 * profile.beta + 1
        A = profile.c**2 / (2 * p)
        asym = (profile.tau ** (p - 1) * L / A) ** (1 / p)
        n_star = (profile.tau ** (p - 1) * math.log(m) / A) ** (1 / p) if m > 1 else None
        if asym > 0.3 * profile.tau:
            notes.append(
                "the law assumes n << tau; here n is a sizeable fraction of tau, use the exact value"
            )
    b0 = 1 - 2 * float(profile.flips(1)[0])
    if b0 >= 1:  # a perfect first report: one report settles the track, and the bias law has no meaning
        fixed = 1.0
        notes.append("the first report is perfect: one report settles each track")
    elif b0 > 0.05:
        fixed = L / (-math.log(1 - b0**2) / 2)
        notes.append(
            f"the first report already has bias {b0:.2f}: bounded-time regime, the tau-exponents of the "
            "saturated start do not apply"
        )
    return HoldRequirement(exact, (lo, hi), asym, n_star, fixed, m, eps, profile.name, tuple(notes))


def critical_tau(d: int) -> float:
    """Recovery Theory's critical recovery time for a d-round merge.

    tau_c ~ d^(3/2) / sqrt(6 log d) for exponential recovery with m = d + 1 tracks. Asymptotic only: exact
    computation puts it 3-6x lower for d <= 25.

    Parameters
    ----------
    d : int
        Code distance, at least 2.

    Returns
    -------
    float
    """
    return d**1.5 / math.sqrt(6 * math.log(d))


@dataclass(frozen=True)
class DeadTime:
    """Extra hold from hidden seam faults, from `seam_dead_time` (empirical, rounds)."""

    closed_form: float
    fit: float
    in_tested_range: bool
    note: str


def seam_dead_time(p_seam: float, tau: float, m: int = 25) -> DeadTime:
    """Empirical extra hold (rounds) that hidden seam data faults at rate p_seam (per neighbouring track pair
    per round) add to a linearly recovering merge with recovery time tau.

    Two estimates from exact-decoder studies of the strip model (2% target, linear onset):
    `closed_form` = C sqrt(p) tau with C = 2.07 (the derived constant for wide seams; accurate to -21%..+2% at
    m = 25 for p in [1e-3, 3e-3]); `fit` = 5.2 p^0.65 tau (within 3% at m = 25, tau = 1e4, p in [1e-4,
    3e-3]). Both are empirical rules, not theorems. They hold the fault rate constant; a burst whose seam
    errors decay with it needs `theory.strip` directly.

    Parameters
    ----------
    p_seam : float
        Seam fault probability per neighbouring track pair per round.
    tau : float
        Recovery time, rounds.
    m : int, optional
        Number of tracks (default 25).

    Returns
    -------
    DeadTime
        Both estimates and whether the inputs lie in the tested range.
    """
    closed = 2.07 * math.sqrt(p_seam) * tau
    fit = 5.2 * p_seam**0.65 * tau
    ok = (1e-4 <= p_seam <= 3e-3) and (300 <= tau <= 1e4) and (12 <= m <= 25)
    note = (
        "inside the tested range (m 12-25, tau 300-1e4, p 1e-4-3e-3)"
        if ok
        else "outside the tested range: compute with theory.strip instead"
    )
    return DeadTime(closed, fit, ok, note)
