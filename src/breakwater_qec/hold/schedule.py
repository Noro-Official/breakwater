"""Hold-the-merge scheduling for a lattice-surgery CNOT under a radiation burst.

A lattice-surgery CNOT measures a ZZ parity (control with ancilla) and then an XX parity (ancilla with
target). When a burst is flagged, the controller keeps the ZZ merge open for extra rounds while the
relaxation burst decays, and only then starts the XX merge. Nothing else changes: no extra qubits, the same
decoder. This module holds the schedule itself, the decision of when to hold, and what the hold costs.

Round convention (that of the PACER simulator, Kim 2026): rounds are counted from 0. The CNOT runs
``pre = d + 1`` rounds of separate patches, the ZZ merge for ``d`` rounds (``d + hold`` when held), the XX
merge for ``d`` rounds and ``d`` rounds after it. In the published studies the burst starts at round
``d - 1``, two rounds before the ZZ merge, and its relaxation excess decays as ``exp(-(t - t0) / tau)``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

#: Hold length of every published study (rounds added to the ZZ merge).
DEFAULT_HOLD = 50


@dataclass(frozen=True)
class CnotSchedule:
    """Round-by-round schedule of an ancilla-mediated lattice-surgery CNOT, with an optional hold.

    distance: code distance d. hold: extra ZZ-merge rounds (0 for the standard schedule). pre, zz, xx,
    post: phase lengths in rounds (None takes the published defaults d + 1, d, d, d). gap: rounds between
    the ZZ split and the XX merge (0 in every published study)."""

    distance: int
    hold: int = 0
    pre: int | None = None
    zz: int | None = None
    gap: int = 0
    xx: int | None = None
    post: int | None = None

    def __post_init__(self) -> None:
        if self.distance < 3 or self.distance % 2 == 0:
            raise ValueError("distance must be an odd integer >= 3")
        if self.hold < 0 or self.gap < 0:
            raise ValueError("hold and gap must be >= 0")

    @property
    def n_pre(self) -> int:
        return self.distance + 1 if self.pre is None else int(self.pre)

    @property
    def n_zz(self) -> int:
        """Rounds of the ZZ merge including the hold."""
        return (self.distance if self.zz is None else int(self.zz)) + self.hold

    @property
    def n_xx(self) -> int:
        return self.distance if self.xx is None else int(self.xx)

    @property
    def n_post(self) -> int:
        return self.distance if self.post is None else int(self.post)

    @property
    def zz_start(self) -> int:
        return self.n_pre

    @property
    def hold_start(self) -> int:
        """First held round: the round the standard schedule would have split the ZZ merge."""
        return self.zz_start + self.n_zz - self.hold

    @property
    def xx_start(self) -> int:
        return self.zz_start + self.n_zz + self.gap

    @property
    def rounds(self) -> int:
        return self.n_pre + self.n_zz + self.gap + self.n_xx + self.n_post

    @property
    def default_onset(self) -> int:
        """Burst onset used in the published studies: round d - 1."""
        return self.distance - 1

    def phases(self) -> list[str]:
        """One label per round: "sep", "zz", "hold", "gap", "xx" or "post"."""
        return (
            ["sep"] * self.n_pre
            + ["zz"] * (self.n_zz - self.hold)
            + ["hold"] * self.hold
            + ["gap"] * self.gap
            + ["xx"] * self.n_xx
            + ["post"] * self.n_post
        )

    def segments(self) -> list[tuple[str, int, int]]:
        """(label, first round, last round + 1) of each non-empty phase."""
        out: list[tuple[str, int, int]] = []
        for k, lab in enumerate(self.phases()):
            if out and out[-1][0] == lab:
                out[-1] = (lab, out[-1][1], k + 1)
            else:
                out.append((lab, k, k + 1))
        return out

    def excess_at(self, t: float, tau: float, onset: float | None = None) -> float:
        """Relaxation excess of a burst at round t, as a fraction of its peak (0 before onset)."""
        t0 = self.default_onset if onset is None else onset
        return 0.0 if t < t0 else math.exp(-(t - t0) / tau)

    def excess_at_xx_start(self, tau: float, onset: float | None = None) -> float:
        """Fraction of the peak relaxation excess left when the XX merge starts."""
        return self.excess_at(self.xx_start, tau, onset)

    def timeline(self, tau: float, onset: float | None = None) -> str:
        """Plain-text timeline of the phases with the burst excess at each phase start."""
        lines = [f"d = {self.distance}, hold = {self.hold} rounds, {self.rounds} rounds in all"]
        for lab, a, b in self.segments():
            lines.append(
                f"  {lab:<5} rounds {a:>3}-{b - 1:<3} ({b - a:>3})  excess at start {self.excess_at(a, tau, onset):.2f}"
            )
        return "\n".join(lines)


@dataclass(frozen=True)
class BurstConditions:
    """What is known or assumed about a burst, in the published model's units.

    amplitude_scale: burst amplitude relative to the phonon model's plateau (1 = the published studies).
    tau_rounds: decay time of the relaxation excess in syndrome rounds. q_phi: added burst phase-error
    probability per round."""

    amplitude_scale: float = 1.0
    tau_rounds: float = 30.0
    q_phi: float = 0.02


@dataclass(frozen=True)
class RegimeItem:
    condition: str
    status: str  # "tested-benefit", "tested-no-benefit", "fragile", "untested"
    note: str


@dataclass(frozen=True)
class RegimeCheck:
    """Where a planned hold sits relative to the published evidence ("Where the hold works", Kim 2026)."""

    items: tuple[RegimeItem, ...]

    @property
    def inside(self) -> bool:
        """True when every condition is one under which a benefit was measured."""
        return all(i.status == "tested-benefit" for i in self.items)

    def report(self) -> str:
        mark = {
            "tested-benefit": "ok",
            "fragile": "fragile",
            "tested-no-benefit": "NO",
            "untested": "untested",
        }
        lines = [f"  [{mark[i.status]:>8}] {i.condition}: {i.note}" for i in self.items]
        head = (
            "inside the tested regime"
            if self.inside
            else "outside the tested regime: the published results do not support a benefit here"
        )
        return head + "\n" + "\n".join(lines)


def regime(distance: int, burst: BurstConditions, hold: int = DEFAULT_HOLD) -> RegimeCheck:
    """Compare a planned hold with the conditions under which the hold was measured to help.

    The thresholds are the published ones (p = 1e-3 background, onset d - 1, hold 50): the benefit reversed
    below about 0.85 of the plateau amplitude at d = 9 (AMP); it was measured for tau = 21 to 36 rounds (BQ1P,
    DSC, MB); there was no resolved benefit at q_phi = 0.05 (D13P); and at d = 9 it did not resolve on two of
    three fresh banks (TI9, AMP), while at d >= 11 it was large in every test."""
    items = []
    if distance >= 11:
        items.append(
            RegimeItem(
                "distance", "tested-benefit", f"d = {distance}: large benefit in every test at d >= 11"
            )
        )
    elif distance == 9:
        items.append(
            RegimeItem("distance", "fragile", "d = 9: benefit did not resolve on two of three fresh banks")
        )
    else:
        items.append(
            RegimeItem("distance", "untested", f"d = {distance} < 9 was not tested with a 50-round hold")
        )
    a = burst.amplitude_scale
    if a >= 1.0:
        items.append(RegimeItem("burst amplitude", "tested-benefit", f"{a:g} x plateau (studies used 1.0)"))
    elif a >= 0.85:
        items.append(
            RegimeItem("burst amplitude", "fragile", f"{a:g} x plateau: near the d = 9 crossover (~0.85)")
        )
    else:
        items.append(
            RegimeItem(
                "burst amplitude", "tested-no-benefit", f"{a:g} x plateau: hold harmed at d = 9 below ~0.85"
            )
        )
    tau = burst.tau_rounds
    left = math.exp(-hold / tau) if tau > 0 else 0.0
    if 21 <= tau <= 36:
        items.append(
            RegimeItem(
                "burst decay", "tested-benefit", f"tau = {tau:g} rounds ({left:.0%} left after the hold)"
            )
        )
    elif tau < 21:
        items.append(
            RegimeItem("burst decay", "untested", f"tau = {tau:g} < 21 rounds: a shorter hold may do")
        )
    else:
        items.append(
            RegimeItem(
                "burst decay",
                "untested",
                f"tau = {tau:g} > 36 rounds: {left:.0%} of the burst outlasts the hold",
            )
        )
    q = burst.q_phi
    if q <= 0.02:
        items.append(RegimeItem("burst dephasing", "tested-benefit", f"q_phi = {q:g} <= 0.02"))
    elif q < 0.05:
        items.append(
            RegimeItem("burst dephasing", "fragile", f"q_phi = {q:g}: between 0.02 (benefit) and 0.05")
        )
    else:
        items.append(
            RegimeItem("burst dephasing", "tested-no-benefit", f"q_phi = {q:g}: no resolved benefit at 0.05")
        )
    return RegimeCheck(tuple(items))


@dataclass
class DetectionCountTrigger:
    """Syndrome-only burst trigger of the TI9 study: fire when the largest number of detection events in any
    ``window`` consecutive rounds, up to the decision round, reaches ``threshold``.

    The decision round is ``latency`` rounds before the standard ZZ merge's last round, so the held and
    standard circuits are identical up to it. Use `calibrate` to set the threshold from burst-free shots."""

    threshold: int
    window: int = 2
    latency: int = 2

    def decision_round(self, schedule: CnotSchedule) -> int:
        return schedule.hold_start - 1 - self.latency

    def statistic(self, counts: np.ndarray, schedule: CnotSchedule) -> np.ndarray:
        """Per shot, the largest windowed detection count up to the decision round.

        counts: (shots, rounds) array of syndrome detection events per round (final data-measurement
        detectors excluded)."""
        c = np.atleast_2d(np.asarray(counts, dtype=np.int64))[:, : self.decision_round(schedule) + 1]
        win = c.copy()
        for k in range(1, self.window):
            win[:, k:] += c[:, :-k]
        return win.max(axis=1)

    def fires(self, counts: np.ndarray, schedule: CnotSchedule) -> np.ndarray:
        return self.statistic(counts, schedule) >= self.threshold

    @staticmethod
    def threshold_from_histogram(histogram: np.ndarray, max_false_trigger: float = 0.01) -> tuple[int, float]:
        """Smallest threshold T with P(statistic >= T) <= max_false_trigger on burst-free shots.

        histogram[k] is the number of burst-free shots whose statistic equals k. Returns (T, rate at T)."""
        h = np.asarray(histogram, dtype=float)
        tail = h[::-1].cumsum()[::-1] / h.sum()
        for t in range(len(tail) + 1):
            if t >= len(tail) or tail[t] <= max_false_trigger:
                return t, float(tail[t]) if t < len(tail) else 0.0
        raise AssertionError("unreachable")

    @classmethod
    def calibrate(
        cls,
        quiet_counts: np.ndarray,
        schedule: CnotSchedule,
        max_false_trigger: float = 0.01,
        window: int = 2,
        latency: int = 2,
    ) -> DetectionCountTrigger:
        """Set the threshold from burst-free per-round detection counts (shots, rounds)."""
        probe = cls(threshold=0, window=window, latency=latency)
        stat = probe.statistic(quiet_counts, schedule)
        t, _ = cls.threshold_from_histogram(np.bincount(stat), max_false_trigger)
        return cls(threshold=t, window=window, latency=latency)


@dataclass
class HoldScheduler:
    """Chooses the CNOT schedule: hold the ZZ merge by ``hold`` rounds when a burst is flagged.

    trigger: None holds whenever ``decide`` is told a burst was flagged (an external flag such as a muon
    detector, or the oracle onset of the published studies); a `DetectionCountTrigger` decides from
    detection counts."""

    distance: int
    hold: int = DEFAULT_HOLD
    trigger: DetectionCountTrigger | None = None
    _standard: CnotSchedule = field(init=False, repr=False)
    _held: CnotSchedule = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self._standard = CnotSchedule(self.distance)
        self._held = CnotSchedule(self.distance, hold=self.hold)

    @property
    def standard(self) -> CnotSchedule:
        return self._standard

    @property
    def held(self) -> CnotSchedule:
        return self._held

    def decide(self, flagged: bool | None = None, counts: np.ndarray | None = None) -> np.ndarray:
        """Whether to hold, per shot. Pass an external flag, or per-round detection counts with a trigger."""
        if counts is not None:
            if self.trigger is None:
                raise ValueError("detection counts need a trigger")
            return self.trigger.fires(counts, self._standard)
        if flagged is None:
            raise ValueError("pass flagged or counts")
        return np.atleast_1d(np.asarray(flagged, dtype=bool))

    def schedule(self, flagged: bool) -> CnotSchedule:
        return self._held if flagged else self._standard


def triggered_failures(normal: np.ndarray, held: np.ndarray, fired: np.ndarray) -> np.ndarray:
    """Failures of the policy "hold if the trigger fired, otherwise not", from paired arms.

    The held and standard circuits are identical up to the decision round, so with equal shots per arm the
    policy's failures are the held arm's failures on fired shots plus the standard arm's on the others
    (the TI9 estimator). Arrays are per shot (or per event, with fired as a per-event flag)."""
    f = np.asarray(fired, dtype=bool)
    return np.where(f, np.asarray(held), np.asarray(normal))


@dataclass(frozen=True)
class HoldCost:
    rounds_added: int
    duration_ratio: float
    runtime_fraction: float
    note: str


def cost(
    distance: int,
    hold: int = DEFAULT_HOLD,
    bursts_per_minute: float = 1.0,
    false_triggers_per_burst: float = 0.0,
    cycle_us: float = 1.0,
) -> HoldCost:
    """Time cost of holding: rounds added per held gate, held/standard CNOT duration, and the fraction of
    runtime spent holding at a given burst rate (one burst per minute was reported on a gap-engineered
    processor, Kurilovich et al. 2025). False triggers each cost one hold as well."""
    std, held = CnotSchedule(distance), CnotSchedule(distance, hold=hold)
    per_minute_us = 60e6
    frac = bursts_per_minute * (1 + false_triggers_per_burst) * hold * cycle_us / per_minute_us
    return HoldCost(
        rounds_added=hold,
        duration_ratio=held.rounds / std.rounds,
        runtime_fraction=frac,
        note=f"{hold * cycle_us:g} us per hold at a {cycle_us:g} us cycle",
    )
