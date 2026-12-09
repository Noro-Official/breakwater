"""Reliability of a computation under bursts and background errors.

A computation runs for `duration_s` on a chip with QEC cycle time `cycle_time_s`. Bursts arrive as a
Poisson process at rate λ per second. Each burst causes a logical failure of the computation with
probability q (from a burst simulation such as `stim_burst.failure_rates`, net of the quiet failure rate,
or from a measurement). Between bursts the logical error rate is ε per round. Then

    P(success) = (1 - ε)^N · exp(-λ T q),     N = T / cycle_time

because failures caused by bursts are a thinned Poisson process. A share `flagged` of burst failures may be
caught (for example by a burst detector that triggers a retry); only the rest count as silent failures.

Inputs can be exact numbers or measurements: `Count(events, exposure)` for a rate (Jeffreys gamma
posterior) or `Fraction(failures, trials)` for a probability (Jeffreys beta posterior). Uncertainty is
carried to every output by Monte Carlo over those posteriors.

The model assumes independent bursts, a failure probability per burst that does not depend on what the
computation is doing when the burst lands, and background errors independent between rounds. It does not
model a burst's dead time beyond what q already includes.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

LEVEL = 0.95


@dataclass(frozen=True)
class Count:
    """`events` seen in `exposure` (seconds for a burst rate)."""

    events: int
    exposure: float

    def draw(self, rng, n):
        if self.events < 0 or self.exposure <= 0:
            raise ValueError("Count needs events >= 0 and a positive exposure")
        return rng.gamma(self.events + 0.5, 1.0 / self.exposure, n)

    @property
    def value(self) -> float:
        return self.events / self.exposure


@dataclass(frozen=True)
class Fraction:
    """`failures` in `trials`."""

    failures: int
    trials: int

    def draw(self, rng, n):
        if not 0 <= self.failures <= self.trials or self.trials <= 0:
            raise ValueError("Fraction needs 0 <= failures <= trials and trials > 0")
        return rng.beta(self.failures + 0.5, self.trials - self.failures + 0.5, n)

    @property
    def value(self) -> float:
        return self.failures / self.trials


@dataclass(frozen=True)
class Excess:
    """A failure probability caused by a burst, measured as failures/trials with the burst minus
    base_failures/base_trials without it (two independent samples, as `burst_failure` reports). Draws are
    differences of the two Jeffreys posteriors, cut at 0."""

    failures: int
    trials: int
    base_failures: int
    base_trials: int

    def draw(self, rng, n):
        a, b = Fraction(self.failures, self.trials), Fraction(self.base_failures, self.base_trials)
        return np.clip(a.draw(rng, n) - b.draw(rng, n), 0.0, 1.0)

    @property
    def value(self) -> float:
        return max(0.0, self.failures / self.trials - self.base_failures / self.base_trials)


@dataclass(frozen=True)
class StratifiedExcess:
    """The mean excess failure over impact positions: strata[i] = (failures, trials) with a burst at
    position i, against one shared quiet sample (base_failures / base_trials). Each position keeps its own
    uncertainty; the mean weights positions equally, which assumes impacts are equally likely at each, as
    on a uniform grid over the chip."""

    strata: tuple
    base_failures: int
    base_trials: int

    def draw(self, rng, n):
        b = Fraction(self.base_failures, self.base_trials).draw(rng, n)
        m = np.mean([Fraction(k, t).draw(rng, n) for k, t in self.strata], axis=0)
        return np.clip(m - b, 0.0, 1.0)

    @property
    def value(self) -> float:
        m = float(np.mean([k / t for k, t in self.strata]))
        return max(0.0, m - self.base_failures / self.base_trials)


Quantity = float | Count | Fraction | Excess | StratifiedExcess


def _point(x: Quantity) -> float:
    return float(x) if isinstance(x, (int, float)) else x.value


def _draw(x: Quantity, rng, n) -> np.ndarray:
    return np.full(n, float(x)) if isinstance(x, (int, float)) else x.draw(rng, n)


@dataclass(frozen=True)
class Chip:
    cycle_time_s: float
    burst_rate_per_s: Quantity  # bursts per second on this chip
    burst_failure: Quantity  # probability one burst fails the computation
    background_per_round: Quantity = 0.0  # logical error rate per QEC round without bursts
    flagged: float = 0.0  # share of burst failures that are detected (retry, not silent)
    restart_overhead_s: float = 0.0  # time lost per restart after a detected failure (reset, recalibrate)

    def __post_init__(self):
        if not (self.cycle_time_s > 0 and math.isfinite(self.cycle_time_s)):
            raise ValueError("cycle_time_s must be positive")
        if not 0 <= self.flagged <= 1:
            raise ValueError("flagged must be in [0, 1]")
        if not (self.restart_overhead_s >= 0 and math.isfinite(self.restart_overhead_s)):
            raise ValueError("restart_overhead_s must be a non-negative number")
        for name in ("burst_rate_per_s", "burst_failure", "background_per_round"):
            v = getattr(self, name)
            if isinstance(v, (int, float)) and (v < 0 or not math.isfinite(v)):
                raise ValueError(f"{name} must be a non-negative number")
        for name in ("burst_failure", "background_per_round"):
            v = getattr(self, name)
            if isinstance(v, (int, float)) and v > 1:
                raise ValueError(f"{name} is a probability")
            if isinstance(v, Count):
                raise ValueError(f"{name} is a probability: use Fraction, not Count")
        if isinstance(self.background_per_round, (Excess, StratifiedExcess)):
            raise ValueError("background_per_round is a rate per round: use a number or Fraction")
        if isinstance(self.burst_rate_per_s, (Fraction, Excess, StratifiedExcess)):
            raise ValueError("burst_rate_per_s is a rate: use Count, not Fraction")


def _rates(chip: Chip, lam, q, eps):
    """Silent burst failures per second, flagged per second, background failures per second."""
    silent = lam * q * (1 - chip.flagged)
    flagged = lam * q * chip.flagged
    bg = -np.log1p(-np.minimum(eps, 1 - 1e-300)) / chip.cycle_time_s
    return silent, flagged, bg


def _summ(x) -> dict:
    x = np.asarray(x, float)
    a = (1 - LEVEL) / 2
    return {"median": float(np.median(x)), "lo": float(np.quantile(x, a)), "hi": float(np.quantile(x, 1 - a))}


def evaluate(chip: Chip, duration_s: float, draws: int = 20000, seed: int = 0) -> dict:
    """Success probability, expected failures and their sources, and mean time to silent failure."""
    if not duration_s > 0:
        raise ValueError("duration_s must be positive")
    rng = np.random.default_rng(seed)
    lam, q, eps = (
        _draw(chip.burst_rate_per_s, rng, draws),
        _draw(chip.burst_failure, rng, draws),
        _draw(chip.background_per_round, rng, draws),
    )
    silent, flagged, bg = _rates(chip, lam, q, eps)
    p_success = np.exp(-(silent + bg) * duration_s)
    attempts, wall = _retries(flagged, duration_s, chip.restart_overhead_s)
    correct_per_hour = 3600.0 * p_success / wall
    with np.errstate(divide="ignore", invalid="ignore"):
        share = np.where(silent + bg > 0, silent / (silent + bg), np.nan)
        mttf = np.where(silent + bg > 0, 1 / (silent + bg), np.inf)
    P = _rates(
        chip,
        np.array([_point(chip.burst_rate_per_s)]),
        np.array([_point(chip.burst_failure)]),
        np.array([_point(chip.background_per_round)]),
    )
    ps0 = float(np.exp(-(P[0][0] + P[2][0]) * duration_s))
    return {
        "duration_s": duration_s,
        "rounds": duration_s / chip.cycle_time_s,
        "p_success": {"point": ps0, **_summ(p_success)},
        "expected_bursts": {"point": _point(chip.burst_rate_per_s) * duration_s, **_summ(lam * duration_s)},
        "expected_silent_burst_failures": {
            "point": float(P[0][0] * duration_s),
            **_summ(silent * duration_s),
        },
        "expected_flagged_burst_failures": {
            "point": float(P[1][0] * duration_s),
            **_summ(flagged * duration_s),
        },
        "expected_background_failures": {"point": float(P[2][0] * duration_s), **_summ(bg * duration_s)},
        "burst_share_of_silent_failures": _summ(share[np.isfinite(share)])
        if np.isfinite(share).any()
        else None,
        "mean_time_to_silent_failure_s": _summ(mttf),
        "expected_attempts": {
            "point": float(_retries(np.array([P[1][0]]), duration_s, chip.restart_overhead_s)[0][0]),
            **_summ(attempts),
        },
        "expected_wall_time_s": {
            "point": float(_retries(np.array([P[1][0]]), duration_s, chip.restart_overhead_s)[1][0]),
            **_summ(wall),
        },
        "correct_results_per_hour": {
            "point": float(
                3600.0 * ps0 / _retries(np.array([P[1][0]]), duration_s, chip.restart_overhead_s)[1][0]
            ),
            **_summ(correct_per_hour),
        },
        "uncertain_inputs": [
            k
            for k in ("burst_rate_per_s", "burst_failure", "background_per_round")
            if not isinstance(getattr(chip, k), (int, float))
        ],
    }


def _retries(flag_rate, duration_s: float, overhead_s: float):
    """Restart on every detected failure. Detected failures arrive at flag_rate per second; an attempt
    completes if none lands within duration_s, so attempts are geometric with mean exp(g T), and the
    expected wall-clock time to one completion is (exp(g T) - 1) (1 / g + overhead), which tends to T as g
    goes to 0. The completed attempt's answer is still wrong with the silent-failure probability."""
    g = np.asarray(flag_rate, float)
    gT = g * duration_s
    attempts = np.exp(gT)
    with np.errstate(divide="ignore", invalid="ignore"):
        wall = np.where(g > 0, np.expm1(gT) * (1 / np.where(g > 0, g, 1) + overhead_s), duration_s)
    return attempts, wall


def max_burst_rate(chip: Chip, duration_s: float, target: float) -> float:
    """Largest burst rate (per second) that keeps P(success) >= target, at the point values of the other
    inputs. 0 if the background alone misses the target; inf if bursts never fail silently."""
    q = _point(chip.burst_failure) * (1 - chip.flagged)
    eps = _point(chip.background_per_round)
    budget = -math.log(target) + (duration_s / chip.cycle_time_s) * math.log1p(-eps)
    if budget <= 0:
        return 0.0
    return math.inf if q == 0 else budget / (duration_s * q)


def max_burst_failure(chip: Chip, duration_s: float, target: float) -> float:
    """Largest per-burst failure probability that keeps P(success) >= target (capped at 1)."""
    lam = _point(chip.burst_rate_per_s) * (1 - chip.flagged)
    eps = _point(chip.background_per_round)
    budget = -math.log(target) + (duration_s / chip.cycle_time_s) * math.log1p(-eps)
    if budget <= 0:
        return 0.0
    return 1.0 if lam == 0 else min(1.0, budget / (duration_s * lam))


def max_duration(chip: Chip, target: float) -> float:
    """Longest computation (seconds) with P(success) >= target, at point values."""
    s, _, b = _rates(
        chip,
        np.array([_point(chip.burst_rate_per_s)]),
        np.array([_point(chip.burst_failure)]),
        np.array([_point(chip.background_per_round)]),
    )
    total = float(s[0] + b[0])
    return math.inf if total == 0 else -math.log(target) / total


def compare(chips: dict[str, Chip], duration_s: float, draws: int = 20000, seed: int = 0) -> dict:
    """Evaluate several designs on common random numbers, so differences are not Monte Carlo noise."""
    return {k: evaluate(c, duration_s, draws, seed) for k, c in chips.items()}


def _fmt(d: dict, f) -> str:
    mid = f(d["point"] if "point" in d else d["median"])
    lo, hi = f(d["lo"]), f(d["hi"])
    return mid if lo == hi else f"{mid} ({lo} to {hi})"


def to_markdown(
    results: dict[str, dict], target: float | None = None, chips: dict[str, Chip] | None = None
) -> str:
    def pct(x):
        return f"{100 * x:.3g}%" if x >= 1e-4 else f"{x:.2g}"

    def num(x):
        return f"{x:.3g}"

    def dur(x):
        if not math.isfinite(x):
            return "∞"
        for u, s in (("days", 86400), ("h", 3600), ("min", 60), ("s", 1), ("ms", 1e-3)):
            if x >= s:
                return f"{x / s:.3g} {u}"
        return f"{x * 1e6:.3g} us"

    names = list(results)
    T = results[names[0]]["duration_s"]
    uncertain = any(results[n]["uncertain_inputs"] for n in names)
    lines = [
        f"Computation of {dur(T)} ({results[names[0]]['rounds']:.3g} rounds). "
        + (
            f"Values are point estimates with {LEVEL:.0%} intervals from the measured inputs."
            if uncertain
            else "All inputs are exact numbers, so no intervals are shown."
        ),
        "",
        "| | " + " | ".join(names) + " |",
        "|---|" + "---|" * len(names),
    ]
    rows = [
        ("P(success)", "p_success", pct),
        ("bursts during the run", "expected_bursts", num),
        ("silent failures from bursts", "expected_silent_burst_failures", num),
        ("flagged failures from bursts", "expected_flagged_burst_failures", num),
        ("background failures", "expected_background_failures", num),
    ]
    for label, key, f in rows:
        lines.append(f"| {label} | " + " | ".join(_fmt(results[n][key], f) for n in names) + " |")
    lines.append(
        "| burst share of silent failures | "
        + " | ".join(
            "–"
            if results[n]["burst_share_of_silent_failures"] is None
            else _fmt(results[n]["burst_share_of_silent_failures"], pct)
            for n in names
        )
        + " |"
    )
    lines.append(
        "| mean time to silent failure | "
        + " | ".join(_fmt(results[n]["mean_time_to_silent_failure_s"], dur) for n in names)
        + " |"
    )
    if target is not None and chips:
        lines.append(
            f"| longest run at P(success) ≥ {pct(target)} | "
            + " | ".join(dur(max_duration(chips[n], target)) for n in names)
            + " |"
        )
        lines.append(
            f"| burst rate allowed for this run at {pct(target)} | "
            + " | ".join(f"{max_burst_rate(chips[n], T, target):.3g} /s" for n in names)
            + " |"
        )
    lines += [
        "",
        "Assumes independent bursts and a per-burst failure probability that does not depend on when "
        "the burst lands; see `breakwater_qec.burst_reliability`.",
        "",
    ]
    return "\n".join(lines)


def parse_duration(text: str) -> float:
    """Seconds from '3600', '10min', '1h', '2d', '500us' and the like."""
    units = {"us": 1e-6, "ms": 1e-3, "s": 1, "min": 60, "h": 3600, "d": 86400, "days": 86400}
    t = str(text).strip()
    for u in sorted(units, key=len, reverse=True):
        if t.endswith(u) and t[: -len(u)].strip():
            return float(t[: -len(u)]) * units[u]
    return float(t)


def parse_quantity(text: str, kind: str) -> Quantity:
    """'0.3' is exact; 'k/n' is a measurement: a Count (events / seconds) for kind 'rate', a Fraction otherwise;
    'k/n-j/m' is an Excess (failures with a burst minus failures without, as burst_failure reports), and
    'k1/n1;k2/n2;...-j/m' a StratifiedExcess (several impact positions against one quiet sample)."""
    t = str(text).replace(" ", "")
    if kind != "rate" and "-" in t and ";" in t.split("-", 1)[0]:
        left, right = t.split("-", 1)
        strata = tuple(tuple(int(v) for v in part.split("/")) for part in left.split(";"))
        c, d = right.split("/")
        return StratifiedExcess(strata, int(c), int(d))
    if kind != "rate" and t.count("/") == 2 and "-" in t:
        left, right = t.split("-", 1)
        (a, b), (c, d) = left.split("/"), right.split("/")
        return Excess(int(a), int(b), int(c), int(d))
    if "/" in t:
        a, b = t.split("/", 1)
        return Count(int(a), parse_duration(b)) if kind == "rate" else Fraction(int(a), int(b))
    return float(t)
