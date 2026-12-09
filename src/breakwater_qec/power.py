"""Power analysis: how much data an experiment or a simulation needs before it can answer its question.

- `shots_for_ratio`: shots per arm to resolve a ratio of two logical failure rates (e.g. shallow / typed),
  by a two-sided Wald test on the log ratio of independent binomial arms. Paired designs (both arms
  decoded on the same shots) need fewer; this is the conservative case.
- `ratio_power`: the power and the expected interval of that ratio at a given number of shots.
- `exposure_for_rate`: bursts, and the exposure that collects them, for a burst rate to a given relative
  precision (exact Garwood interval).
- `exposure_to_see`: exposure needed to see at least m bursts with a given probability.
- `holdout_power` and `events_for_holdout`: power of `burst_holdout` to catch a model that is wrong by a
  given factor, by simulation with synthetic events. Its answer depends on how noisy each event's curve
  and footprint are, which `synthetic_events` sets and the report states.
"""

from __future__ import annotations

import math

import numpy as np

from .burst_fit import BurstEvent, rate_interval


def _z(p: float) -> float:
    from scipy.stats import norm

    return float(norm.ppf(p))


def _check_p(*ps):
    for p in ps:
        if not 0 < p < 1:
            raise ValueError("failure probabilities must be strictly between 0 and 1")


def shots_for_ratio(p_a: float, p_b: float, alpha: float = 0.05, power: float = 0.8) -> int:
    """Shots per arm for a two-sided level-alpha test of p_a / p_b = 1 to have the given power."""
    _check_p(p_a, p_b)
    if p_a == p_b:
        return math.inf  # type: ignore[return-value]
    v1 = (1 - p_a) / p_a + (1 - p_b) / p_b
    z = _z(1 - alpha / 2) + _z(power)
    return int(math.ceil(z * z * v1 / math.log(p_a / p_b) ** 2))


def ratio_power(p_a: float, p_b: float, shots: int, alpha: float = 0.05) -> dict:
    """Power of that test at `shots` per arm, and the expected 1 - alpha interval for the ratio."""
    _check_p(p_a, p_b)
    se = math.sqrt(((1 - p_a) / p_a + (1 - p_b) / p_b) / shots)
    d = abs(math.log(p_a / p_b))
    za = _z(1 - alpha / 2)
    from scipy.stats import norm

    pw = float(norm.sf(za - d / se) + norm.cdf(-za - d / se))
    r = p_a / p_b
    return {
        "power": pw,
        "ratio": r,
        "expected_interval": [r * math.exp(-za * se), r * math.exp(za * se)],
        "expected_failures": [p_a * shots, p_b * shots],
    }


def exposure_for_rate(rate: float, rel_half_width: float, level: float = 0.95) -> dict:
    """Smallest number of bursts k whose exact interval has half-width <= rel_half_width * k, and the
    exposure (in the rate's units) expected to collect them."""
    if not (rate > 0 and 0 < rel_half_width < 10):
        raise ValueError("rate must be positive and rel_half_width in (0, 10)")
    k = 1
    while True:
        lo, hi = rate_interval(k, 1.0, level)
        if (hi - lo) / 2 <= rel_half_width * k:
            return {"events": k, "exposure": k / rate, "interval_at_k": [lo / k, hi / k]}
        k = k + 1 if k < 100 else int(k * 1.05) + 1


def exposure_to_see(rate: float, events: int, probability: float = 0.9) -> float:
    """Exposure t with P(Poisson(rate * t) >= events) = probability."""
    if not (rate > 0 and events >= 1 and 0 < probability < 1):
        raise ValueError("rate > 0, events >= 1 and probability in (0, 1) required")
    from scipy.stats import gamma

    return float(gamma.ppf(probability, events) / rate)


def synthetic_events(
    n: int,
    tau: float,
    affected: float = 30,
    tau_scatter: float = 0.15,
    affected_scatter: float = 0.1,
    amplitude: float = 40.0,
    noise: float = 0.5,
    length: int = 600,
    seed: int = 0,
) -> list[BurstEvent]:
    """Events with exponential excess curves. Each event's decay time and footprint scatter by the given
    relative amounts (lognormal); `noise` is the per-round noise on the excess curve."""
    rng = np.random.default_rng(seed)
    t = np.arange(length)
    out = []
    for _ in range(n):
        ti = tau * math.exp(rng.normal(0, tau_scatter))
        ai = max(1, int(round(affected * math.exp(rng.normal(0, affected_scatter)))))
        curve = amplitude * np.exp(-t / ti) + rng.normal(0, noise, length)
        out.append(
            BurstEvent(start=0, end=1, peak_z=10.0, tau_rounds=float(ti), affected=ai, curve=curve.tolist())
        )
    return out


def holdout_power(
    per_half: int,
    tau_ratio: float = 1.0,
    footprint_ratio: float = 1.0,
    sims: int = 100,
    seed: int = 0,
    n_perm: int = 500,
    **event_kw,
) -> dict:
    """Share of simulated holdout tests that call the model inconsistent when the test half's decay time is
    tau_ratio times, and its footprint footprint_ratio times, the fit half's. With both ratios 1 this is
    the false-alarm rate."""
    from .burst_holdout import evaluate, predict

    tau, aff = event_kw.pop("tau", 60.0), event_kw.pop("affected", 30.0)
    fails = 0
    by: dict[str, int] = {}
    for s in range(sims):
        f = synthetic_events(per_half, tau, aff, seed=2 * s + 1 + 1000 * seed, **event_kw)
        t = synthetic_events(
            per_half, tau * tau_ratio, aff * footprint_ratio, seed=2 * s + 2 + 1000 * seed, **event_kw
        )
        r = evaluate(predict(f, 1e9, n_boot=50, seed=s), t, 1e9, f, n_boot=n_perm, seed=s)
        fails += r["verdict"] == "inconsistent"
        for k in r["failed"]:
            by[k] = by.get(k, 0) + 1
    return {
        "per_half": per_half,
        "tau_ratio": tau_ratio,
        "footprint_ratio": footprint_ratio,
        "sims": sims,
        "power": fails / sims,
        "by_check": {k: v / sims for k, v in by.items()},
    }


def events_for_holdout(
    tau_ratio: float, power: float = 0.8, candidates=(3, 4, 6, 8, 12, 16, 24, 32), sims: int = 60, **kw
) -> dict:
    """Smallest bursts-per-half in `candidates` at which `holdout_power` reaches `power`."""
    tried = []
    for n in candidates:
        r = holdout_power(n, tau_ratio=tau_ratio, sims=sims, **kw)
        tried.append(r)
        if r["power"] >= power:
            return {"per_half": n, "total_events": 2 * n, "tried": tried}
    return {"per_half": None, "total_events": None, "tried": tried}
