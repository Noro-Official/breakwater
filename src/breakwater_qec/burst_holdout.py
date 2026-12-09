"""Holdout test for a fitted burst model: fit on some experiments, predict the rest.

A burst model is only worth using as a digital twin if what it learned from one part of a dataset predicts
another part. `split` assigns whole experiments (never shots of one experiment) to a fit half and a test
half, stratified by circuit so both halves see the same mix of codes and distances. `predict` turns the
fit half into a prediction written down before the test half is looked at. `evaluate` scores it:

- count: the number of bursts in the test half against the gamma-Poisson predictive interval, which
  includes the uncertainty of the fitted rate as well as Poisson noise;
- decay time: the pooled decay time of each half, compared by a permutation test over events;
- footprint: the median number of detectors affected, compared the same way;
- per-event spread: the share of test events whose decay time falls inside the fit half's central 95%.

Both halves go through the same estimator, so its bias (which `burst_fit.calibrate` corrects) cancels in
the comparisons. With few events the test has little power: a "consistent" verdict means the data did not
contradict the model, and the report says how many events each check rests on.
"""

from __future__ import annotations

import hashlib
import math
from collections import defaultdict
from collections.abc import Iterable

import numpy as np

from .burst_fit import BurstEvent, pooled_tau

LEVEL = 0.95
MIN_EVENTS = 3  # per half, for the decay-time, footprint and spread comparisons


def split(names: list[str], groups: list[str] | None = None, seed: int = 0) -> tuple[list[int], list[int]]:
    """Indices of the fit and test experiments. Within each group (e.g. circuit file name) experiments are
    ordered by a seeded hash of their name and alternated, so the split is fixed by the seed and does not
    depend on folder order. A group with one experiment goes to the fit half."""
    groups = groups if groups is not None else [""] * len(names)
    if len(groups) != len(names):
        raise ValueError("names and groups differ in length")
    by: dict[str, list[int]] = defaultdict(list)
    for i, g in enumerate(groups):
        by[g].append(i)
    fit, test = [], []
    for g in sorted(by):
        order = sorted(by[g], key=lambda i: hashlib.sha256(f"{seed}:{names[i]}".encode()).hexdigest())
        fit += order[0::2]
        test += order[1::2]
    return sorted(fit), sorted(test)


def _boot(evs: list[BurstEvent], stat, n_boot: int, rng) -> np.ndarray:
    out = []
    for _ in range(n_boot):
        v = stat([evs[i] for i in rng.integers(0, len(evs), len(evs))])
        if v is not None and math.isfinite(v):
            out.append(v)
    return np.asarray(out, float)


def _median_affected(evs):
    v = [e.affected for e in evs if e.affected is not None]
    return float(np.median(v)) if v else None


def _prediction_range(vals: list[float], level: float = LEVEL) -> dict | None:
    """Distribution-free prediction range from order statistics: [x_(j), x_(n+1-j)] holds a new value with
    probability (n + 1 - 2j) / (n + 1). j is the largest index keeping that at or above `level`, or 1 (the
    sample range) when n is too small to reach it; `coverage` is the exact probability either way."""
    n = len(vals)
    if n < MIN_EVENTS:
        return None
    x = sorted(vals)
    j = max(1, int(math.floor((n + 1) * (1 - level) / 2)))
    return {
        "lo": float(x[j - 1]),
        "hi": float(x[n - j]),
        "j": j,
        "n": n,
        "coverage": (n + 1 - 2 * j) / (n + 1),
    }


def predict(fit_events: list[BurstEvent], fit_rounds: float, n_boot: int = 1000, seed: int = 0) -> dict:
    """What the fit half predicts for new data of the same kind."""
    if fit_rounds <= 0:
        raise ValueError("fit_rounds must be positive")
    rng = np.random.default_rng(seed)
    taus = [e.tau_rounds for e in fit_events if e.tau_rounds is not None]
    p = {
        "events": len(fit_events),
        "rounds": float(fit_rounds),
        "rate_per_round": len(fit_events) / fit_rounds,
        # Jeffreys posterior for the rate: Gamma(shape = k + 1/2, rate = rounds)
        "rate_shape": len(fit_events) + 0.5,
        "tau_pooled_rounds": pooled_tau(fit_events) if fit_events else None,
        "affected_median": _median_affected(fit_events),
        "tau_event_range": _prediction_range(taus),
    }
    if len(fit_events) >= MIN_EVENTS:
        for key, stat in (("tau_pooled_rounds", pooled_tau), ("affected_median", _median_affected)):
            b = _boot(fit_events, stat, n_boot, rng)
            if len(b):
                p[key + "_ci95"] = [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]
    return p


def count_interval(pred: dict, test_rounds: float, level: float = LEVEL) -> tuple[int, int]:
    """Central predictive interval for the number of bursts in `test_rounds` (negative binomial)."""
    from scipy.stats import nbinom

    r, q = pred["rate_shape"], pred["rounds"] / (pred["rounds"] + test_rounds)
    a = (1 - level) / 2
    return int(nbinom.ppf(a, r, q)), int(nbinom.ppf(1 - a, r, q))


def count_p_value(pred: dict, test_rounds: float, observed: int) -> float:
    """Two-sided predictive p-value of the observed count (twice the smaller tail, capped at 1)."""
    from scipy.stats import nbinom

    r, q = pred["rate_shape"], pred["rounds"] / (pred["rounds"] + test_rounds)
    lo = nbinom.cdf(observed, r, q)
    hi = nbinom.sf(observed - 1, r, q)
    return float(min(1.0, 2 * min(lo, hi)))


def _testable(fit_events, test_events) -> bool:
    return len(fit_events) >= MIN_EVENTS and len(test_events) >= MIN_EVENTS


def _compare(fit_events, test_events, stat, n_perm, rng, alpha) -> dict:
    """Permutation test of |stat(test) - stat(fit)|: exact under the hypothesis that both halves come from the
    same burst physics, at any number of events. Every split is enumerated when there are at most n_perm of
    them. With very few events the smallest attainable p-value can exceed alpha: then the check runs but
    cannot fail, and `min_p` shows it."""
    if not _testable(fit_events, test_events):
        return {
            "status": "not testable",
            "reason": f"needs at least {MIN_EVENTS} events in each half",
            "fit_events": len(fit_events),
            "test_events": len(test_events),
        }
    a, b = stat(fit_events), stat(test_events)
    if a is None or b is None or not (math.isfinite(a) and math.isfinite(b)):
        return {"status": "not testable", "reason": "the statistic could not be computed"}
    pool, k = list(fit_events) + list(test_events), len(test_events)
    obs = abs(b - a)
    total = math.comb(len(pool), k)
    splits: Iterable
    if total <= n_perm:
        from itertools import combinations

        splits = combinations(range(len(pool)), k)
    else:
        splits = (rng.choice(len(pool), k, replace=False) for _ in range(n_perm))
    ge = n = 0
    for idx in splits:
        sel = set(int(i) for i in idx)
        t = stat([pool[i] for i in sel])
        f = stat([pool[i] for i in range(len(pool)) if i not in sel])
        if t is None or f is None:
            continue
        n += 1
        ge += abs(t - f) >= obs - 1e-12
    exact = total <= n_perm
    p = ge / n if exact else (ge + 1) / (n + 1)
    min_p = 1 / total if exact else 1 / (n + 1)
    return {
        "fit": a,
        "test": b,
        "p_value": float(p),
        "min_p": float(min_p),
        "permutations": n,
        "exact": exact,
        "fit_events": len(fit_events),
        "test_events": len(test_events),
        "status": "consistent" if p >= alpha else "inconsistent",
    }


def evaluate(
    pred: dict,
    test_events: list[BurstEvent],
    test_rounds: float,
    fit_events: list[BurstEvent],
    n_boot: int = 2000,
    seed: int = 1,
) -> dict:
    """Score the prediction on the test half. The verdict uses a Bonferroni level over the checks that
    could be run, so running more checks does not make a false "inconsistent" likelier."""
    rng = np.random.default_rng(seed)
    lo, hi = count_interval(pred, test_rounds)
    pv = count_p_value(pred, test_rounds, len(test_events))
    checks: dict[str, dict] = {
        "count": {
            "expected": pred["rate_per_round"] * test_rounds,
            "observed": len(test_events),
            "interval95": [lo, hi],
            "p_value": pv,
        }
    }
    rng_ = pred.get("tau_event_range")
    taus = [e.tau_rounds for e in test_events if e.tau_rounds is not None]
    pair = _testable(fit_events, test_events)
    alpha = (1 - LEVEL) / (1 + 2 * pair + bool(rng_ and len(taus) >= MIN_EVENTS))
    checks["tau_pooled"] = _compare(fit_events, test_events, pooled_tau, n_boot, rng, alpha)
    checks["affected_median"] = _compare(fit_events, test_events, _median_affected, n_boot, rng, alpha)
    if rng_ and len(taus) >= MIN_EVENTS:
        # The range's coverage is Beta(n + 1 - 2j, 2j) for exchangeable data, so the number of test events
        # inside it is beta-binomial: exact, and it allows for all test events sharing one range.
        from scipy.stats import betabinom

        inside = sum(rng_["lo"] <= t <= rng_["hi"] for t in taus)
        bb = betabinom(len(taus), rng_["n"] + 1 - 2 * rng_["j"], 2 * rng_["j"])
        checks["tau_event_spread"] = {
            "inside": inside,
            "of": len(taus),
            "expected_share": rng_["coverage"],
            "p_value": float(min(1.0, 2 * min(bb.cdf(inside), bb.sf(inside - 1)))),
        }
    else:
        checks["tau_event_spread"] = {"status": "not testable", "reason": "too few events"}
    run = [k for k, c in checks.items() if c.get("status") != "not testable"]
    assert abs(alpha - (1 - LEVEL) / len(run)) < 1e-12
    failed = []
    for k in run:
        c = checks[k]
        if "p_value" in c:
            c["status"] = "consistent" if c["p_value"] >= alpha else "inconsistent"
        if c["status"] == "inconsistent":
            failed.append(k)
    verdict = (
        "not testable"
        if checks["count"]["observed"] == 0 and pred["events"] == 0
        else "inconsistent"
        if failed
        else "consistent"
    )
    return {
        "verdict": verdict,
        "failed": failed,
        "alpha_per_check": alpha,
        "checks_run": run,
        "checks": checks,
        "note": (
            "'consistent' means the held-out data did not contradict the model at this power; "
            "it is not a validation of the model's physics."
        ),
    }


def to_markdown(pred: dict, res: dict, cycle_time_us: float | None = None) -> str:
    us = cycle_time_us
    c = res["checks"]

    def t(x):
        if x is None:
            return "–"
        return f"{x:.0f} rounds" + (f" ({x * us:.0f} us)" if us else "")

    lines = [
        "## Holdout prediction",
        "",
        f"Fitted on {pred['events']} bursts in {pred['rounds']:.3g} rounds; tested on the other experiments. "
        f"Verdict: **{res['verdict']}** (each check at level {res['alpha_per_check']:.3g}).",
        "",
        "| check | predicted from fit half | held-out half | result |",
        "|---|---|---|---|",
        f"| bursts | {c['count']['expected']:.1f} (95%: {c['count']['interval95'][0]} to "
        f"{c['count']['interval95'][1]}) | {c['count']['observed']} | {c['count']['status']} "
        f"(p = {c['count']['p_value']:.2f}) |",
    ]
    for key, label, fmt in (
        ("tau_pooled", "pooled decay time", t),
        ("affected_median", "detectors affected (median)", lambda x: "–" if x is None else f"{x:.0f}"),
    ):
        ck = c[key]
        if ck.get("status") == "not testable":
            lines.append(f"| {label} | {fmt(ck.get('fit'))} | – | not testable ({ck['reason']}) |")
        else:
            weak = " (too few events for this check to fail)" if ck["min_p"] > res["alpha_per_check"] else ""
            lines.append(
                f"| {label} | {fmt(ck['fit'])} | {fmt(ck['test'])} | {ck['status']} "
                f"(permutation p = {ck['p_value']:.2f}){weak} |"
            )
    s = c["tau_event_spread"]
    cov = (pred.get("tau_event_range") or {}).get("coverage")
    lines.append(
        "| test events inside the fit half's decay range | "
        + ("–" if cov is None else f"{cov:.0%}")
        + " | "
        + ("–" if s.get("status") == "not testable" and "of" not in s else f"{s['inside']} of {s['of']}")
        + f" | {s['status']}"
        + (f" (p = {s['p_value']:.2f})" if "p_value" in s else "")
        + " |"
    )
    lines += ["", res["note"], ""]
    return "\n".join(lines)
