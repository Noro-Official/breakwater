import numpy as np

from breakwater_qec.burst_fit import BurstEvent
from breakwater_qec.burst_holdout import count_interval, evaluate, predict, split, to_markdown


def _events(n, tau, affected=30, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        t = np.arange(600)
        curve = 40 * np.exp(-t / tau) + rng.normal(0, 0.5, len(t))
        tt = float(tau * rng.uniform(0.85, 1.15))
        out.append(
            BurstEvent(
                start=0,
                end=1,
                peak_z=10.0,
                tau_rounds=tt,
                affected=int(affected + rng.integers(-3, 4)),
                curve=curve.tolist(),
            )
        )
    return out


def test_split_is_stratified_and_seeded():
    names = [f"e{i}" for i in range(10)]
    groups = ["d3"] * 6 + ["d5"] * 4
    f, t = split(names, groups, seed=3)
    assert sorted(f + t) == list(range(10)) and not set(f) & set(t)
    assert sum(i < 6 for i in f) == 3 and sum(i >= 6 for i in f) == 2
    assert split(names, groups, seed=3) == (f, t) and split(names, groups, seed=4) != (f, t)


def test_same_physics_is_consistent():
    fit, test = _events(12, 60, seed=1), _events(12, 60, seed=2)
    p = predict(fit, 1e9)
    lo, hi = count_interval(p, 1e9)
    assert lo <= 12 <= hi
    r = evaluate(p, test, 1e9, fit)
    assert r["verdict"] == "consistent", r["failed"]
    assert "Holdout prediction" in to_markdown(p, r, cycle_time_us=1.1)


def test_wrong_decay_time_and_rate_are_caught():
    fit = _events(12, 60, seed=1)
    p = predict(fit, 1e9)
    r = evaluate(p, _events(12, 200, seed=2), 1e9, fit)
    assert "tau_pooled" in r["failed"]
    r = evaluate(p, _events(60, 60, seed=3), 1e9, fit)
    assert "count" in r["failed"]


def test_few_events_are_not_testable():
    fit = _events(1, 60)
    p = predict(fit, 1e9)
    r = evaluate(p, _events(1, 60, seed=5), 1e9, fit)
    assert r["checks"]["tau_pooled"]["status"] == "not testable"
    assert r["checks_run"] == ["count"]
