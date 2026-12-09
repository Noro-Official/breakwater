import math

import numpy as np
import pytest

from breakwater_qec.burst_reliability import (
    Chip,
    Count,
    Fraction,
    evaluate,
    max_burst_failure,
    max_burst_rate,
    max_duration,
    to_markdown,
)


def test_matches_direct_simulation():
    chip = Chip(
        cycle_time_s=1e-6, burst_rate_per_s=0.2, burst_failure=0.3, background_per_round=1e-7, flagged=0.25
    )
    T = 10.0
    rng = np.random.default_rng(0)
    runs = 200000
    k = rng.poisson(0.2 * T, runs)
    silent = rng.binomial(k, 0.3 * 0.75)
    bg = rng.binomial(int(T / 1e-6), 1e-7, runs)
    p_sim = float(((silent == 0) & (bg == 0)).mean())
    r = evaluate(chip, T)
    assert r["p_success"]["point"] == pytest.approx(p_sim, abs=4 / math.sqrt(runs))
    assert r["expected_silent_burst_failures"]["point"] == pytest.approx(0.2 * T * 0.3 * 0.75)
    assert r["expected_flagged_burst_failures"]["point"] == pytest.approx(0.2 * T * 0.3 * 0.25)


def test_budgets_invert_success():
    chip = Chip(1e-6, 0.1, 0.4, 1e-9)
    T, target = 60.0, 0.9
    lam = max_burst_rate(chip, T, target)
    q = max_burst_failure(chip, T, target)
    import dataclasses

    assert evaluate(dataclasses.replace(chip, burst_rate_per_s=lam), T)["p_success"][
        "point"
    ] == pytest.approx(target)
    assert evaluate(dataclasses.replace(chip, burst_failure=q), T)["p_success"]["point"] == pytest.approx(
        target
    )
    assert evaluate(chip, max_duration(chip, target))["p_success"]["point"] == pytest.approx(target)
    assert max_burst_rate(Chip(1e-6, 0.1, 0.4, 1e-3), T, target) == 0.0


def test_uncertainty_widens_with_fewer_counts():
    few = Chip(1e-6, Count(6, 60), Fraction(3, 10))
    many = Chip(1e-6, Count(600, 6000), Fraction(300, 1000))
    a, b = evaluate(few, 10.0)["p_success"], evaluate(many, 10.0)["p_success"]
    assert (a["hi"] - a["lo"]) > 3 * (b["hi"] - b["lo"])
    assert a["lo"] <= a["point"] <= a["hi"]


def test_count_interval_covers():
    rng = np.random.default_rng(1)
    hits = 0
    for s in range(300):
        k = rng.poisson(5.0)
        r = evaluate(Chip(1e-6, Count(int(k), 1.0), 1.0), 1.0, draws=4000, seed=s)["expected_bursts"]
        hits += r["lo"] <= 5.0 <= r["hi"]
    assert hits / 300 > 0.9


def test_bad_inputs_rejected_and_table():
    with pytest.raises(ValueError):
        Chip(1e-6, Fraction(1, 2), 0.1)
    with pytest.raises(ValueError):
        Chip(1e-6, 0.1, 1.5)
    with pytest.raises(ValueError):
        Chip(0, 0.1, 0.1)
    chips = {"shallow": Chip(1.1e-6, 0.1, 0.5, 1e-9), "typed": Chip(1.1e-6, 0.1, 0.22, 1e-9)}
    md = to_markdown({k: evaluate(c, 3600) for k, c in chips.items()}, target=0.99, chips=chips)
    assert "P(success)" in md and "typed" in md and "longest run" in md


def test_retries_match_simulation_and_reach_the_task():
    import breakwater_qec as bw
    from breakwater_qec.burst_reliability import Chip, evaluate

    chip = Chip(1e-6, 0.5, 0.6, 0.0, flagged=0.5, restart_overhead_s=0.4)
    r = evaluate(chip, 3.0)
    rng = np.random.default_rng(0)
    g, times, atts = 0.5 * 0.6 * 0.5, [], []
    for _ in range(40000):
        t = a = 0
        while True:
            a += 1
            w = rng.exponential(1 / g)
            if w >= 3.0:
                t += 3.0
                break
            t += w + 0.4
        times.append(t)
        atts.append(a)
    assert r["expected_attempts"]["point"] == pytest.approx(np.mean(atts), rel=0.02)
    assert r["expected_wall_time_s"]["point"] == pytest.approx(np.mean(times), rel=0.02)
    none = evaluate(Chip(1e-6, 0.5, 0.6), 3.0)
    assert none["expected_attempts"]["point"] == 1 and none["expected_wall_time_s"]["point"] == pytest.approx(
        3.0
    )
    t = bw.reliability(
        rate=0.01, cycle_time_us=1.0, duration="1h", designs={"a": 0.3}, flagged=0.8, restart_overhead="10s"
    )
    row = t.rows[0]
    assert row["expected_attempts"] > 1 and row["wall_time_s"] > 3600 and 0 < row["correct_per_hour"] < 1
