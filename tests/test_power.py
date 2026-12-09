import numpy as np
import pytest

from breakwater_qec.burst_fit import rate_interval
from breakwater_qec.power import (
    exposure_for_rate,
    exposure_to_see,
    holdout_power,
    ratio_power,
    shots_for_ratio,
)


def test_shots_for_ratio_delivers_its_power():
    pa, pb = 0.02, 0.01
    n = shots_for_ratio(pa, pb, power=0.8)
    assert ratio_power(pa, pb, n)["power"] == pytest.approx(0.8, abs=0.01)
    rng = np.random.default_rng(0)
    rej, sims = 0, 4000
    for _ in range(sims):
        a, b = rng.binomial(n, pa), rng.binomial(n, pb)
        se = np.sqrt((1 - a / n) / a + (1 - b / n) / b)
        rej += abs(np.log((a / n) / (b / n))) / se > 1.96
    assert rej / sims == pytest.approx(0.8, abs=0.04)


def test_rate_precision_and_exposure():
    r = exposure_for_rate(1e-10, 0.25)
    lo, hi = rate_interval(r["events"], 1.0)
    assert (hi - lo) / 2 <= 0.25 * r["events"]
    lo, hi = rate_interval(r["events"] - 1, 1.0)
    assert (hi - lo) / 2 > 0.25 * (r["events"] - 1)
    assert r["exposure"] == pytest.approx(r["events"] / 1e-10)
    t = exposure_to_see(2.0, 6, 0.9)
    k = np.random.default_rng(1).poisson(2.0 * t, 100000)
    assert (k >= 6).mean() == pytest.approx(0.9, abs=0.01)


def test_holdout_power_null_and_alternative():
    null = holdout_power(6, sims=30, n_perm=200)
    assert null["power"] <= 0.1
    alt = holdout_power(8, tau_ratio=2.0, sims=20, n_perm=200)
    assert alt["power"] >= 0.8
