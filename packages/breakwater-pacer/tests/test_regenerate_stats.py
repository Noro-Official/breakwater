"""The regeneration statistics, checked without the simulator."""

import math

import pytest
from breakwater_pacer.regenerate import TaskComparison, binomial_two_sided_p, chi2_sf, compare


def test_binomial_two_sided_matches_known_values():
    assert binomial_two_sided_p(5, 10) == pytest.approx(1.0)
    assert binomial_two_sided_p(0, 10) == pytest.approx(2 / 1024)
    assert binomial_two_sided_p(2, 10) == pytest.approx(2 * (1 + 10 + 45) / 1024)
    assert binomial_two_sided_p(0, 0) == 1.0


@pytest.mark.parametrize(
    "x, df, expected",
    [
        (3.841458820694124, 1, 0.05),
        (18.307038053275146, 10, 0.05),
        (2.0, 2, math.exp(-1.0)),
        (40.0, 30, 0.10477),
    ],
)
def test_chi2_survival_matches_tables(x, df, expected):
    assert chi2_sf(x, df) == pytest.approx(expected, rel=1e-3)


def _t(old, new):
    return TaskComparison("c", 0, "X", 1024, old, new, False)


def test_matching_counts_pass_and_shifted_counts_fail():
    same = [_t(k, k + d) for k, d in [(10, 1), (20, -2), (5, 0), (12, 3), (8, -1)]]
    assert compare(same, 0.001)["statistics_pass"]
    shifted = [_t(k, 2 * k) for k in (10, 20, 5, 12, 8)]
    assert not compare(shifted, 0.001)["statistics_pass"]


def test_dispersion_catches_disagreements_that_cancel_in_the_pool():
    tasks = [_t(40, 0), _t(0, 40)] * 3
    r = compare(tasks, 0.001)
    assert r["pooled_p"] == pytest.approx(1.0) and r["dispersion_p"] < 1e-10 and not r["statistics_pass"]
