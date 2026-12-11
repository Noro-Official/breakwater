import math

import pytest

from breakwater_qec import burst_presets as bp


def test_catalogue_ships_and_is_consistent():
    c = bp.catalogue("willow_repetition_2024")
    assert c["format"] == "breakwater.burst_catalogue/1"
    s = c["summary"]
    assert s["bursts"] == len(c["events"]) == 10
    assert s["by_basis"] == {
        b: sum(e["experiment"].startswith(b + "/") for e in c["events"]) for b in ("X", "Z")
    }
    lo, hi = s["rate_per_round_ci95"]
    assert lo < s["rate_per_round"] < hi
    assert s["rate_per_round"] == pytest.approx(10 / c["data"]["rounds"])
    assert lo * 2e10 < 6 < hi * 2e10  # the published count lies inside the interval
    a, b = s["decay_us_calibrated_ci95"]
    assert 400 <= a < s["decay_us_calibrated"] < b <= 700  # inside the supplement's range
    assert c["holdout"]["verdict"] == "consistent"
    for e in c["events"]:
        assert e["decay_us"] == pytest.approx(e["decay_rounds"] * 1.1, abs=0.1)
        assert e["peak_z"] > c["method"]["threshold"]["used"]
        assert "\\" not in e["experiment"]


def test_preset_matches_catalogue():
    c = bp.catalogue("willow_repetition_2024")
    p = bp.PRESETS["willow_repetition_2024_fit"]
    assert p.decay_time_s * 1e6 == pytest.approx(c["summary"]["decay_us_calibrated"], abs=1)
    assert p.rate_per_s == pytest.approx(c["summary"]["rate_per_s"], rel=1e-3)
    b = bp.to_burst(p, cycle_time_s=1.1e-6, mm_per_unit=1.0, pitch_mm=1.0, p_depol=0.2)
    assert b.tau == pytest.approx(517 / 1.1, rel=1e-3)
    assert b.length == pytest.approx(math.sqrt(35 / math.pi))
    with pytest.raises(ValueError, match="no strength"):
        bp.to_burst(p, cycle_time_s=1.1e-6, mm_per_unit=1.0, pitch_mm=1.0)


def test_unknown_catalogue():
    with pytest.raises(KeyError):
        bp.catalogue("nope")
