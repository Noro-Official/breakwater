import math

import pytest

from breakwater_qec import burst_presets as bp


def test_every_preset_is_sourced_and_named():
    for name, p in bp.PRESETS.items():
        assert (
            p.name == name
            and p.sources
            and all(s.url.startswith(("https://arxiv.org/abs/", "https://doi.org/")) for s in p.sources)
        )
        assert p.rate_per_s or p.rate_per_cm2_s


def test_sycamore_conversion():
    b = bp.to_burst("sycamore_2022", cycle_time_s=1e-6, mm_per_unit=1.0, x=3, y=4, onset=-5)
    assert b.tau == pytest.approx(25_000)
    assert b.length == pytest.approx(math.sqrt(26 / math.pi))
    gamma = math.exp(-1 / 15) - math.exp(-1)
    assert b.p_depol == pytest.approx(min(0.5, gamma / 2))
    assert (b.x, b.y, b.onset) == (3, 4, -5)


def test_presets_without_strength_or_pitch_ask_for_it():
    with pytest.raises(ValueError, match="pitch_mm"):
        bp.to_burst("willow_repetition_2024", cycle_time_s=1e-6, mm_per_unit=1.0)
    with pytest.raises(ValueError, match="no strength"):
        bp.to_burst("willow_repetition_2024", cycle_time_s=1e-6, mm_per_unit=1.0, pitch_mm=1.0)
    b = bp.to_burst("willow_repetition_2024", cycle_time_s=1e-6, mm_per_unit=1.0, pitch_mm=1.0, p_depol=0.1)
    assert b.tau == pytest.approx(369) and b.p_depol == 0.1
    with pytest.raises(ValueError, match="idle_time_s"):
        bp.to_burst("gap_engineered_phase_2025", cycle_time_s=1e-6, mm_per_unit=1.15)
    with pytest.raises(ValueError, match="rate-only"):
        bp.to_burst("mit_ll_cosmic_2025", cycle_time_s=1e-6, mm_per_unit=1.0)


def test_phase_conversion_and_suppression():
    b = bp.to_burst("gap_engineered_phase_2025", cycle_time_s=1e-6, mm_per_unit=1.15, idle_time_s=50e-9)
    assert b.p_phase == pytest.approx(math.sin(math.pi * 2e6 * 50e-9) ** 2)
    assert b.p_depol == 0.0
    e = bp.to_burst(
        "gap_engineered_phase_2025",
        cycle_time_s=1e-6,
        mm_per_unit=1.15,
        idle_time_s=50e-9,
        phase_suppression=0.15,
    )
    assert e.p_phase == pytest.approx(0.15 * b.p_phase)


def test_rates_and_fit_round_trip():
    assert bp.bursts_per_round("sycamore_2022", 1e-6) == pytest.approx(1e-7)
    assert bp.bursts_per_round("hefei_muon_2025", 1e-6, chip_area_cm2=2.0) == pytest.approx(
        0.4 / 60 * 2 * 1e-6
    )
    with pytest.raises(ValueError):
        bp.bursts_per_round("hefei_muon_2025", 1e-6)
    s = {
        "events": 6,
        "rounds": 2e10,
        "tau_pooled_rounds": 335.0,
        "length_units": {"median": 4.0},
        "affected_detectors": {"median": 28},
    }
    p = bp.from_fit(s, name="fit", cycle_time_s=1.1e-6, mm_per_unit=0.5)
    assert p.decay_time_s == pytest.approx(335 * 1.1e-6) and p.footprint_mm == pytest.approx(2.0)
    assert p.rate_per_s == pytest.approx(6 / (2e10 * 1.1e-6))
    b = bp.to_burst(p, cycle_time_s=1.1e-6, mm_per_unit=0.5, p_depol=0.2)
    assert b.tau == pytest.approx(335) and b.length == pytest.approx(4.0)


def test_presets_drive_a_real_circuit():
    stim = pytest.importorskip("stim")
    pytest.importorskip("pymatching")
    from breakwater_qec.stim_burst import failure_rates

    c = stim.Circuit.generated(
        "surface_code:rotated_memory_x", distance=3, rounds=10, after_clifford_depolarization=1e-3
    )
    b = bp.to_burst(
        "gap_engineered_phase_2025",
        cycle_time_s=1e-6,
        mm_per_unit=0.575,
        x=2,
        y=2,
        onset=1,
        idle_time_s=50e-9,
    )
    r = failure_rates(c, b, 1000)
    assert r["D0"] > r["quiet"]


def test_table_lists_every_preset():
    t = bp.table()
    assert all(f"`{n}`" in t for n in bp.PRESETS)
