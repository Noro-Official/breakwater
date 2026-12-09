import pytest

stim = pytest.importorskip("stim")
pytest.importorskip("pymatching")

from breakwater_qec.burst_decode import BurstAwareDecoder, candidate_grid, compare  # noqa: E402
from breakwater_qec.stim_burst import Burst  # noqa: E402


def _c():
    return stim.Circuit.generated(
        "surface_code:rotated_memory_x",
        distance=3,
        rounds=12,
        after_clifford_depolarization=1e-3,
        before_measure_flip_probability=1e-3,
    )


def test_grid_covers_chip_and_early_onsets():
    tpl = Burst(x=0, y=0, length=2.0, tau=5)
    g = candidate_grid(_c(), tpl)
    assert min(c.onset for c in g) < 0 and max(c.onset for c in g) <= 12
    xs = {c.x for c in g}
    assert min(xs) <= 1 and max(xs) >= 5


def test_burst_aware_decoding_helps_and_is_quiet_safe():
    c = _c()
    tpl = Burst(x=0, y=0, length=2.0, tau=6, p_depol=0.08, p_phase=0.08)
    dec = BurstAwareDecoder(c, tpl, calibration_shots=4000)
    bursts = [
        Burst(**{**tpl.__dict__, "x": float(x), "y": float(y), "onset": float(t)})
        for x, y, t in ((2, 2, 2), (4, 3, 5), (1, 4, -2), (3, 1, 7))
    ]
    r = compare(c, tpl, bursts, shots=800, decoder=dec)
    assert r["mean"]["E"] < r["mean"]["D0"]
    assert r["quiet"]["E"] <= r["quiet"]["D0"] + 0.005
    assert 0 < r["gap_closed"] <= 1.2


def test_matcher_cache_is_bounded():
    import stim

    from breakwater_qec.burst_decode import BurstAwareDecoder
    from breakwater_qec.stim_burst import Burst

    c = stim.Circuit.generated(
        "surface_code:rotated_memory_z",
        distance=3,
        rounds=6,
        after_clifford_depolarization=0.002,
        before_measure_flip_probability=0.002,
    )
    dec = BurstAwareDecoder(
        c, Burst(x=2, y=2, onset=0, length=1.5, tau=3, p_depol=0.1), calibration_shots=500, cache_size=2
    )
    for k in range(min(5, len(dec.candidates))):
        dec.matcher(k)
    assert len(dec._matchers) <= 2
