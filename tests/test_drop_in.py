import math

import numpy as np
import pytest

stim = pytest.importorskip("stim")
pymatching = pytest.importorskip("pymatching")

import breakwater_qec as bw  # noqa: E402
from breakwater_qec import drop_in  # noqa: E402
from breakwater_qec.burst_decode import BurstAwareDecoder  # noqa: E402
from breakwater_qec.stim_burst import (  # noqa: E402
    Burst,
    add_burst,
    for_search,  # noqa: E402
)

WILLOW = dict(preset="willow_repetition_2024_fit", p_depol=0.05, cycle_time_s=1.1e-6)


def _surface(d=3, rounds=9):
    return stim.Circuit.generated(
        "surface_code:rotated_memory_x",
        distance=d,
        rounds=rounds,
        after_clifford_depolarization=1e-3,
        before_measure_flip_probability=1e-3,
    )


def test_exported_at_top_level():
    for n in ("add_bursts", "burst_matching", "BurstAwareMatching", "preset_burst", "with_line_coords"):
        assert n in bw.__all__ and getattr(bw, n) is getattr(drop_in, n)


def test_geometry_read_from_circuit():
    c = _surface(5)
    assert drop_in.neighbour_spacing(c) == pytest.approx(math.sqrt(2))
    assert drop_in.centre(c) == (5.0, 5.0)


def test_preset_burst_units():
    c = _surface(5)
    b = bw.preset_burst(c, "sycamore_2022", onset=2, cycle_time_s=1e-6)
    # 26 qubits at the preset's 1 mm pitch: disc radius sqrt(26 / pi) mm; one pitch is sqrt(2) units here.
    assert b.length == pytest.approx(math.sqrt(26 / math.pi) * math.sqrt(2))
    assert b.tau == pytest.approx(25e-3 / 1e-6)
    assert (b.x, b.y, b.onset) == (5.0, 5.0, 2.0)
    assert b.p_depol > 0.1  # T1 15 us -> 1 us: a strong burst, from the preset alone
    assert bw.preset_burst(c, "sycamore_2022", mm_per_unit=1.0).length == pytest.approx(
        math.sqrt(26 / math.pi)
    )


def test_add_bursts_is_add_burst_of_the_preset_and_leaves_input_alone():
    c = _surface()
    before = str(c)
    noisy = bw.add_bursts(c, at=(2, 2), onset=3, **WILLOW)
    assert str(c) == before
    ref = add_burst(c, bw.preset_burst(c, at=(2, 2), onset=3, **WILLOW))
    assert noisy == ref
    assert noisy != c


def test_add_bursts_several_points_and_explicit_burst():
    c = _surface()
    two = bw.add_bursts(c, at=[(0, 0), (6, 6)], onset=[1, 4], **WILLOW)
    ref = add_burst(
        c,
        [bw.preset_burst(c, at=(0, 0), onset=1, **WILLOW), bw.preset_burst(c, at=(6, 6), onset=4, **WILLOW)],
    )
    assert two == ref
    b = Burst(x=2, y=2, onset=1, length=2, tau=5, p_depol=0.05)
    assert bw.add_bursts(c, burst=b) == add_burst(c, b)
    assert bw.add_bursts(c, burst=b, onset=3) == add_burst(c, Burst(**{**b.__dict__, "onset": 3.0}))


def test_helpful_errors():
    c = _surface()
    with pytest.raises(ValueError, match="p_depol=0.1"):
        bw.add_bursts(c, preset="willow_repetition_2024_fit")
    with pytest.raises(KeyError, match="sycamore_2022"):
        bw.add_bursts(c, preset="nope")
    with pytest.raises(TypeError):
        bw.add_bursts(c)
    with pytest.raises(TypeError):
        bw.add_bursts(c, burst=Burst(x=0, y=0, p_depol=0.1), p_depol=0.2)
    bare = stim.Circuit("\n".join(x for x in str(c).splitlines() if not x.startswith("QUBIT_COORDS")))
    with pytest.raises(ValueError, match="with_line_coords"):
        bw.add_bursts(bare, **WILLOW)


def test_repetition_code_with_line_coords():
    rep = stim.Circuit.generated(
        "repetition_code:memory", distance=7, rounds=10, after_clifford_depolarization=1e-3
    )
    c = bw.with_line_coords(rep)
    assert drop_in.neighbour_spacing(c) == 1.0
    assert c.num_detectors == rep.num_detectors
    noisy = bw.add_bursts(c, onset=2, **WILLOW)
    assert noisy.num_detectors == rep.num_detectors
    with pytest.raises(ValueError):
        bw.with_line_coords(c)


def _failures(m, det, obs):
    return float((np.asarray(m.decode_batch(det)) != obs).any(1).mean())


def test_burst_matching_is_a_pymatching_matcher():
    c = _surface(5, 10)
    quiet = bw.burst_matching(c)
    assert isinstance(quiet, pymatching.Matching)
    det, obs = c.compile_detector_sampler(seed=3).sample(2000, separate_observables=True)
    ref = pymatching.Matching.from_detector_error_model(c.detector_error_model(decompose_errors=True))
    assert np.array_equal(quiet.decode_batch(det), ref.decode_batch(det))


def test_burst_matching_matches_the_rebuilt_model():
    c = _surface(5, 10)
    kw = dict(at=(2, 2), onset=2, **{**WILLOW, "p_depol": 0.1})
    noisy = bw.add_bursts(c, **kw)
    det, obs = noisy.compile_detector_sampler(seed=4).sample(4000, separate_observables=True)
    trig = bw.burst_matching(c, **kw)
    full = pymatching.Matching.from_detector_error_model(
        noisy.detector_error_model(decompose_errors=True, ignore_decomposition_failures=True)
    )
    quiet = bw.burst_matching(c)
    t, f, q = (_failures(m, det, obs) for m in (trig, full, quiet))
    assert t < q  # knowing the burst helps
    assert abs(t - f) < 0.25 * f + 0.005  # and reweighting gets what rebuilding gets
    with pytest.raises(ValueError, match="one burst"):
        bw.burst_matching(c, at=[(0, 0), (4, 4)], **WILLOW)


def test_burst_aware_matching_is_decoder_e_behind_pymatching_interface():
    c = _surface(3, 9)
    dm = bw.BurstAwareMatching(c, seed=1, quiet_switch_rate=0.02, confirm=False, **WILLOW)
    ref = BurstAwareDecoder(c, for_search(bw.preset_burst(c, **WILLOW)), seed=1, correlated=True)
    noisy = bw.add_bursts(c, at=(2, 2), onset=3, **WILLOW)
    det, obs = noisy.compile_detector_sampler(seed=5).sample(500, separate_observables=True)
    out = dm.decode_batch(det)
    assert out.dtype == np.uint8 and out.shape == (500, 1)
    assert np.array_equal(out, ref.decode_batch(det.astype(np.uint8)))
    assert np.array_equal(dm.decode(det[7]), out[7])
    packed = dm.decode_batch(
        np.packbits(det, axis=1, bitorder="little"), bit_packed_shots=True, bit_packed_predictions=True
    )
    assert np.array_equal(np.unpackbits(packed, axis=1, bitorder="little")[:, :1], out)
    assert len(dm.locate(det)) == 500 and dm.last_choice is not None
    assert isinstance(dm.quiet, pymatching.Matching)
