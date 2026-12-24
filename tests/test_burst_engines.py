"""Burst-aware decoding beyond matching (color and qLDPC codes) and from an error model alone."""

import sys
from pathlib import Path

import numpy as np
import pytest

stim = pytest.importorskip("stim")
pymatching = pytest.importorskip("pymatching")

import breakwater_qec as bw  # noqa: E402
from breakwater_qec import engines  # noqa: E402
from breakwater_qec.dem_burst import DemBurstModel  # noqa: E402
from breakwater_qec.stim_burst import Burst, add_burst  # noqa: E402

NOISE = dict(after_clifford_depolarization=1e-3, before_measure_flip_probability=1e-3)


def surface(d=5, rounds=10):
    return stim.Circuit.generated("surface_code:rotated_memory_x", distance=d, rounds=rounds, **NOISE)


def color(d=5, rounds=8):
    return stim.Circuit.generated("color_code:memory_xyz", distance=d, rounds=rounds, **NOISE)


def bb(rounds=3, p=5e-4):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks" / "baselines"))
    try:
        from bb_code import memory_z
    finally:
        sys.path.pop(0)
    return memory_z(rounds, p)


def sample(c, shots, seed=1):
    return c.compile_detector_sampler(seed=seed).sample(shots, separate_observables=True)


def rate(dec, det, obs):
    return float((np.asarray(dec.decode_batch(det)) != obs).any(1).mean())


def as_dict(dem):
    H, L, p = engines.error_matrices(dem)
    H, L = H.tocsc(), L.tocsc()
    return {
        (
            tuple(sorted(H.indices[H.indptr[j] : H.indptr[j + 1]].tolist())),
            tuple(sorted(L.indices[L.indptr[j] : L.indptr[j + 1]].tolist())),
        ): p[j]
        for j in range(len(p))
    }


@pytest.mark.parametrize("circuit", [surface(3, 5), color(3, 5)], ids=["surface", "color"])
def test_hyperedge_model_equals_the_rebuilt_error_model(circuit):
    b = Burst(x=3, y=2, onset=1, length=2, tau=4, p_depol=0.05, p_phase=0.02, p_meas=0.03)
    fast = as_dict(bw.drop_in.burst_model(circuit).hyperedge_model(b))
    full = as_dict(add_burst(circuit, b).detector_error_model())
    assert set(full) <= set(fast)
    for k, p in full.items():
        assert fast[k] == pytest.approx(p, rel=1e-3, abs=1e-6)


def test_error_matrices_merge_repeats_and_cancel_separators():
    H, L, p = engines.error_matrices(
        stim.DetectorErrorModel("error(0.1) D0 D1\nerror(0.2) D0 D1\nerror(0.3) D0 ^ D0 D2 L0")
    )
    assert p.tolist() == pytest.approx([0.26, 0.3])
    assert H.toarray().tolist() == [[1, 0], [1, 0], [0, 1]] and L.toarray().tolist() == [[0, 1]]


@pytest.mark.parametrize("name,shots", [("bposd", 3000), ("tesseract", 300)])
def test_color_code_bursts_decode_better_when_known(name, shots):
    pytest.importorskip({"bposd": "ldpc", "tesseract": "tesseract_decoder"}[name])
    c, b = color(), Burst(x=3, y=2, onset=1, length=2, tau=6, p_depol=0.05)
    det, obs = sample(bw.add_bursts(c, burst=b), shots)
    blind = rate(bw.burst_decoder(c, decoder=name), det, obs)
    told = rate(bw.burst_decoder(c, decoder=name, burst=b), det, obs)
    assert told < blind
    qdet, qobs = sample(c, shots, seed=2)
    assert rate(bw.burst_decoder(c, decoder=name), qdet, qobs) < 0.01  # matching gives about 0.04 here


def test_burst_aware_bposd_on_a_color_code_without_a_trigger():
    pytest.importorskip("ldpc")
    c, b = color(), Burst(x=3, y=2, onset=1, length=2, tau=6, p_depol=0.05)
    dec = bw.BurstAwareDecoder(c, decoder="bposd", burst=b, calibration_shots=4000, quiet_switch_rate=0.02)
    det, obs = sample(bw.add_bursts(c, burst=b), 3000)
    assert rate(dec, det, obs) < 0.8 * rate(dec.quiet, det, obs)
    switched = np.mean([x is not None for x in dec.locate(det)])
    assert switched > 0.2  # against at most 0.02 on burst-free shots


def test_qldpc_code_is_refused_by_matching_and_decoded_by_bposd():
    pytest.importorskip("ldpc")
    c = bb()
    assert c.num_observables == 12
    with pytest.raises(bw.UnmatchableModelError):
        bw.burst_matching(c)
    det, obs = sample(c, 300)
    assert det.any() and rate(bw.burst_decoder(c, decoder="bposd"), det, obs) < 0.01


def test_custom_decoders_sinter_style_and_factory():
    c = surface(3, 5)
    det, obs = sample(c, 200)

    def factory(dem):
        assert isinstance(dem, stim.DetectorErrorModel)

        class Zero:
            def decode_batch(self, shots):
                return np.zeros((len(shots), dem.num_observables), bool)

        return Zero()

    assert not bw.burst_decoder(c, decoder=factory).decode_batch(det).any()

    class SinterStyle:
        def compile_decoder_for_dem(self, *, dem):
            class C:
                def decode_shots_bit_packed(self, *, bit_packed_detection_event_data):
                    return np.ones((len(bit_packed_detection_event_data), 1), np.uint8)

            return C()

    assert bw.burst_decoder(c, decoder=SinterStyle()).decode_batch(det).all()
    with pytest.raises(TypeError, match="decode_batch"):
        bw.burst_decoder(c, decoder=lambda dem: object())
    with pytest.raises(ValueError, match="unknown decoder"):
        bw.burst_decoder(c, decoder="nope")
    with pytest.raises(TypeError, match="BurstAwareDecoder"):
        bw.BurstAwareMatching(c, burst=Burst(x=0, y=0, p_depol=0.1), decoder="bposd")


def test_correlated_matching_is_the_default_and_beats_plain_under_a_burst():
    c = surface(5, 12)
    b = Burst(x=3, y=3, onset=0, length=2.5, tau=8, p_depol=0.08)
    det, obs = sample(bw.add_bursts(c, burst=b), 20_000)
    m = bw.burst_matching(c, burst=b)
    assert isinstance(m, pymatching.Matching)
    corr, plain = rate(m, det, obs), rate(bw.burst_matching(c, burst=b, correlated=False), det, obs)
    aware = rate(bw.BurstAwareMatching(c, burst=b, quiet_switch_rate=0.02), det, obs)
    blind = rate(bw.burst_matching(c), det, obs)
    assert corr < 0.85 * plain
    assert aware < 0.85 * blind  # the burst-blind baseline is correlated too


def test_error_model_input_is_close_to_the_circuit():
    c = surface(5, 15)
    dem = c.detector_error_model(decompose_errors=True)
    exact, approx = bw.drop_in.burst_model(c), bw.drop_in.burst_model(dem)
    assert isinstance(approx, DemBurstModel)
    assert np.allclose(exact.detector_probabilities(None), approx.detector_probabilities(None), atol=1e-9)
    for b in (
        Burst(x=3, y=3, onset=2, length=2.5, tau=10, p_depol=0.05),
        Burst(x=5, y=5, onset=0, length=4, tau=20, p_phase=0.05, p_meas=0.03),
    ):
        excess = [
            (m.detector_probabilities(b) - m.detector_probabilities(None)).sum() for m in (exact, approx)
        ]
        assert excess[1] == pytest.approx(excess[0], rel=0.2)
    det, obs = sample(bw.add_bursts(c, burst=b), 10_000)
    blind = rate(bw.burst_matching(dem), det, obs)
    assert rate(bw.burst_matching(dem, burst=b), det, obs) < 0.9 * blind
    assert rate(bw.BurstAwareMatching(dem, burst=b, quiet_switch_rate=0.02), det, obs) < 0.95 * blind


def test_add_bursts_to_an_error_model():
    dem = surface(3, 6).detector_error_model(decompose_errors=True)
    b = Burst(x=3, y=3, onset=2, length=2, tau=4, p_depol=0.05)
    noisy = bw.add_bursts(dem, burst=b)
    assert noisy.get_detector_coordinates() == dem.get_detector_coordinates()
    before, after = as_dict(dem), as_dict(noisy)
    assert set(before) == set(after) and sum(after.values()) > 2 * sum(before.values())
    assert all(after[k] >= before[k] - 1e-12 for k in before)
    with pytest.raises(ValueError, match="mm_per_unit"):
        bw.add_bursts(dem, preset="sycamore_2022")
    assert bw.add_bursts(dem, preset="sycamore_2022", mm_per_unit=0.7).num_errors == noisy.num_errors
    with pytest.raises(ValueError, match="one burst"):
        bw.add_bursts(dem, burst=[b, b])


def test_error_model_needs_detector_coordinates():
    with pytest.raises(ValueError, match="D1"):
        DemBurstModel(stim.DetectorErrorModel("error(0.1) D0 D1\ndetector(1, 2, 0) D0"))
