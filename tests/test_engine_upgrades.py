"""Correlated matching, the twirled relaxation channel, product-measurement readout and per-shot impacts."""

import numpy as np
import pytest

stim = pytest.importorskip("stim")
pymatching = pytest.importorskip("pymatching")

from breakwater_qec.burst_reweight import BurstModel, graphlike  # noqa: E402
from breakwater_qec.impacts import ImpactDistribution, sample_impacts  # noqa: E402
from breakwater_qec.open_model.decoders import firing_probabilities  # noqa: E402
from breakwater_qec.stim_burst import (  # noqa: E402
    Burst,
    add_burst,
    independent_paulis,
    mpp_products,
    pauli_eigenvalues,
    pauli_from_eigenvalues,
    relax_pauli,
)


def _circuit(d=3, rounds=6):
    return stim.Circuit.generated(
        "surface_code:rotated_memory_x",
        distance=d,
        rounds=rounds,
        after_clifford_depolarization=1e-3,
        before_measure_flip_probability=1e-3,
    )


def test_quiet_correlated_matching_equals_pymatching_on_stims_model():
    c = _circuit(5, 8)
    m = BurstModel(c)
    ref = pymatching.Matching.from_detector_error_model(
        c.detector_error_model(decompose_errors=True), enable_correlations=True
    )
    det = c.compile_detector_sampler(seed=1).sample(3000)
    a = ref.decode_batch(det, enable_correlations=True)
    b = m.matching(None, correlated=True).decode_batch(det)
    assert np.array_equal(a, b)


def test_exported_model_has_the_burst_firing_probabilities():
    c = _circuit()
    b = Burst(x=2, y=2, onset=1, length=2, tau=4, p_depol=0.2, p_phase=0.03, p_meas=0.04)
    m = BurstModel(c)
    q_ref = firing_probabilities(
        add_burst(c, b).detector_error_model(decompose_errors=True, ignore_decomposition_failures=True),
        c.num_detectors,
    )
    q = firing_probabilities(m.detector_error_model(b, graphlike_only=False), c.num_detectors)
    assert np.abs(q - q_ref).max() < 1e-6
    obs_ref = (
        add_burst(c, b).compile_detector_sampler(seed=4).sample(40000, separate_observables=True)[1].mean()
    )
    obs = m.detector_error_model(b, graphlike_only=False).compile_sampler(seed=5).sample(40000)[1].mean()
    assert obs == pytest.approx(obs_ref, abs=0.012)


def test_correlated_burst_aware_decoder_runs():
    import breakwater_qec as bw

    c = _circuit()
    dec = bw.BurstAwareMatching(
        c, burst=Burst(x=0, y=0, length=2, tau=3, p_depol=0.1), correlated=True, calibration_shots=500
    )
    det = c.compile_detector_sampler(seed=3).sample(200)
    assert dec.decode_batch(det).shape == (200, c.num_observables)
    assert bw.burst_matching(c, correlated=True).decode_batch(det).shape == (200, c.num_observables)


def test_graphlike_drops_only_hyperedges():
    dem = stim.DetectorErrorModel("error(0.1) D0 D1\nerror(0.2) D0 D1 D2\nerror(0.05) D0 ^ D1 D2")
    out, dropped = graphlike(dem)
    assert dropped == pytest.approx(0.2)
    assert sum(1 for i in out if i.type == "error") == 2


def test_twirled_amplitude_damping_channel():
    px, py, pz = relax_pauli(0.3, "twirled_amplitude_damping")
    assert px == py == pytest.approx(0.075)
    assert pz == pytest.approx((1 - np.sqrt(0.7)) / 2 - 0.075)
    lam = pauli_eigenvalues(px, py, pz)
    assert np.allclose(pauli_from_eigenvalues(*lam), (px, py, pz))
    qx, qy, qz = independent_paulis(*lam)
    assert np.allclose(
        ((1 - 2 * qy) * (1 - 2 * qz), (1 - 2 * qx) * (1 - 2 * qz), (1 - 2 * qx) * (1 - 2 * qy)), lam
    )


@pytest.mark.parametrize("model", ["depolarizing", "twirled_amplitude_damping"])
def test_reweighting_matches_rebuild_for_both_relax_models(model):
    c = _circuit(5, 6)
    b = Burst(x=4, y=4, onset=2, length=2, tau=5, p_depol=0.3, p_phase=0.02, relax_model=model)
    ref = add_burst(c, b).detector_error_model(decompose_errors=True, ignore_decomposition_failures=True)
    assert (
        np.abs(BurstModel(c).detector_probabilities(b) - firing_probabilities(ref, c.num_detectors)).max()
        < 1e-7
    )


def test_default_channel_unchanged():
    c = _circuit()
    b = Burst(x=2, y=2, onset=1, length=2, tau=4, p_depol=0.2)
    assert "DEPOLARIZE1" in str(add_burst(c, b)) and "PAULI_CHANNEL_1" not in str(add_burst(c, b))


def test_product_measurement_readout_flips():
    prods = mpp_products(stim.Circuit("MPP X0*X1 Z1*Z2 !Z0")[0].targets_copy())
    assert [len(p) for p in prods] == [2, 2, 1]
    m = stim.Circuit(
        """
        QUBIT_COORDS(0,0) 0
        QUBIT_COORDS(1,0) 1
        QUBIT_COORDS(2,0) 2
        R 0 1 2
        TICK
        MPP Z0*Z1 Z1*Z2
        DETECTOR(0,0,0) rec[-2]
        DETECTOR(0,0,0) rec[-1]
        """
    )
    b = Burst(x=0, y=0, onset=0, length=5, tau=100, p_meas=0.2)
    rates = add_burst(m, b).compile_detector_sampler(seed=1).sample(100_000).mean(0)
    s = [0.2 * np.exp(-q / 5) for q in range(3)]
    x = lambda a, c: a + c - 2 * a * c  # noqa: E731
    assert rates == pytest.approx([x(s[0], s[1]), x(s[1], s[2])], abs=0.006)
    with pytest.raises(ValueError):
        BurstModel(m).location_probabilities(b)


def test_per_shot_sampler_matches_add_burst_for_one_impact():
    c = _circuit(5, 6)
    b = Burst(x=4, y=4, onset=2, length=2, tau=5, p_depol=0.2, p_phase=0.03, p_meas=0.05, tau_phase=9)
    N = 40_000
    bt = sample_impacts(c, b, N, ImpactDistribution(positions=[[4, 4]], onset=2), seed=5)
    det = add_burst(c, b).compile_detector_sampler(seed=6).sample(N)
    a, r = bt.detectors.mean(0), det.mean(0)
    z = (a - r) / np.sqrt((a * (1 - a) + r * (1 - r)) / N + 1e-12)
    assert np.abs(z).max() < 4.5
    assert abs(z.mean()) < 0.5


@pytest.mark.parametrize("model", ["depolarizing", "twirled_amplitude_damping"])
def test_per_shot_sampler_applies_the_cutoff_like_add_burst(model):
    """Every burst probability here is below `cutoff`, so add_burst adds nothing and neither may the sampler."""
    c = stim.Circuit.generated("surface_code:rotated_memory_x", distance=3, rounds=4)
    b = Burst(
        x=2,
        y=2,
        onset=1,
        length=2,
        tau=4,
        p_depol=0.05,
        p_phase=0.03,
        p_meas=0.04,
        cutoff=0.1,
        relax_model=model,
    )
    assert add_burst(c, b).detector_error_model().num_errors == 0
    bt = sample_impacts(c, b, 2000, ImpactDistribution(positions=[[2, 2]], onset=1), seed=3)
    assert not bt.detectors.any()


def test_per_shot_impacts_differ_and_respect_the_rate():
    c = _circuit()
    b = Burst(x=0, y=0, length=2, tau=4, p_depol=0.1)
    bt = sample_impacts(
        c,
        b,
        5000,
        ImpactDistribution(onset=(0, 6), scale=("lognormal", 0.0, 0.3), rate_per_round=0.05),
        seed=1,
    )
    assert len(np.unique(bt.impacts["x"])) == 5000
    rounds = 7  # round_plan counts the final measurement round too
    assert bt.impacts["hit"].mean() == pytest.approx(1 - np.exp(-0.05 * rounds), abs=0.03)
    assert bt.detectors.shape == (5000, c.num_detectors)
