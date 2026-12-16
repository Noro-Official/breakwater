"""The twirled relaxation channel and readout flips on Pauli-product measurements."""

import numpy as np
import pytest

stim = pytest.importorskip("stim")
pymatching = pytest.importorskip("pymatching")

from breakwater_qec.burst_reweight import BurstModel  # noqa: E402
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
