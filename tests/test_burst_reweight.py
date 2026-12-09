import numpy as np
import pytest

stim = pytest.importorskip("stim")
pymatching = pytest.importorskip("pymatching")

from breakwater_qec.burst_decode import BurstAwareDecoder, compare  # noqa: E402
from breakwater_qec.burst_reweight import BurstModel  # noqa: E402
from breakwater_qec.open_model.decoders import firing_probabilities  # noqa: E402
from breakwater_qec.stim_burst import Burst, add_burst  # noqa: E402


def _surface(basis="x", d=3, rounds=6):
    return stim.Circuit.generated(
        f"surface_code:rotated_memory_{basis}",
        distance=d,
        rounds=rounds,
        after_clifford_depolarization=1e-3,
        before_measure_flip_probability=1e-3,
        after_reset_flip_probability=1e-3,
    )


BURSTS = [
    Burst(x=2, y=2, onset=2, length=2.5, tau=6, p_depol=0.1),
    Burst(x=4, y=1, onset=-3, length=1.5, tau=4, p_phase=0.15),
    Burst(x=1, y=4, onset=1, length=3.0, tau=10, p_meas=0.08, duration=3),
    Burst(
        x=3,
        y=3,
        onset=0,
        length=2.0,
        tau=8,
        p_depol=0.2,
        p_phase=0.1,
        p_meas=0.05,
        protected=frozenset({0, 3, 7, 12}),
    ),
    # two timescales: fast relaxation, slow phase errors
    Burst(x=2, y=3, onset=1, length=2.0, tau=1.5, tau_phase=12, p_depol=0.3, p_phase=0.1),
    # a hot spot spreading to a wide footprint
    Burst(x=3, y=2, onset=0, length=0.5, length_final=4.0, spread_tau=2.0, tau=10, p_depol=0.1, p_meas=0.03),
]


@pytest.mark.parametrize("basis", ["x", "z"])
def test_quiet_model_is_exact(basis):
    c = _surface(basis)
    m = BurstModel(c)
    assert np.allclose(
        m.detector_probabilities(None),
        firing_probabilities(c.detector_error_model(), c.num_detectors),
        rtol=1e-9,
    )
    det = c.compile_detector_sampler(seed=1).sample(3000)
    ref = pymatching.Matching.from_detector_error_model(c.detector_error_model(decompose_errors=True))
    assert (m.matching(None).decode_batch(det) == ref.decode_batch(det)).all()


@pytest.mark.parametrize("i", range(len(BURSTS)))
def test_reweighting_matches_full_rebuild(i):
    c = _surface()
    b = BURSTS[i]
    m = BurstModel(c)
    noisy = add_burst(c, b)
    q_full = firing_probabilities(noisy.detector_error_model(), c.num_detectors)
    assert np.allclose(m.detector_probabilities(b), q_full, rtol=1e-6, atol=1e-9)
    det = noisy.compile_detector_sampler(seed=2).sample(3000)
    full = pymatching.Matching.from_detector_error_model(
        noisy.detector_error_model(decompose_errors=True, ignore_decomposition_failures=True)
    )
    agree = (m.matching(b).decode_batch(det) == full.decode_batch(det)).all(1).mean()
    assert agree > 0.995


def test_decoder_methods_agree():
    c = _surface(rounds=8)
    tpl = Burst(x=0, y=0, length=2.0, tau=6, p_depol=0.08, p_phase=0.08)
    bursts = [
        Burst(**{**tpl.__dict__, "x": 2.0, "y": 2.0, "onset": 2.0}),
        Burst(**{**tpl.__dict__, "x": 4.0, "y": 3.0, "onset": -1.0}),
    ]
    a = compare(
        c, tpl, bursts, 600, decoder=BurstAwareDecoder(c, tpl, calibration_shots=2000, method="reweight")
    )
    b = compare(
        c, tpl, bursts, 600, decoder=BurstAwareDecoder(c, tpl, calibration_shots=2000, method="rebuild")
    )
    assert a["per_burst"] == b["per_burst"] and a["quiet"] == b["quiet"]
