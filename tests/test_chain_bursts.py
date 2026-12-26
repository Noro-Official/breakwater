"""Repetition codes straight from Stim, bursts on the checks only, and labelled shots for other decoders."""

import json

import numpy as np
import pytest

stim = pytest.importorskip("stim")
pytest.importorskip("pymatching")

import breakwater_qec as bw  # noqa: E402
from breakwater_qec.impacts import ImpactDistribution, sample_impacts  # noqa: E402
from breakwater_qec.stim_burst import check_qubits  # noqa: E402


def rep(d=5, rounds=12, p=2e-3):
    return stim.Circuit.generated(
        "repetition_code:memory",
        distance=d,
        rounds=rounds,
        after_clifford_depolarization=p,
        before_measure_flip_probability=p,
    )


BURST = bw.Burst(x=3, y=0, onset=0, length=0.4, tau=1000, p_meas=0.3)


def only_checks(b):
    return bw.Burst(**{**b.__dict__, "checks_only": True})


def test_a_generated_repetition_code_needs_no_coordinates():
    a = bw.add_bursts(rep(), burst=BURST)
    assert a == bw.add_bursts(bw.with_line_coords(rep()), burst=BURST)
    assert bw.BurstAwareMatching(rep(), burst=BURST).num_detectors == rep().num_detectors


def test_a_circuit_that_is_not_plainly_a_chain_is_refused():
    far = stim.Circuit("R 0 1 2\nCX 0 2\nMR 2\nDETECTOR(2, 0) rec[-1]\nM 0 1")
    with pytest.raises(ValueError, match="no QUBIT_COORDS"):
        bw.add_bursts(far, burst=BURST)


def test_checks_are_told_from_data_qubits():
    assert check_qubits(rep(5)) == {1, 3, 5, 7}
    c = stim.Circuit.generated("surface_code:rotated_memory_x", distance=3, rounds=2)
    assert len(check_qubits(c)) == 8


def test_checks_only_leaves_the_final_data_readout_alone():
    c = rep()
    wide = bw.Burst(**{**BURST.__dict__, "length": 50.0})
    both, checks = (str(bw.add_bursts(c, burst=b)) for b in (wide, only_checks(wide)))
    last = lambda text: text[text.rindex("MR") :]  # noqa: E731
    assert last(both).count("X_ERROR") > last(checks).count("X_ERROR") == 1  # the background's own line
    assert both[: both.rindex("MR")] == checks[: checks.rindex("MR")]


@pytest.mark.parametrize(
    "burst", [BURST, only_checks(BURST), only_checks(bw.Burst(x=4, y=0, length=3, tau=9, p_meas=0.2))]
)
def test_every_burst_model_agrees(burst):
    """The circuit with the burst written in, the reweighted model and the per-shot sampler have the same rates."""
    c = bw.drop_in.load(rep())
    n = 60_000
    written = bw.add_bursts(c, burst=burst).compile_detector_sampler(seed=1).sample(n).mean(0)
    model = bw.drop_in.burst_model(c).detector_probabilities(burst)
    where = ImpactDistribution(positions=[(burst.x, burst.y)])
    shots = sample_impacts(c, burst, shots=n, seed=2, distribution=where).detectors.mean(0)
    assert np.abs(written - model).max() < 0.011
    assert np.abs(shots - model).max() < 0.011


def test_a_long_check_burst_is_found_and_decoded():
    c = rep(5, 150, 4e-3)
    b = only_checks(bw.Burst(**{**BURST.__dict__, "p_meas": 0.4}))
    det, obs = (
        bw.add_bursts(c, burst=b).compile_detector_sampler(seed=3).sample(4000, separate_observables=True)
    )
    dec = bw.BurstAwareMatching(c, burst=b)
    ours = (dec.decode_batch(det) != obs).any(1).mean()
    blind = (bw.burst_matching(c).decode_batch(det) != obs).any(1).mean()
    assert ours < 0.6 * blind
    assert np.mean([x is not None and round(x.x) == 3 for x in dec.locate(det)]) > 0.95


def test_saved_shots_read_back_with_numpy_alone(tmp_path):
    c, b = rep(), only_checks(BURST)
    batch = sample_impacts(c, b, shots=50, seed=1, distribution=ImpactDistribution(rate_per_round=0.05))
    path = batch.save(
        tmp_path / "x", circuit=c, burst=b, predictions={"zero": 0 * batch.observables}, cycle_time_us=1.1
    )
    d = np.load(path, allow_pickle=False)
    assert (d["detectors"] == batch.detectors).all() and (d["hit"] == batch.impacts["hit"]).all()
    assert stim.Circuit(str(d["circuit"])) == c
    burst = json.loads(str(d["burst"]))
    assert burst["tau"] == 1000 and burst["checks_only"] and burst["duration"] == float("inf")
    assert json.loads(str(d["notes"])) == {"cycle_time_us": 1.1}
    with pytest.raises(ValueError, match="shape"):
        batch.save(tmp_path / "y", predictions={"bad": np.zeros(3)})
