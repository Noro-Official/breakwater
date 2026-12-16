import math

import numpy as np
import pytest

stim = pytest.importorskip("stim")
pytest.importorskip("pymatching")

from breakwater_qec.stim_burst import Burst, add_burst, failure_rates  # noqa: E402


def _surface(basis="z", d=5, rounds=20):
    return stim.Circuit.generated(
        f"surface_code:rotated_memory_{basis}",
        distance=d,
        rounds=rounds,
        after_clifford_depolarization=1e-3,
        before_measure_flip_probability=1e-3,
        after_reset_flip_probability=1e-3,
    )


def test_far_or_inactive_burst_changes_nothing():
    c = _surface()
    far = add_burst(c, Burst(x=1e4, y=1e4, p_depol=0.3))
    assert far.flattened() == c.flattened()
    late = add_burst(c, Burst(x=5, y=5, onset=1000, p_depol=0.3))
    assert late.flattened() == c.flattened()


def test_burst_raises_detection_near_impact_and_after_onset():
    c = _surface(rounds=30)
    b = Burst(x=5, y=5, onset=10, length=1.5, tau=8, p_depol=0.2)
    det = add_burst(c, b).compile_detector_sampler(seed=1).sample(4000)
    coords = c.get_detector_coordinates()
    near_before = [i for i, (x, y, t) in coords.items() if math.hypot(x - 5, y - 5) < 2 and t < 9]
    near_after = [i for i, (x, y, t) in coords.items() if math.hypot(x - 5, y - 5) < 2 and 11 <= t < 15]
    far_after = [i for i, (x, y, t) in coords.items() if math.hypot(x - 5, y - 5) > 4 and 11 <= t < 15]
    assert det[:, near_after].mean() > 3 * det[:, near_before].mean()
    assert det[:, near_after].mean() > 2 * det[:, far_after].mean()


def test_protection_and_phase_errors():
    c = _surface(rounds=10)
    b = Burst(x=5, y=5, onset=2, length=3.0, tau=10, p_depol=0.15)
    r = failure_rates(c, b, 3000)
    allq = frozenset(c.get_final_qubit_coordinates())
    rp = failure_rates(c, Burst(**{**b.__dict__, "protected": allq}), 3000)
    assert r["D0"] > rp["D0"] > r["quiet"] * 0.5
    assert r["F"] <= r["D0"] + 0.01  # knowing the burst does not hurt
    # phase errors flip X-basis memory, not Z-basis memory, and protection does not reduce them
    ph = Burst(x=5, y=5, onset=2, length=3.0, tau=10, p_phase=0.15, protected=allq)
    assert add_burst(_surface("z", rounds=10), ph).detector_error_model(
        decompose_errors=True
    ) != c.detector_error_model(decompose_errors=True)
    rz, rx = (
        failure_rates(_surface("z", rounds=10), ph, 3000),
        failure_rates(_surface("x", rounds=10), ph, 3000),
    )
    assert rx["D0"] > 3 * rz["D0"]


def test_measurement_flips_and_shift():
    c = _surface(rounds=10)
    b = Burst(x=5, y=5, onset=3, p_meas=0.2)
    n = add_burst(c, b)
    assert "X_ERROR" in str(n) and n.num_detectors == c.num_detectors
    assert b.shifted(10).onset == -7
    s = add_burst(c, b.shifted(2)).compile_detector_sampler(seed=2).sample(2000).mean()
    s0 = c.compile_detector_sampler(seed=2).sample(2000).mean()
    assert s > s0


def test_ticks_per_round_mode():
    c = stim.Circuit("""
        QUBIT_COORDS(0, 0) 0
        QUBIT_COORDS(1, 0) 1
        R 0 1
        TICK
        CX 0 1
        TICK
        M 1
        DETECTOR(1, 0, 0) rec[-1]
        TICK
        CX 0 1
        TICK
        M 1
        DETECTOR(1, 0, 1) rec[-1] rec[-2]
    """)
    n = add_burst(c, Burst(x=0, y=0, onset=1, tau=100, p_depol=0.2), ticks_per_round=2)
    assert np.isclose(n.detector_error_model().num_errors > 0, True)


def test_two_timescales_and_spreading():
    b = Burst(x=0, y=0, onset=0, length=1.0, length_final=5.0, spread_tau=3.0, tau=2.0, tau_phase=20.0)
    assert b.length_at(0) == 1.0 and abs(b.length_at(100) - 5.0) < 1e-9
    far_early, far_late = b.strength((4, 0), 0.1), b.strength((4, 0), 6)
    assert far_late > 0 and far_early < far_late * 2  # spreading reaches far qubits later
    assert b.strength((0, 0), 10, "phase") > 50 * b.strength((0, 0), 10)  # slow phase, fast relaxation
    c = _surface(rounds=12)
    n = add_burst(c, Burst(x=5, y=5, onset=1, length=2.0, tau=1.0, tau_phase=20.0, p_depol=0.3, p_phase=0.1))
    late = str(n).split("SHIFT_COORDS")[10]
    assert "Z_ERROR" in late and "DEPOLARIZE1(0.0" not in late.replace("DEPOLARIZE1(0.001)", "")


def test_overlapping_bursts_compose_exactly():
    from breakwater_qec.stim_burst import depol_compose, xor_compose

    assert abs(xor_compose(0.3, 0.3) - 0.42) < 1e-12  # two Z flips cancel
    # two depolarising channels: contraction factors multiply
    assert abs((1 - 4 * depol_compose(0.3, 0.2) / 3) - (1 - 0.4) * (1 - 0.8 / 3)) < 1e-12
    assert depol_compose(0.75, 0.3) == 0.75  # fully depolarising stays so
    c = stim.Circuit("QUBIT_COORDS(0, 0) 0\nRX 0\nSHIFT_COORDS(0, 0, 1)\nMX 0\nDETECTOR(0, 0, 0) rec[-1]")
    one = Burst(x=0, y=0, onset=0, tau=1e9, length=1e9, p_phase=0.3)
    det = add_burst(c, [one, one]).detector_error_model()
    p = [i.args_copy()[0] for i in det.flattened() if i.type == "error"][0]
    assert abs(p - 0.42) < 1e-6


def test_parameters_are_validated():
    for kw in (
        {"p_depol": 0.8},
        {"p_phase": -0.1},
        {"p_meas": 0.6},
        {"length": 0},
        {"tau": -1},
        {"tau_phase": 0},
        {"length_final": -2},
        {"protection_factor": 1.5},
        {"x": float("nan")},
        {"duration": 0},
        {"spread_tau": 0},
    ):
        with pytest.raises(ValueError):
            Burst(**{"x": 0, "y": 0, **kw})


def test_unsupported_circuits_are_refused_not_silently_mishandled():
    c = stim.Circuit("QUBIT_COORDS(0, 0) 0\nR 0 1\nCX 0 1\nM 0 1\nDETECTOR(0, 0, 0) rec[-1]")
    with pytest.raises(ValueError, match="without QUBIT_COORDS"):
        add_burst(c, Burst(x=0, y=0, p_depol=0.1))
    assert add_burst(c, Burst(x=0, y=0, p_depol=0.1), allow_missing_coords=True).num_detectors == 1
    m = stim.Circuit(
        "QUBIT_COORDS(0, 0) 0\nQUBIT_COORDS(1, 0) 1\nR 0 1\nMPP X0*X1\nDETECTOR(0, 0, 0) rec[-1]"
    )
    # add_burst flips product-measurement readouts (one MPP per product); the reweighting model refuses them
    assert "MPP(0.1" in str(add_burst(m, Burst(x=0, y=0, p_meas=0.1)))
    from breakwater_qec.burst_reweight import BurstModel

    mz = stim.Circuit(
        "QUBIT_COORDS(0, 0) 0\nQUBIT_COORDS(1, 0) 1\nR 0 1\nMPP Z0*Z1\nDETECTOR(0, 0, 0) rec[-1]"
    )
    with pytest.raises(ValueError, match="MPP"):
        BurstModel(mz).location_probabilities(Burst(x=0, y=0, p_meas=0.1))
    add_burst(m, Burst(x=0, y=0, p_depol=0.1))  # no readout flips: allowed


def _first_firing_round(circuit, burst, shots=400):
    from breakwater_qec.burst_fit import DetectorGrid

    g = DetectorGrid.from_circuit(circuit)
    det = add_burst(circuit, burst).compile_detector_sampler(seed=1).sample(shots)
    fired = det.any(0)
    rounds = [r for r in range(g.rounds) if any(fired[d] for d in g.index[r] if d >= 0)]
    return min(rounds) if rounds else None


@pytest.mark.parametrize("name", ["surface_code:rotated_memory_x", "repetition_code:memory"])
@pytest.mark.parametrize("onset", [0, 3, 7])
def test_burst_first_shows_in_its_onset_round(name, onset):
    """A burst with onset r first fires round r's detectors (DetectorGrid numbering), in a REPEAT circuit
    with SHIFT_COORDS and in its flat form (Google's archive circuits are flat). Round 0 included: its noise
    must come after the initial resets, which would otherwise erase it."""
    ideal = stim.Circuit.generated(name, distance=3, rounds=12)
    if name.startswith("repetition"):
        ideal = stim.Circuit("\n".join(f"QUBIT_COORDS({q}, 0) {q}" for q in range(ideal.num_qubits))) + ideal
    xy = [c[:2] for c in ideal.get_final_qubit_coordinates().values()]
    cx = sum(p[0] for p in xy) / len(xy)
    cy = sum(p[1] for p in xy) / len(xy) if len(xy[0]) > 1 else 0.0
    b = Burst(x=cx, y=cy, onset=onset, length=2.0, tau=3.0, p_depol=0.3)
    flat = ideal.flattened()
    assert "SHIFT_COORDS" not in str(flat) and "REPEAT" not in str(flat)
    assert _first_firing_round(ideal, b) == onset
    assert _first_firing_round(flat, b) == onset


def test_circuit_without_any_time_refuses_late_bursts():
    c = stim.Circuit(
        "QUBIT_COORDS(0, 0) 0\nQUBIT_COORDS(1, 0) 1\nR 0 1\nTICK\nCX 0 1\nTICK\nM 0 1\n"
        "DETECTOR rec[-1]\nDETECTOR rec[-2]"
    )
    with pytest.raises(ValueError, match="count rounds"):
        add_burst(c, Burst(x=0, y=0, onset=3, length=1.0, tau=2.0, p_depol=0.1))
    add_burst(c, Burst(x=0, y=0, onset=0, length=1.0, tau=2.0, p_depol=0.1))
    add_burst(c, Burst(x=0, y=0, onset=3, length=1.0, tau=2.0, p_depol=0.1), ticks_per_round=1)
