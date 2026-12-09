"""Memory circuits generated from placed layouts (needs Stim)."""

import numpy as np
import pytest

stim = pytest.importorskip("stim")

import breakwater_qec as bw  # noqa: E402
from breakwater_qec.hal_rise.circuits import memory_circuit  # noqa: E402
from breakwater_qec.hal_rise.layout import surface_code  # noqa: E402
from breakwater_qec.stim_burst import Burst, add_burst  # noqa: E402


@pytest.mark.parametrize("basis", ["Z", "X"])
def test_noiseless_circuit_is_silent_and_deterministic(basis):
    c = memory_circuit(surface_code(3), rounds=5, basis=basis, p=0.0)
    det, obs = c.compile_detector_sampler(seed=0).sample(200, separate_observables=True)
    assert not det.any() and not obs.any()
    noisy = memory_circuit(surface_code(3), rounds=5, basis=basis, p=1e-3)
    dem = noisy.detector_error_model(decompose_errors=True)  # raises if a detector or observable is random
    assert dem.num_detectors == noisy.num_detectors and noisy.num_observables == 1
    assert noisy.num_qubits == 9 + 8


@pytest.mark.parametrize("d", [3, 5])
def test_distance_is_kept_by_the_schedule(d):
    c = memory_circuit(surface_code(d), rounds=d, basis="Z", p=1e-3)
    dist = len(c.shortest_graphlike_error())
    # a generic CNOT order can let hook errors shorten the distance; record it, and require at least half
    assert dist >= (d + 1) // 2
    print(f"surface d={d}: circuit distance {dist}")


def test_logical_error_rate_falls_with_distance():
    import pymatching

    rates = []
    for d in (3, 5):
        c = memory_circuit(surface_code(d), rounds=d, basis="Z", p=2e-3)
        m = pymatching.Matching.from_detector_error_model(c.detector_error_model(decompose_errors=True))
        det, obs = c.compile_detector_sampler(seed=1).sample(20000, separate_observables=True)
        rates.append(float((m.decode_batch(det) != obs).any(1).mean()))
    assert rates[1] < rates[0]


def test_bursts_land_in_their_round_on_generated_circuits():
    from breakwater_qec.burst_fit import DetectorGrid

    c = memory_circuit(surface_code(3), rounds=10, basis="X", p=0.0)
    g = DetectorGrid.from_circuit(c)
    det = (
        add_burst(c, Burst(x=3, y=3, onset=4, length=2.0, tau=3.0, p_depol=0.3))
        .compile_detector_sampler(seed=1)
        .sample(400)
    )
    fired = det.any(0)
    first = min(r for r in range(g.rounds) if any(fired[k] for k in g.index[r] if k >= 0))
    assert first == 4


def test_device_with_memory_circuit_runs_burst_failure_and_round_trips():
    d = bw.Device.surface_code(3).with_memory_circuit(rounds=6)
    assert d.circuit is not None and d.layout is not None
    again = bw.Device.from_spec(d.spec)
    assert str(again.circuit) == str(d.circuit)
    noise = bw.NoiseModel.custom(decay_time_s=4e-6, footprint_mm=2.0, rate_per_s=0.1, p_depol=0.1)
    r = bw.burst_failure(d, noise, cycle_time_us=1.0, pitch_mm=1.15, shots=300)
    assert r.rows[0]["D0"] >= r.summary["quiet"] - 0.05
    cands = {
        "plain": bw.Device.surface_code(3),
        "hard": bw.optimize(bw.Device.surface_code(3), radius_mm=3.0, budget=2).device(),
    }
    dec = bw.decide(
        candidates=cands,
        noise_models={"n": noise},
        metric="burst_failure",
        memory_rounds=6,
        shots=300,
        pitch_mm=1.15,
    )
    assert set(r["candidate"] for r in dec.rows) == {"plain", "hard"}


def test_codes_without_logicals_are_refused():
    from breakwater_qec.hal_rise.layout import PlacedCode

    code = PlacedCode(
        name="trivial",
        hx=np.array([[1, 1]]),
        hz=np.array([[1, 1]]),
        data_xy=[[0, 0], [1, 0]],
        xcheck_xy=[[0.5, 1]],
        zcheck_xy=[[0.5, -1]],
    )
    with pytest.raises(ValueError, match="no logical"):
        memory_circuit(code, 3)


def test_hardening_reaches_generated_circuits():
    noise = bw.NoiseModel.custom(decay_time_s=4e-6, footprint_mm=2.0, rate_per_s=0.1, p_depol=0.2)
    opt = bw.optimize(bw.Device.surface_code(3), radius_mm=3.0, budget=4, protection_factor=0.1)
    hard = opt.device().with_memory_circuit(rounds=6)
    plain = bw.Device.surface_code(3).with_memory_circuit(rounds=6)
    rh = bw.burst_failure(hard, noise, cycle_time_us=1.0, pitch_mm=1.15, shots=2000)
    rp = bw.burst_failure(plain, noise, cycle_time_us=1.0, pitch_mm=1.15, shots=2000)
    assert any("keep 0.1" in n for n in rh.notes)
    assert rh.rows[0]["D0"] <= rp.rows[0]["D0"] + 0.02
    from_file = bw.Device.from_stim(hard.circuit).with_layout(opt.device())
    rf = bw.burst_failure(from_file, noise, cycle_time_us=1.0, pitch_mm=1.15, shots=200)
    assert any("were not applied" in n for n in rf.notes)


def _steane():
    from breakwater_qec.hal_rise.layout import PlacedCode

    h = np.array([[1, 0, 1, 0, 1, 0, 1], [0, 1, 1, 0, 0, 1, 1], [0, 0, 0, 1, 1, 1, 1]], np.uint8)
    data = [[0, 0], [2, 0], [1, 1.7], [4, 0], [3, 1.7], [5, 1.7], [4, 3.4]]
    return PlacedCode(
        name="steane",
        hx=h,
        hz=h,
        data_xy=data,
        xcheck_xy=[[1, -1], [3, 3], [5, -1]],
        zcheck_xy=[[0, 2], [6, 2], [2, 4]],
    )


def test_auto_schedule_reaches_the_code_distance_on_surface_codes():
    from breakwater_qec.hal_rise.circuits import circuit_distance, schedules

    for d in (3, 5):
        info: dict = {}
        c = memory_circuit(surface_code(d), rounds=d, basis="Z", p=1e-3, schedule="auto", info=info)
        print(
            f"surface d={d}: auto chose {info['schedule']} (depth {info['depth']}), distance {info['distance']}; "
            f"sequential distance {[t['distance'] for t in info['tried'] if t['label'] == 'sequential']}"
        )
        assert info["distance"] == d and info["depth"] == 4
        assert circuit_distance(c) == d
        assert any(s.kind == "interleaved" for s in schedules(surface_code(d)))
    for basis in ("Z", "X"):
        det, obs = (
            memory_circuit(surface_code(3), 4, basis, 0.0, schedule="auto")
            .compile_detector_sampler(seed=0)
            .sample(100, separate_observables=True)
        )
        assert not det.any() and not obs.any()


def test_auto_schedule_on_a_non_surface_code():
    info: dict = {}
    c = memory_circuit(_steane(), rounds=3, basis="Z", p=1e-3, schedule="auto", info=info)
    c.detector_error_model()
    det, obs = (
        memory_circuit(_steane(), 3, "Z", 0.0, schedule="auto")
        .compile_detector_sampler(seed=0)
        .sample(100, separate_observables=True)
    )
    assert not det.any() and not obs.any()
    print(f"steane: auto chose {info['schedule']}, distance {info['distance']}")
    assert info["distance"] is None or info["distance"] >= 2


def test_device_records_its_circuit():
    d = bw.Device.surface_code(3).with_memory_circuit(rounds=3)
    assert d.circuit_info["distance"] == 3 and d.describe()["circuit_depth"] == 4
    again = bw.Device.from_spec(d.spec)
    assert (
        str(again.circuit) == str(d.circuit) and again.circuit_info["schedule"] == d.circuit_info["schedule"]
    )
