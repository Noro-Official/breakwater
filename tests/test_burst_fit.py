import pytest

stim = pytest.importorskip("stim")

from breakwater_qec.burst_fit import DetectorGrid, FitConfig, fit, synthetic_stream, to_burst  # noqa: E402
from breakwater_qec.stim_burst import Burst  # noqa: E402


def _rep(d=15, rounds=100):
    c = stim.Circuit.generated(
        "repetition_code:memory",
        distance=d,
        rounds=rounds,
        after_clifford_depolarization=1e-3,
        before_measure_flip_probability=1e-3,
        after_reset_flip_probability=1e-3,
    )
    coords = stim.Circuit("\n".join(f"QUBIT_COORDS({q}, 0) {q}" for q in range(c.num_qubits)))
    return coords + c


def test_grid_and_types():
    g = DetectorGrid.from_circuit(_rep(d=5, rounds=10))
    assert g.xy.shape[0] == 4 and g.rounds == 11
    assert set(g.types) == {"X"}  # a bit-flip repetition code sees X errors only


def test_fit_recovers_injected_bursts():
    c = _rep()
    R = 101
    truth = [
        Burst(x=10, y=0, onset=500 * R + 30, length=3.0, tau=40, p_depol=0.3),
        Burst(x=20, y=0, onset=1700 * R + 70, length=3.0, tau=40, p_depol=0.3),
        Burst(x=14, y=0, onset=3100 * R + 5, length=3.0, tau=40, p_depol=0.3),
    ]
    s = fit(
        c,
        synthetic_stream(c, 4000, truth, chunk_shots=500, seed=3),
        FitConfig(context_after=600),
        cycle_time_s=1.1e-6,
        unit_mm=1.15 / 2,
    )
    assert s["events"] == 3, s["event_list"]
    for e, b in zip(s["event_list"], truth):
        assert abs(e["start"] - b.onset) < 30
        assert abs(e["centre"][0] - b.x) < 2.5
        assert 15 < e["tau_rounds"] < 90  # one event: noisy
        assert 1.2 < e["length"] < 9  # one event: noisy, and biased up (calibrate corrects)
    assert 1.2 < sorted(e["length"] for e in s["event_list"])[1] < 7  # median of the three: true 3
    assert 32 < s["tau_pooled_rounds"] < 50  # pooled over events: true 40
    assert s["excess_share"] == {"X": 1.0}
    assert s["tau_us"]["median"] == pytest.approx(s["tau_rounds"]["median"] * 1.1)
    b = to_burst(s, c, onset=10, shots=600)
    assert 0.03 < b.p_depol < 0.5


def test_no_false_alarms_on_quiet_data():
    c = _rep()
    s = fit(c, synthetic_stream(c, 3000, [], chunk_shots=1000, seed=4))
    assert s["events"] == 0


def test_phase_bursts_show_on_z_sensitive_detectors_only():
    c = stim.Circuit.generated(
        "surface_code:rotated_memory_x",
        distance=5,
        rounds=40,
        after_clifford_depolarization=1e-3,
        before_measure_flip_probability=1e-3,
    )
    R = DetectorGrid.from_circuit(c).rounds
    truth = [Burst(x=5, y=5, onset=300 * R + 5, length=2.5, tau=30, p_phase=0.5)]
    s = fit(c, synthetic_stream(c, 600, truth, chunk_shots=300, seed=2), FitConfig(context_after=200))
    assert s["events"] == 1
    share = s["excess_share"]
    assert share.get("Z", 0) > 0.9 and share.get("X", 0) < 0.1  # phase errors: Z-sensitive detectors


def test_null_threshold_extrapolates_and_keeps_real_bursts():
    from breakwater_qec.burst_fit import null_threshold

    c = _rep()
    nt = null_threshold(c, 1e9, 0.1, sim_shots=3000)
    assert nt["tail_slope_per_z"] < 0 and nt["threshold"] > nt["max_simulated_score"] * 0.8
    R = 101
    truth = [Burst(x=12, y=0, onset=800 * R + 10, length=3.0, tau=40, p_depol=0.5)]
    s = fit(
        c,
        synthetic_stream(c, 1600, truth, chunk_shots=400, seed=8),
        FitConfig(z_threshold=nt["threshold"], context_after=600),
    )
    assert s["events"] == 1


def test_streaming_detector_matches_batch_search():
    import numpy as np

    from breakwater_qec.burst_fit import BurstFinder, StreamingBurstDetector

    c = _rep()
    g = DetectorGrid.from_circuit(c)
    f = BurstFinder(g)
    f.calibrate(c.compile_detector_sampler(seed=9).sample(2000))
    R = g.rounds
    x = f._grid(
        np.vstack(
            list(
                synthetic_stream(
                    c,
                    10,
                    [Burst(x=12, y=0, onset=3 * R + 10, length=3, tau=40, p_depol=0.5)],
                    chunk_shots=10,
                    seed=1,
                )
            )
        )
    )
    batch = np.nonzero(f.sustained(f.window_scores(x)) > f.cfg.z_threshold)[0]
    sd = StreamingBurstDetector(f)
    stream = [r for r in range(len(x)) if sd.push(x[r])]
    assert len(batch) and set(batch + f.cfg.persist * f.cfg.window - 1) == set(stream)
    assert stream[0] - (3 * R + 10) < 40  # confirmed well within one decay time


def test_exponential_fits_and_model_choice():
    import numpy as np

    from breakwater_qec.burst_fit import exp_fit, two_exp_fit

    rng = np.random.default_rng(0)
    t = np.arange(400)
    one = 20 * np.exp(-t / 30) + rng.normal(0, 0.3, len(t))
    f = exp_fit(one)
    assert 27 < f["tau"] < 33 and f["r2"] > 0.95
    assert two_exp_fit(one)["preferred"] == "one"
    two = 30 * np.exp(-t / 4) + 6 * np.exp(-t / 60) + rng.normal(0, 0.3, len(t))
    g = two_exp_fit(two)
    assert g["preferred"] == "two"
    assert 3 < g["two"]["tau_fast"] < 5.5 and 45 < g["two"]["tau_slow"] < 80


def test_rate_interval_is_exact_poisson():
    from breakwater_qec.burst_fit import rate_interval

    lo, hi = rate_interval(0, 1000.0)
    assert lo == 0 and abs(hi * 1000 - 3.689) < 1e-3  # classic 0-event upper limit
    lo, hi = rate_interval(6, 2e10)
    assert lo < 6 / 2e10 < hi and abs(lo * 2e10 - 2.202) < 1e-2 and abs(hi * 2e10 - 13.06) < 1e-2


def test_summary_carries_intervals_and_calibration_runs():
    from breakwater_qec.burst_fit import calibrate

    c = _rep()
    R = 101
    truth = [
        Burst(x=x, y=0, onset=shot * R + 20, length=3.0, tau=40, p_depol=0.4)
        for x, shot in ((8, 300), (14, 900), (20, 1500), (11, 2100))
    ]
    s = fit(c, synthetic_stream(c, 2600, truth, chunk_shots=500, seed=5), FitConfig(context_after=600))
    assert s["events"] == 4
    lo, hi = s["intervals"]["tau_pooled_rounds"]
    assert lo <= s["tau_pooled_rounds"] <= hi
    assert s["timescales"]["preferred"] == "one" and s["fit_r2"]["median"] > 0
    k = calibrate(s, c, reps=2, steps=1, seed=1)
    for key in ("tau_rounds", "length_units"):
        assert k[key]["ci95"][0] < k[key]["corrected"] < k[key]["ci95"][1]
