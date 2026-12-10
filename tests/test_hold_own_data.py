import json

import numpy as np
import pytest

from breakwater_qec import cli
from breakwater_qec.hold import own_data as od
from breakwater_qec.hold.schedule import CnotSchedule, DetectionCountTrigger


def test_bursts_found_and_decay_recovered():
    c = od.synthetic_counts(rounds=150_000, bursts=10, tau_rounds=30, peak_excess=0.2, seed=3)
    q = od.quiet_stats(c, 80)
    assert q.rate == pytest.approx(0.02, rel=0.05)
    found = od.find_bursts(c, q)
    assert 8 <= len(found) <= 10
    taus = [b.tau_rounds for b in found if b.tau_rounds]
    assert 22 < np.median(taus) < 38
    assert 0.12 < np.median([b.peak_excess for b in found]) < 0.28


def test_no_bursts_in_quiet_data():
    rng = np.random.default_rng(0)
    c = rng.binomial(80, 0.02, size=100_000)
    q = od.quiet_stats(c, 80)
    assert od.find_bursts(c, q) == []
    a = od.assess(c, 80, replay=False)
    assert a.verdict == "NO BURSTS FOUND"
    assert a.quiet_false_trigger <= 0.01


def test_trigger_calibrated_on_quiet_stretches_and_catches_strong_bursts():
    c = od.synthetic_counts(rounds=150_000, bursts=10, peak_excess=0.25, seed=5)
    a = od.assess(c, 80, replay=False)
    assert a.trigger is not None and a.quiet_false_trigger <= 0.01
    # the calibrated threshold fires on at most ~1% of burst-free gate stretches
    stat = od.gate_statistic_quiet(c, CnotSchedule(9), DetectionCountTrigger(0), a.bursts)
    assert (stat >= a.trigger.threshold).mean() <= 0.01
    assert np.mean(a.fired) > 0.8


def test_trigger_catches_reads_rounds_up_to_the_decision_round():
    sched = CnotSchedule(9)
    trig = DetectionCountTrigger(threshold=20)
    c = np.zeros(1000, int)
    c[500:502] = 10  # a 2-round spike at the burst start: caught
    b = od.FoundBurst(500, 500, 510, 0.1, 5.0, 1.0)
    assert od.trigger_catches(c, sched, trig, [b]).tolist() == [True]
    c2 = np.zeros(1000, int)
    c2[500 + 9 :] = 50  # rises only after the decision round (onset + d - 1): too late
    assert od.trigger_catches(c2, sched, trig, [b]).tolist() == [False]


def test_counts_from_stim_detection_events(tmp_path):
    stim = pytest.importorskip("stim")
    c = stim.Circuit.generated(
        "surface_code:rotated_memory_z", distance=3, rounds=10, after_clifford_depolarization=0.01
    )
    rounds, per = od.detector_rounds_from_circuit(c)
    assert per == 8 and rounds.max() == 10
    det = c.compile_detector_sampler(seed=1).sample(50)
    counts = od.counts_from_detections(det, rounds)
    assert counts.shape == (50 * 11,) and counts.sum() == det.sum()
    path = tmp_path / "d.b8"
    stim.write_shot_data_file(data=det, path=str(path), format="b8", num_detectors=c.num_detectors)
    cp = tmp_path / "c.stim"
    c.to_file(str(cp))
    got, per2 = od.load_counts(path, circuit=cp)
    assert per2 == 8 and np.array_equal(got, counts)


def test_load_plain_counts(tmp_path):
    c = np.arange(10)
    np.save(tmp_path / "c.npy", c)
    np.savez(tmp_path / "c.npz", counts=c, detectors_per_round=40)
    np.savetxt(tmp_path / "c.csv", c, delimiter=",")
    assert np.array_equal(od.load_counts(tmp_path / "c.npy")[0], c)
    assert od.load_counts(tmp_path / "c.npz") == (pytest.approx(c), 40)
    assert np.array_equal(od.load_counts(tmp_path / "c.csv")[0], c)


def test_replay_runs_and_holding_changes_failures():
    pytest.importorskip("stim")
    pytest.importorskip("pymatching")
    c = od.synthetic_counts(rounds=60_000, bursts=4, tau_rounds=5, peak_excess=0.3, seed=2)
    cfg = od.ReplayConfig(distance=3, hold=10, shots=300, max_bursts=3)
    a = od.assess(c, 80, distance=3, hold=10, replay=cfg)
    r = a.replay
    assert r["bursts"] == 3 and len(r["per_burst"]) == 3
    assert r["always"]["normal"] > 0
    assert a.verdict in ("HOLD HELPS", "HOLD HARMS", "NO RESOLVED EFFECT")
    d = json.loads(json.dumps(a.to_dict(), default=float))
    assert d["verdict"] == a.verdict


def test_replay_strength_matches_measured_excess():
    pytest.importorskip("stim")
    pytest.importorskip("pymatching")
    rp = od._Replay(od.ReplayConfig(distance=3, hold=4, shots=100))
    s = rp.match_strength(0.1, iters=7)
    assert rp.peak_excess(s, shots=1024) == pytest.approx(0.1, abs=0.03)


def test_cli_assess_synthetic(capsys, tmp_path):
    assert cli.main(["hold", "assess", "--synthetic", "--no-replay", "--out", str(tmp_path)]) == 0
    assert "bursts found: 12" in capsys.readouterr().out
    assert json.loads((tmp_path / "hold_assessment.json").read_text())["verdict"] == "NOT REPLAYED"
    assert cli.main(["hold", "assess"]) == 2


def test_separate_quiet_record_is_not_cut_by_burst_positions():
    # a burst early in the main record must not remove stretches of an unrelated, short quiet record
    rng = np.random.default_rng(7)
    c = rng.binomial(80, 0.02, size=20_000)
    t = np.arange(400)
    c[20:420] += rng.binomial(80, 0.25 * np.exp(-t / 30))
    quiet = rng.binomial(80, 0.02, size=90)
    a = od.assess(c, 80, quiet=quiet, replay=False)
    assert a.bursts and a.bursts[0].start < 30 and a.bursts[0].end > 90
    assert a.trigger is not None


def test_report_with_no_standard_failures():
    c = od.synthetic_counts(rounds=60_000, bursts=4, peak_excess=0.25, seed=9)
    a = od.assess(c, 80, replay=False)
    blk = {"ratio": None, "ratio_95pct": [float("nan")] * 2, "held": 0, "normal": 0}
    a.replay = {
        "distance": 9,
        "hold": 50,
        "bursts": 4,
        "shots_per_basis": 10,
        "always": blk,
        "triggered": blk,
    }
    text = a.report()
    assert "undefined" in text and a.verdict == "NO RESOLVED EFFECT"
