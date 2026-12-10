import json
import math
import textwrap

import numpy as np
import pytest

from breakwater_qec import cli, hold
from breakwater_qec.hold import analysis, simulator

# ---------------------------------------------------------------- schedule


def test_published_schedule_layout_d9():
    std, held = hold.CnotSchedule(9), hold.CnotSchedule(9, hold=50)
    assert std.zz_start == held.zz_start == 10  # pre = d + 1, as the TI9 calibration records (zz_start 10)
    assert std.xx_start == 19 and held.xx_start == 69
    assert std.rounds == 10 + 9 + 9 + 9 and held.rounds == std.rounds + 50
    assert held.phases().count("hold") == 50 and held.hold_start == 19
    assert [s[0] for s in held.segments()] == ["sep", "zz", "hold", "xx", "post"]
    assert std.default_onset == 8


def test_burst_left_at_xx_start_matches_fig1():
    # Fig. 1a: holding moves the XX merge start from 0.69 of the peak excess to 0.13 (d = 9, tau = 30)
    s = hold.HoldScheduler(9)
    assert round(s.standard.excess_at_xx_start(30), 2) == 0.69
    assert round(s.held.excess_at_xx_start(30), 2) == 0.13
    assert s.held.excess_at(3, 30) == 0.0


def test_schedule_rejects_bad_input():
    with pytest.raises(ValueError):
        hold.CnotSchedule(8)
    with pytest.raises(ValueError):
        hold.CnotSchedule(9, hold=-1)


def test_scheduler_decide_and_schedule():
    s = hold.HoldScheduler(11, hold=20)
    assert s.schedule(True).hold == 20 and s.schedule(False).hold == 0
    assert s.decide(flagged=[True, False]).tolist() == [True, False]
    with pytest.raises(ValueError):
        s.decide(counts=np.zeros((2, 40)))
    with pytest.raises(ValueError):
        s.decide()


# ---------------------------------------------------------------- trigger


def test_trigger_decision_round_matches_ti9():
    t = hold.DetectionCountTrigger(threshold=38)
    assert t.decision_round(hold.CnotSchedule(9)) == 16  # TI9: first ZZ round + d - 3


def test_trigger_statistic_windows_and_ignores_rounds_after_decision():
    sched = hold.CnotSchedule(9)
    counts = np.zeros((3, sched.rounds), int)
    counts[0, 5], counts[0, 6] = 10, 12  # window of 2 -> 22
    counts[1, 16] = 30  # at the decision round: counted
    counts[2, 17] = 99  # after it: ignored
    t = hold.DetectionCountTrigger(threshold=22)
    assert t.statistic(counts, sched).tolist() == [22, 30, 0]
    assert t.fires(counts, sched).tolist() == [True, True, False]


def test_trigger_threshold_reproduces_published_calibration():
    cal = analysis.load("p4_ti9_calibration.json")["per_basis"]
    for v in cal.values():
        t, rate = hold.DetectionCountTrigger.threshold_from_histogram(np.asarray(v["wmax_histogram"]), 0.01)
        assert t == v["threshold"] == 38
        assert rate == pytest.approx(v["quiet_false_trigger_per_gate"], rel=1e-12)


def test_trigger_calibrate_holds_false_trigger_rate():
    rng = np.random.default_rng(1)
    sched = hold.CnotSchedule(9)
    quiet = rng.poisson(5, size=(20000, sched.rounds))
    t = hold.DetectionCountTrigger.calibrate(quiet, sched, max_false_trigger=0.01)
    assert t.fires(quiet, sched).mean() <= 0.01
    assert hold.DetectionCountTrigger(t.threshold - 1).fires(quiet, sched).mean() > 0.01
    s = hold.HoldScheduler(9, trigger=t)
    assert s.decide(counts=quiet).mean() <= 0.01


def test_triggered_failures_estimator():
    normal, held, fired = np.array([5, 5, 5]), np.array([1, 9, 1]), np.array([True, False, False])
    assert hold.triggered_failures(normal, held, fired).tolist() == [1, 5, 5]


# ---------------------------------------------------------------- regime and cost


def test_regime_check():
    assert hold.regime(15, hold.BurstConditions()).inside
    r9 = hold.regime(9, hold.BurstConditions())
    assert not r9.inside and "fragile" in r9.report()
    weak = hold.regime(13, hold.BurstConditions(amplitude_scale=0.5))
    assert not weak.inside and "harmed" in weak.report()
    assert not hold.regime(13, hold.BurstConditions(q_phi=0.05)).inside
    assert not hold.regime(13, hold.BurstConditions(tau_rounds=200)).inside


def test_cost_matches_paper_statements():
    c = hold.cost(15)
    assert 1.7 < c.duration_ratio < 2.0  # "a held CNOT at d = 15 takes about twice as long"
    assert c.runtime_fraction == pytest.approx(50e-6 / 60)  # "of order 1e-6 of runtime" at 1 burst/min
    assert hold.cost(15, false_triggers_per_burst=9).runtime_fraction == pytest.approx(
        10 * c.runtime_fraction
    )


# ---------------------------------------------------------------- flagship result


@pytest.fixture(scope="module")
def flagship():
    return hold.flagship()


def test_flagship_all_checks_pass(flagship):
    failed = [c.name for c in flagship.checks if not c.passed]
    assert not failed, failed
    assert sum(c.kind == "exact" for c in flagship.checks) >= 11


def test_flagship_headline_numbers(flagship):
    s = flagship.suppression
    assert round(s["held"]["lambda"], 1) == 6.3
    assert [round(v, 1) for v in s["held"]["lambda_95pct"]] == [5.1, 8.2]
    assert round(s["normal"]["lambda"], 1) == 1.5
    assert round(flagship.lambda_normal_d11_15, 1) == 1.0
    assert 225 < flagship.fold_d15 < 240
    assert flagship.trend["label"] == "GROWS"
    assert [r["label"] for r in flagship.rows] == ["BENEFIT"] * 4
    assert flagship.quiet_cost[15]["label"] == "CHEAP"
    assert flagship.quiet_cost[9]["label"] == "NOT_CHEAP"
    assert math.isclose(flagship.quiet_cost[9]["break_even_false_triggers_per_burst"], 117.028, rel_tol=1e-4)


def test_flagship_frozen_intervals_are_bit_exact(flagship):
    for r in flagship.rows:
        pub = analysis.load(f"p4_mb_d{r['distance']}.json")["hold_over_normal"]
        assert r["ratio_95pct"] == pub["ratio_95pct"]
    assert flagship.trend["slope_95pct"] == analysis.load("p4_mb_trend.json")["slope_95pct"]


def test_flagship_report_and_dict(flagship):
    text = flagship.report()
    assert "ALL CHECKS PASS" in text and "6.3 [5.1, 8.2]" in text
    d = json.loads(json.dumps(flagship.to_dict(), default=str))
    assert d["all_checks_passed"] is True and len(d["per_distance"]) == 4


def test_bundled_data_is_checked(monkeypatch):
    monkeypatch.setitem(analysis.PUBLISHED_SHA256, "p4_mb_d9.json", "0" * 64)
    with pytest.raises(hold.DataIntegrityError):
        analysis.load("p4_mb_d9.json")


def test_suppression_factor():
    assert hold.suppression_factor([9, 11, 13], [1e-3, 1e-4, 1e-5]) == pytest.approx(10)


# ---------------------------------------------------------------- simulator adapter

FAKE_SIM = """
import json, sys
d, i = int(sys.argv[1]), int(sys.argv[2])
print("pinned files match the freeze: {'p1core': 'abc'}")
print("impact pool hash matches the selection: False")  # machine-dependent, as on CI
print("median log10 peak dose: -2.5 selection: -2.5" if %(dose_ok)d else "median log10 peak dose: -2.0 selection: -2.5")
pub = json.load(open(f"experiments/pacer_timing/results/p4_mb_d{d}.json"))["event_records"][i]
row = {"event_index": pub["event_index"], "Z_base": pub["Z_base"] + %(shift)d, "Z_hold50": pub["Z_hold50"],
       "X_base": pub["X_base"], "X_hold50": pub["X_hold50"]}
print(json.dumps({"rerun": row, "published": pub}, indent=1))
"""


def _fake_simulator(tmp_path, shift=0, dose_ok=True):
    sim = tmp_path / "lattice-surgery-burst-protection" / "pacer_simulator"
    sim.mkdir(parents=True)
    (sim / "pinned_env.py").write_text("")
    (sim / "reproduce_impact.py").write_text(textwrap.dedent(FAKE_SIM % {"shift": shift, "dose_ok": dose_ok}))
    return sim


def test_find_simulator(tmp_path, monkeypatch):
    monkeypatch.delenv("BREAKWATER_PACER_ARCHIVE", raising=False)
    monkeypatch.chdir(tmp_path)
    real = simulator._sibling_candidates
    monkeypatch.setattr(
        simulator, "_sibling_candidates", lambda: [c for c in real() if tmp_path in c.parents]
    )
    assert hold.find_simulator(tmp_path / "nowhere") is None
    sim = _fake_simulator(tmp_path)
    assert hold.find_simulator(sim.parent) == sim.resolve()
    assert hold.find_simulator() == sim.resolve()  # ./lattice-surgery-burst-protection
    monkeypatch.setenv("BREAKWATER_PACER_ARCHIVE", str(sim.parent / "data" / "p1_archive"))
    assert hold.find_simulator() == sim.resolve()


def test_rerun_consistent_and_inconsistent(tmp_path, monkeypatch):
    monkeypatch.setattr(simulator, "_missing", lambda module, python: False)
    sim = _fake_simulator(tmp_path / "a")
    r = hold.rerun(9, 63, sim)
    assert r.passed and r.event_index == analysis.load("p4_mb_d9.json")["event_records"][63]["event_index"]
    assert (sim / "experiments/pacer_timing/results/p4_mb_d9.json").read_bytes() == analysis.data_bytes(
        "p4_mb_d9.json"
    )
    assert "CONSISTENT" in r.report()
    assert not r.pool_hash_ok and r.dose_ok  # the pool hash is informational
    bad = hold.rerun(9, 63, _fake_simulator(tmp_path / "b", shift=400))
    assert not bad.passed and "NOT CONSISTENT" in bad.report()
    wrong_impacts = hold.rerun(9, 63, _fake_simulator(tmp_path / "c", dose_ok=False))
    assert not wrong_impacts.passed


def test_rerun_refuses_a_changed_input_file(tmp_path, monkeypatch):
    monkeypatch.setattr(simulator, "_missing", lambda module, python: False)
    sim = _fake_simulator(tmp_path)
    res = sim / "experiments/pacer_timing/results"
    res.mkdir(parents=True)
    (res / "p4_mb_d9.json").write_text("{}")
    with pytest.raises(RuntimeError, match="differs from the published"):
        hold.rerun(9, 0, sim)


def test_rerun_argument_checks(tmp_path, monkeypatch):
    with pytest.raises(ValueError):
        hold.rerun(7, 0, tmp_path)
    with pytest.raises(ValueError):
        hold.rerun(9, 64, tmp_path)
    monkeypatch.delenv("BREAKWATER_PACER_ARCHIVE", raising=False)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(simulator, "find_simulator", lambda path=None: None)
    with pytest.raises(FileNotFoundError):
        hold.rerun(9, 0)


def test_compare_exact_binomial():
    same = simulator.compare(dict.fromkeys(simulator.CELLS, 100), dict.fromkeys(simulator.CELLS, 100))
    assert all(c.p_value == 1.0 for c in same)
    zero = simulator.compare(dict.fromkeys(simulator.CELLS, 0), dict.fromkeys(simulator.CELLS, 0))
    assert all(c.p_value == 1.0 for c in zero)
    far = simulator.compare(dict.fromkeys(simulator.CELLS, 100), dict.fromkeys(simulator.CELLS, 200))
    assert all(c.p_value < 1e-6 for c in far)


# ---------------------------------------------------------------- CLI


def test_cli_hold_plan_and_reproduce(capsys, tmp_path):
    assert cli.main(["hold", "plan", "-d", "15"]) == 0
    out = capsys.readouterr().out
    assert "inside the tested regime" in out and "hold  rounds" in out
    assert cli.main(["hold", "reproduce", "--out", str(tmp_path), "--replicates", "4000"]) == 0
    assert "ALL CHECKS PASS" in capsys.readouterr().out
    assert json.loads((tmp_path / "hold_flagship.json").read_text())["all_checks_passed"]


def test_cli_hold_rerun_without_simulator(capsys, tmp_path, monkeypatch):
    monkeypatch.setattr(simulator, "find_simulator", lambda path=None: None)
    assert cli.main(["hold", "rerun", "-d", "9", "--impact", "0"]) == 2
    assert "simulator not found" in capsys.readouterr().err
