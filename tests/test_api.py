import json

import pytest

import breakwater_qec as bw
from breakwater_qec import certify


def test_exposure_runs_saves_and_certifies(tmp_path):
    r = bw.exposure(bw.Device.surface_code(5), radius_mm=[2.0, 6.0], protect=2)
    assert [row["radius_mm"] for row in r.rows] == [2.0, 6.0]
    assert r.rows[1]["uncorrectable_share"] > r.rows[0]["uncorrectable_share"] == 0
    assert len(r.summary["protect_order"]) == 2 and r.summary["protect_radius_mm"] == 6.0
    out = r.save(tmp_path / "b", figures=False)
    names = {p.name for p in out.iterdir()}
    assert {
        "experiment.json",
        "result.json",
        "results.csv",
        "report.md",
        "reproduce.py",
        "provenance.json",
        "certificate.json",
    } <= names
    v = certify.verify(out, recompute=True)
    assert v["valid"] and "identical" in v["checks"][-1]
    (out / "results.csv").write_text("tampered")
    assert not certify.verify(out)["valid"]


def test_python_and_spec_paths_give_the_same_result(tmp_path):
    a = bw.reliability(
        bw.NoiseModel.preset("willow_repetition_2024"),
        cycle_time_us=1.1,
        duration="1h",
        designs={"shallow": "45/100", "typed": "20/100"},
        background=1e-10,
    )
    spec = tmp_path / "e.json"
    spec.write_text(json.dumps(a.spec))
    b = bw.run(spec)
    assert a.payload() == b.payload()
    ns: dict = {}
    exec(a.python().replace("print(result.report())", ""), ns)
    assert ns["result"].payload() == a.payload()


def test_layout_file_is_copied_into_the_bundle(tmp_path):
    from breakwater_qec.hal_rise.layout import surface_code

    (tmp_path / "code.json").write_text(surface_code(3).to_json())
    (tmp_path / "e.json").write_text(
        json.dumps({"task": "exposure", "device": {"layout": "code.json"}, "options": {"radius_mm": 4.0}})
    )
    out = bw.run(tmp_path / "e.json").save(tmp_path / "bundle", figures=False)
    assert json.loads((out / "experiment.json").read_text())["device"]["layout"] == "inputs/code.json"
    (tmp_path / "code.json").unlink()  # the bundle no longer needs the original
    assert certify.verify(out, recompute=True)["valid"]


@pytest.mark.parametrize(
    "spec, msg",
    [
        ({"task": "exposure"}, "needs a device"),
        ({"task": "exposure", "device": {"surface_code": 3}, "options": {"radius": 2}}, "unknown options"),
        ({"task": "reliability", "options": {"cycle_time_us": 1}}, "missing options"),
        ({"task": "nope"}, "task must be one of"),
        ({"task": "plan", "options": {"question": "ratio"}}, "needs p_a and p_b"),
        ({"task": "exposure", "device": {"surface_code": 3}, "noise": {"preset": "nope"}}, "unknown preset"),
        ({"task": "exposure", "device": {"stim": "missing.stim"}}, "file not found"),
    ],
)
def test_bad_experiments_say_what_is_wrong(spec, msg):
    with pytest.raises(bw.SpecError, match=msg):
        bw.run(spec)


def test_templates_must_be_filled_in():
    t = bw.template("reliability")
    with pytest.raises(bw.SpecError, match="fill in"):
        bw.run(t)
    for task in ("exposure", "reliability", "plan", "burst_failure", "diagnose"):
        assert bw.template(task)["task"] == task


def test_plan_and_report():
    r = bw.plan(question="rate", rate=3e-10, rel_width=0.25)
    assert r.rows[0]["bursts"] == 66
    md = r.report()
    assert "Assumptions and limits" in md and "bw.plan(" in md


def test_measured_excess_feeds_reliability():
    a = bw.reliability(rate=0.001, cycle_time_us=1.0, duration="1h", designs={"m": "450/2000-12/2000"})
    row = a.rows[0]
    assert row["p_success_lo"] < row["p_success"] < row["p_success_hi"]
    exact = bw.reliability(rate=0.001, cycle_time_us=1.0, duration="1h", designs={"m": 0.219}).rows[0]
    assert abs(exact["p_success"] - row["p_success"]) < 1e-9


def test_fitted_noise_is_marked_unvalidated():
    fit = {
        "events": 7,
        "rounds": 1e9,
        "tau_pooled_rounds": 300.0,
        "length_units": {"median": 2.0},
        "affected_detectors": {"median": 25},
    }
    m = bw.NoiseModel.from_fit(fit, cycle_time_us=1.1, mm_per_unit=0.5)
    assert m.validation["status"] == "fitted, not validated"
    r = bw.reliability(m, cycle_time_us=1.1, duration="1h", designs={"a": 0.3})
    assert any("not validated" in n for n in r.notes)
    assert bw.NoiseModel.preset("sycamore_2022").note() is None


def test_optimize_reduces_exposure_and_bundles_the_layout(tmp_path):
    r = bw.optimize(bw.Device.surface_code(5), radius_mm=4.0, budget=3, refine_iters=100)
    assert r.summary["area_after_mm2"] < r.summary["area_before_mm2"]
    assert r.device().layout.n == 25
    out = r.save(tmp_path / "opt", figures=False)
    assert (out / "optimized_layout.json").exists()
    assert certify.verify(out, recompute=True)["valid"]
    with pytest.raises(bw.SpecError, match="holds no fitted noise model"):
        r.noise_model()


def test_large_inputs_are_external_and_found_again(tmp_path, monkeypatch):
    from breakwater_qec import api
    from breakwater_qec.hal_rise.layout import surface_code

    data = tmp_path / "data"
    data.mkdir()
    (data / "code.json").write_text(surface_code(3).to_json())
    (tmp_path / "e.json").write_text(
        json.dumps(
            {"task": "exposure", "device": {"layout": "data/code.json"}, "options": {"radius_mm": 4.0}}
        )
    )
    monkeypatch.setattr(api, "COPY_LIMIT", 0)
    out = bw.run(tmp_path / "e.json").save(tmp_path / "bundle", figures=False)
    spec = json.loads((out / "experiment.json").read_text())
    assert spec["device"]["layout"] == "external:code.json" and "sha256" in spec["external"]["code.json"]
    moved = tmp_path / "elsewhere"
    moved.mkdir()
    (data / "code.json").rename(moved / "code.json")
    with pytest.raises(bw.SpecError, match="not found"):
        bw.run(out / "experiment.json")
    monkeypatch.setenv("BREAKWATER_DATA", str(moved))
    assert certify.verify(out, recompute=True)["valid"]
    (moved / "code.json").write_text(surface_code(3).to_json().replace("surface", "surfacX"))
    assert (moved / "code.json").stat().st_size == spec["external"]["code.json"]["bytes"]
    with pytest.raises(bw.SpecError, match="different SHA-256"):
        bw.run(out / "experiment.json")


def test_stratified_excess_keeps_each_position():
    from breakwater_qec.burst_reliability import StratifiedExcess, parse_quantity

    q = parse_quantity("450/2000;100/2000;300/2000-12/2000", "prob")
    assert isinstance(q, StratifiedExcess) and abs(q.value - (850 / 6000 - 12 / 2000)) < 1e-12
    r = bw.reliability(
        rate=0.001, cycle_time_us=1.0, duration="1h", designs={"grid": "450/2000;100/2000;300/2000-12/2000"}
    )
    assert r.rows[0]["p_success_lo"] < r.rows[0]["p_success"] < r.rows[0]["p_success_hi"]


def test_multi_radius_protection_matches_single_and_respects_existing():
    from breakwater_qec.hal_rise.exposure import BurstModel
    from breakwater_qec.hal_rise.layout import surface_code
    from breakwater_qec.hal_rise.protection import greedy_protection, greedy_protection_multi

    c, m = surface_code(5), BurstModel(radius_mm=4.0)
    assert greedy_protection_multi(c, [m], 4) == greedy_protection(c, m, 4)
    first = greedy_protection_multi(c, [m], 2)
    rest = greedy_protection_multi(c, [m], 2, already=frozenset(q for q, _ in first))
    assert [q for q, _ in first + rest] == [q for q, _ in greedy_protection(c, m, 4)]


def test_optimize_stores_hardening_and_exposure_uses_it(tmp_path):
    r = bw.optimize(bw.Device.surface_code(5), radius_mm=[3.0, 4.0, 6.0], radius_weights=[1, 2, 1], budget=3)
    d = r.device()
    assert d.layout.hardware["hardened"] == sorted(r.summary["harden"], key=lambda q: int(q[1:]))
    plain = bw.exposure(bw.Device.surface_code(5), radius_mm=4.0).rows[0]["uncorrectable_area_mm2"]
    hard = bw.exposure(d, radius_mm=4.0)
    assert hard.summary["hardened"] == d.layout.hardware["hardened"]
    assert hard.rows[0]["uncorrectable_area_mm2"] < plain
    again = bw.optimize(d, radius_mm=4.0, budget=1)
    assert len(again.summary["hardened_total"]) == 4 and again.summary["harden"][0] not in r.summary["harden"]
    out = r.save(tmp_path / "o", figures=False)
    import json as _j

    assert _j.loads((out / "optimized_layout.json").read_text())["hardware"]["hardened"]


def test_calibrated_summary_replaces_raw_values():
    from breakwater_qec.burst_fit import calibrated_summary

    s = {"events": 5, "rounds": 1e8, "tau_pooled_rounds": 300.0, "length_units": {"median": 3.0, "n": 5}}
    cal = {
        "tau_rounds": {"corrected": 335.0, "ci95": [320.0, 350.0]},
        "length_units": {"corrected": 2.4, "ci95": [2.0, 2.8]},
    }
    c = calibrated_summary(s, cal)
    assert (
        c["tau_pooled_rounds"] == 335.0
        and c["length_units"]["median"] == 2.4
        and c["raw"]["tau_pooled_rounds"] == 300.0
    )
    assert c["validation"]["calibrated"] is True and s["tau_pooled_rounds"] == 300.0
    m = bw.NoiseModel.from_fit(c, cycle_time_us=1.1)
    assert m.validation["calibrated"] is True


def test_stim_tasks(tmp_path):
    stim = pytest.importorskip("stim")
    pytest.importorskip("pymatching")
    c = stim.Circuit.generated(
        "surface_code:rotated_memory_x",
        distance=3,
        rounds=10,
        after_clifford_depolarization=1e-3,
        before_measure_flip_probability=1e-3,
    )
    dev = bw.Device.from_stim(c)
    noise = bw.NoiseModel.custom(decay_time_s=5e-6, footprint_mm=1.5, rate_per_s=0.1, p_depol=0.1)
    r = bw.burst_failure(dev, noise, cycle_time_us=1.0, pitch_mm=1.15, shots=500)
    row = r.rows[0]
    assert row["D0_lo"] <= row["D0"] <= row["D0_hi"] and row["net_lo"] <= row["net_failure"] <= row["net_hi"]
    assert r.summary["net_failure_measured"].count("/") == 2
    rel = bw.reliability(noise, cycle_time_us=1.0, duration="1h", designs={"this": r})
    assert rel.spec["options"]["designs"]["this"] == r.summary["net_failure_measured"]
    out = r.save(tmp_path / "bf", figures=False)
    assert certify.verify(out, recompute=True)["valid"]
    path = tmp_path / "c.stim"
    c.to_file(str(path))
    both = bw.Device.from_stim(path).with_layout(bw.Device.surface_code(3))
    assert both.circuit is not None and both.layout is not None
    assert bw.Device.from_spec(both.spec).layout.n == 9
    assert bw.exposure(both, radius_mm=3.0).rows
    long = stim.Circuit.generated(
        "surface_code:rotated_memory_x",
        distance=3,
        rounds=40,
        after_clifford_depolarization=1e-3,
        before_measure_flip_probability=1e-3,
    )
    lpath = tmp_path / "long.stim"
    long.to_file(str(lpath))
    det = long.compile_detector_sampler(seed=0).sample(2000)
    stim.write_shot_data_file(
        data=det, path=str(tmp_path / "d.b8"), format="b8", num_detectors=long.num_detectors
    )
    short = c.compile_detector_sampler(seed=0).sample(500)
    stim.write_shot_data_file(
        data=short, path=str(tmp_path / "s.b8"), format="b8", num_detectors=c.num_detectors
    )
    with pytest.raises(ValueError, match="search window"):
        bw.diagnose(bw.Device.from_stim(path), events=str(tmp_path / "s.b8"), cycle_time_us=1.0)
    d = bw.diagnose(
        bw.Device.from_stim(lpath),
        events=str(tmp_path / "d.b8"),
        cycle_time_us=1.0,
        threshold_rounds=1e5,
        null_shots=500,
    )
    assert d.summary["events"] == 0
    assert {"data", "simulated", "used"} <= set(d.summary["threshold"])
    assert d.summary["threshold"]["data_from"] == "the searched file"
    det2 = long.compile_detector_sampler(seed=5).sample(2000)
    stim.write_shot_data_file(
        data=det2, path=str(tmp_path / "t.b8"), format="b8", num_detectors=long.num_detectors
    )
    d2 = bw.diagnose(
        bw.Device.from_stim(lpath),
        events=str(tmp_path / "d.b8"),
        cycle_time_us=1.0,
        threshold_rounds=1e5,
        null_shots=500,
        threshold_events=str(tmp_path / "t.b8"),
    )
    assert d2.summary["threshold"]["data_from"] == "t.b8"
    d3 = bw.diagnose(
        bw.Device.from_stim(lpath),
        events=str(tmp_path / "d.b8"),
        cycle_time_us=1.0,
        threshold=-5.0,
        max_events=0,
    )
    assert d3.summary["stopped_early"] and any("Stopped after" in n for n in d3.notes)
