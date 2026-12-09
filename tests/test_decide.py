import functools
import json

import numpy as np
import pytest

import breakwater_qec as bw


@functools.lru_cache(maxsize=1)
def _flip_case():
    base = bw.Device.surface_code(7)
    a = bw.optimize(base, radius_mm=5.0, budget=4).device()
    b = bw.optimize(base, radius_mm=8.0, budget=4).device()
    models = {
        "small": bw.NoiseModel.custom("small", footprint_mm=5.0),
        "large": bw.NoiseModel.custom("large", footprint_mm=8.0),
    }
    return {"for_small": a, "for_large": b}, models


def test_choice_that_depends_on_the_model_and_its_evpi():
    cands, models = _flip_case()
    r = bw.decide(candidates=cands, noise_models=models)
    s = r.summary
    assert s["best_by_model"] == {"small": "for_small", "large": "for_large"}
    assert not s["same_choice_under_every_model"]
    L = {row["candidate"]: (row["loss[small]"], row["loss[large]"]) for row in r.rows}
    exp = {c: sum(v) / 2 for c, v in L.items()}
    best = min(exp, key=exp.get)
    assert s["best_expected"] == best
    perfect = (min(v[0] for v in L.values()) + min(v[1] for v in L.values())) / 2
    assert s["evpi"] == pytest.approx(exp[best] - perfect) and s["evpi"] > 0
    assert any("footprint_mm" in line for line in r.sections)


def test_weights_move_the_expected_choice():
    cands, models = _flip_case()
    small = bw.decide(candidates=cands, noise_models=models, weights={"small": 100, "large": 1})
    large = bw.decide(candidates=cands, noise_models=models, weights={"small": 1, "large": 100})
    assert small.summary["best_expected"] == "for_small" and large.summary["best_expected"] == "for_large"


def test_ties_do_not_count_as_disagreement():
    cands = {"d5": bw.Device.surface_code(5), "d7": bw.Device.surface_code(7)}
    models = {
        "small": bw.NoiseModel.custom("small", footprint_mm=2.0),
        "large": bw.NoiseModel.custom("large", footprint_mm=4.5),
    }
    r = bw.decide(candidates=cands, noise_models=models)
    assert r.summary["best_by_model"]["small"] == ["d5", "d7"]
    assert r.summary["same_choice_under_every_model"] and r.summary["best_under_every_model"] == ["d7"]
    assert r.summary["evpi"] == 0


def test_decide_runs_from_an_experiment_file(tmp_path):
    cands, models = _flip_case()
    a = bw.decide(candidates=cands, noise_models=models)
    (tmp_path / "e.json").write_text(json.dumps(a.spec))
    b = bw.run(tmp_path / "e.json")
    assert a.payload() == b.payload()
    from breakwater_qec import certify

    out = a.save(tmp_path / "bundle", figures=False)
    assert certify.verify(out, recompute=True)["valid"]
    with pytest.raises(bw.SpecError, match="metric"):
        bw.decide(candidates=cands, noise_models=models, metric="nope")
    with pytest.raises(bw.SpecError, match="no layout"):
        bw.decide(candidates={"x": bw.Device("x", {"stim_text": ""})}, noise_models=models)


def test_sensitivity_on_recorded_data(tmp_path):
    stim = pytest.importorskip("stim")
    pytest.importorskip("pymatching")

    def coords(c):
        return stim.Circuit("\n".join(f"QUBIT_COORDS({q}, 0) {q}" for q in range(c.num_qubits))) + c

    kw = dict(distance=15, rounds=50)
    noisy = coords(
        stim.Circuit.generated(
            "repetition_code:memory",
            after_clifford_depolarization=0.01,
            before_measure_flip_probability=0.01,
            **kw,
        )
    )
    ideal = coords(stim.Circuit.generated("repetition_code:memory", **kw))
    noisy.to_file(str(tmp_path / "noisy.stim"))
    ideal.to_file(str(tmp_path / "ideal.stim"))
    det = noisy.compile_detector_sampler(seed=3).sample(1200)
    stim.write_shot_data_file(
        data=det, path=str(tmp_path / "d.b8"), format="b8", num_detectors=noisy.num_detectors
    )
    r = bw.sensitivity(
        bw.Device.from_stim(tmp_path / "noisy.stim"),
        events=str(tmp_path / "d.b8"),
        ideal=str(tmp_path / "ideal.stim"),
        cycle_time_us=1.0,
        decay_time_s=20e-6,
        strengths=[0.02, 0.4],
        injections=3,
        shots=1200,
        footprint_qubits=10,
        window=10,
        threshold_rounds=1e5,
        null_shots=500,
    )
    weak, strong = r.rows
    assert strong["flips_added"] > weak["flips_added"] > 0
    assert strong["recovered"] == 3 and strong["rate_lo"] < 1
    assert r.summary["threshold"]["used"] >= r.summary["threshold"]["data"]


def test_logical_optimize_checks_its_inputs():
    d = bw.Device.surface_code(3)
    with pytest.raises(bw.SpecError, match="objective"):
        bw.optimize(d, radius_mm=3.0, objective="cheapest")
    with pytest.raises(bw.SpecError, match="burst strengths"):
        bw.optimize(
            d, bw.NoiseModel.custom(footprint_mm=2.0), objective="logical", cycle_time_us=1.0, memory_rounds=3
        )
    noise = bw.NoiseModel.custom(decay_time_s=4e-6, footprint_mm=2.0, p_depol=0.2)
    with pytest.raises(bw.SpecError, match="memory_rounds"):
        bw.optimize(d, noise, objective="logical", cycle_time_us=1.0)


def test_logical_optimize_frontier(tmp_path):
    pytest.importorskip("stim")
    pytest.importorskip("pymatching")
    noise = bw.NoiseModel.custom(decay_time_s=4e-6, footprint_mm=2.0, rate_per_s=0.1, p_depol=0.25)
    r = bw.optimize(
        bw.Device.surface_code(3),
        noise,
        objective="logical",
        budgets=[0, 2],
        finalists=2,
        cycle_time_us=1.0,
        memory_rounds=3,
        shots=400,
        positions="centre",
    )
    rows = {row["budget"]: row for row in r.rows}
    assert set(rows) == {0, 2} and rows[0]["hardened"] == [] and len(rows[2]["hardened"]) == 2
    for row in r.rows:
        assert row["net_lo"] <= row["net_failure"] <= row["net_hi"]
    assert set(r.designs()) == {0, 2} and r.designs()[2].layout.hardware["hardened"] == rows[2]["hardened"]
    assert r.summary["circuit"]["distance"] == 3 and r.summary["frontier"]
    out = r.save(tmp_path / "opt", figures=False)
    assert (out / "design_budget_2.json").exists()


def _fake_fit(taus, rounds=2e10):
    rows = [{"tau_rounds": t, "length": 1.7} for t in taus]
    return bw.Result("diagnose", {}, rows, {"events": len(taus), "rounds": rounds}, [], artifacts={"fit": {}})


def test_evidence_weights_prefer_the_model_the_data_fits():
    rng = np.random.default_rng(0)
    taus = list(470 * np.exp(rng.normal(0, 0.25, 10)))
    models = {
        "fig3d": bw.NoiseModel.custom("fig3d", decay_time_s=369e-6, rate_per_s=6 / (5.5 * 3600)),
        "fit": bw.NoiseModel.custom("fit", decay_time_s=517e-6, rate_per_s=10 / (5.5 * 3600)),
        "slow": bw.NoiseModel.custom("slow", decay_time_s=1200e-6, rate_per_s=10 / (5.5 * 3600)),
    }
    from breakwater_qec.api import evidence_weights

    ev = evidence_weights(models, _fake_fit(taus), cycle_time_us=1.1)
    w = ev["weights"]
    assert w["fit"] > w["fig3d"] > w["slow"] and abs(sum(w.values()) - 1) < 1e-12
    with pytest.raises(bw.SpecError, match="same quantities"):
        evidence_weights(
            {
                "a": bw.NoiseModel.custom("a", decay_time_s=4e-4),
                "b": bw.NoiseModel.custom("b", decay_time_s=4e-4, rate_per_s=1.0),
            },
            _fake_fit(taus),
            1.1,
        )


def test_decide_with_evidence_weights():
    cands, _ = _flip_case()
    models = {
        "small": bw.NoiseModel.custom("small", footprint_mm=5.0, decay_time_s=369e-6),
        "large": bw.NoiseModel.custom("large", footprint_mm=8.0, decay_time_s=517e-6),
    }
    r = bw.decide(
        candidates=cands,
        noise_models=models,
        weights="evidence",
        cycle_time_us=1.1,
        evidence=_fake_fit([470.0, 500.0, 455.0, 480.0]),
    )
    assert r.summary["weights"]["large"] > 0.9 and r.summary["best_expected"] == "for_large"
    assert any("held-out" in n for n in r.notes) and r.summary["evidence"]
