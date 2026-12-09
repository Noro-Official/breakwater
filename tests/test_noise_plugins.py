import pytest

from breakwater_qec import noise_plugins as npl


def test_resolve_checks_settings():
    assert isinstance(npl.resolve({"kind": "drift", "slope_per_round": 0.02}), npl.Drift)
    with pytest.raises(ValueError, match="unknown settings"):
        npl.resolve({"kind": "leakage", "lifetime": 5})
    with pytest.raises(ValueError, match="kind"):
        npl.resolve({"kind": "cosmic"})
    with pytest.raises(ValueError):
        npl.Leakage(p=0.9)

    class Mine:
        def apply(self, c):
            return c

    m = Mine()
    assert npl.resolve(m) is m and "python_object" in npl.describe(m)


def test_plugins_on_circuits():
    stim = pytest.importorskip("stim")
    pytest.importorskip("pymatching")
    import breakwater_qec as bw

    c = stim.Circuit.generated(
        "surface_code:rotated_memory_x",
        distance=3,
        rounds=12,
        after_clifford_depolarization=1e-3,
        before_measure_flip_probability=1e-3,
    )
    flat = c.flattened()
    leak = npl.Leakage(onset=4, rounds=3, p=0.5).apply(c)
    assert str(leak).count("DEPOLARIZE1") - str(flat).count("DEPOLARIZE1") == 3
    drift = npl.Drift(slope_per_round=0.5).apply(c)

    def total_p(circ):  # flatten both: Stim merges a REPEAT circuit's errors differently from a flat one's
        return sum(i.args_copy()[0] for i in circ.detector_error_model().flattened() if i.type == "error")

    assert total_p(drift) > 1.5 * total_p(c)
    cross = npl.Crosstalk(p=1e-3, distance=1.0).apply(c)
    assert str(cross).count("DEPOLARIZE2") > str(flat).count("DEPOLARIZE2")
    r = bw.stress_test(
        bw.Device.from_stim(c),
        bw.NoiseModel.custom(decay_time_s=5e-6, footprint_mm=1.5, p_depol=0.2),
        scenarios={
            "none": [],
            "drift": [{"kind": "drift", "slope_per_round": 1.0}],
            "leak": [{"kind": "leakage", "rounds": 12, "p": 0.75}],
            "burst": {"plugins": [], "burst": True},
        },
        shots=3000,
        max_multiplier=3.0,
    )
    rows = {x["scenario"]: x for x in r.rows}
    assert rows["none"]["multiplier_lo"] < 1 < rows["none"]["multiplier_hi"]
    assert rows["drift"]["failure"] > rows["none"]["failure"] and rows["burst"]["verdict"] in (
        "fail",
        "unresolved",
    )
    bf = bw.burst_failure(
        bw.Device.from_stim(c),
        bw.NoiseModel.custom(decay_time_s=5e-6, footprint_mm=1.5, p_depol=0.1),
        cycle_time_us=1.0,
        pitch_mm=1.15,
        shots=300,
        extra_noise=[{"kind": "crosstalk", "p": 2e-3}],
    )
    assert any("Extra noise" in n for n in bf.notes)
