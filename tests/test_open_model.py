"""The open lattice-surgery compiler must give full-distance circuits with the right logical observables."""

import pytest

stim = pytest.importorskip("stim")
pytest.importorskip("pymatching")

from breakwater_qec import operations as o  # noqa: E402
from breakwater_qec.open_model.compile import _probe_circuit, compile_operation  # noqa: E402

CNOT = {"prep": {"A": "X"}, "measure": {"A": "Z"}}


def _distance(co):
    dem = _probe_circuit(co.circuit).detector_error_model(
        decompose_errors=True, ignore_decomposition_failures=True
    )
    return len(dem.shortest_graphlike_error())


@pytest.mark.parametrize("d", [3, 5])
def test_cnot_has_full_distance_and_the_textbook_observables(d):
    op = o.cnot(d, pre=d, post=d)
    z = compile_operation(op, "Z", **CNOT)
    x = compile_operation(op, "X", **CNOT)
    assert _distance(z) == d and _distance(x) == d
    assert len(z.observables) == 2 and z.observables[0].startswith("Zrow_C")
    assert "outcome_zz" in z.observables[1] and "Zrow_T" in z.observables[1] and "Zrow_A" in z.observables[1]
    assert x.observables[0].startswith("Xcol_T") and "outcome_xx" in x.observables[1]


def test_three_patch_parity_reports_each_patch_and_the_parity():
    op = o.parity_measurement(3, 3, pre=3, post=3)
    z = compile_operation(op, "Z")
    assert z.observables == ["Zrow_P0@1", "Zrow_P1@9", "Zrow_P2@17", "outcome_merged"]
    assert len(compile_operation(op, "X").observables) == 1
    assert _distance(z) == 3


def test_burst_reaches_the_circuit_and_protection_reduces_it():
    from dataclasses import replace

    from breakwater_qec.open_model.experiment import Experiment
    from breakwater_qec.open_model.noise import Burst, add_noise

    op = o.cnot(3, pre=3, post=3)
    ex = Experiment(op, Burst(0, 0, 0, length_mm=3.0), p=1e-3, w=1, shots=64, **CNOT)
    co = ex.compiled["Z"]

    def total(arm):
        b = replace(
            ex.burst, x_mm=3.0, y_mm=3.0, onset=2, protected=ex.layouts[arm], data_sites=ex.data_sites
        )
        c = add_noise(co, 0.0, b)
        return sum(i.gate_args_copy()[0] * len(i.targets_copy()) for i in c.flattened() if i.gate_args_copy())

    assert total("none") > total("typed") > total("universal") > 0


def test_phase_errors_ignore_protection():
    from breakwater_qec.open_model.noise import Burst

    b = Burst(
        x_mm=0.0,
        y_mm=0.0,
        onset=0,
        length_mm=2.0,
        tau_rounds=5.0,
        duration_rounds=25,
        p_data=0.0,
        p_ancilla=0.0,
        p_report=0.0,
        p_phase=0.3,
        protected=frozenset({0, 1, 2}),
    )
    assert b.raw((0.0, 0.0), 0) == 1.0
    assert b.raw((0.0, 0.0), 30) == 0.0


def test_estimated_event_decoder_is_deployable_and_quiet_safe():
    import copy

    from breakwater_qec.information import decoder
    from breakwater_qec.open_model import study
    from breakwater_qec.open_model.experiment import events
    from breakwater_qec.open_model.noise import add_noise

    assert decoder("E").deployable and not decoder("F").deployable
    c = copy.deepcopy(study.CONFIGS["cnot_d5_estimated"])
    c.update(d=3, w=1, shots=600)
    ex = study.build(c)
    ev = events(ex.op, 6, 5)
    tot = {"D0": 0, "E": 0, "F": 0}
    for e in range(6):
        r = ex.task(e, ev["xy"][e], ev["onset"][e], "typed", "Z")
        for k in tot:
            tot[k] += r["hist"][k][1]
        assert set(r["joint"]) == {"D0|F", "D0|E", "E|F"}
    assert tot["E"] < tot["D0"]  # estimating the burst helps
    est = ex.estimator("typed", "Z")
    det = add_noise(ex.compiled["Z"], ex.p).compile_detector_sampler(seed=11).sample(5000)
    est.decode_batch(det)
    assert (est.last_choice >= 0).mean() < 0.05  # rarely departs from D0 without a burst
    q = ex.quiet("Z", 2000)
    assert set(q["E"]) == set(ex.layouts)


def _misdecoded_single_faults(co):
    """Total probability of the single faults that matching on the burst-free model decodes wrongly."""
    import numpy as np
    import pymatching

    from breakwater_qec.open_model.noise import add_noise

    dem = add_noise(co, 1e-3).detector_error_model(decompose_errors=True, ignore_decomposition_failures=True)
    m = pymatching.Matching.from_detector_error_model(dem)
    wrong = 0.0
    for inst in dem.flattened():
        if inst.type != "error":
            continue
        dets = np.zeros(dem.num_detectors, np.uint8)
        obs = np.zeros(dem.num_observables, np.uint8)
        for t in inst.targets_copy():
            if t.is_relative_detector_id():
                dets[t.val] ^= 1
            elif t.is_logical_observable_id():
                obs[t.val] ^= 1
        if (m.decode(dets) != obs).any():
            wrong += inst.args_copy()[0]
    return wrong


@pytest.mark.parametrize("basis", ["Z", "X"])
def test_cnot_detectors_let_matching_correct_every_single_fault(basis):
    # A detector that compares a merge round with a preparation many rounds earlier makes single faults fire
    # three detectors. Matching then gets them wrong, and the CNOT fails about 2% of the time per basis at
    # p = 1e-3 with no burst, at every distance.
    co = compile_operation(o.cnot(3, pre=3, post=3), basis, **CNOT)
    assert _misdecoded_single_faults(co) == 0.0
