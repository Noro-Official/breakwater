"""The second merge, the erased-merge recovery and the pause-and-confirm controller."""

import numpy as np
import pytest

pytest.importorskip("stim")
pytest.importorskip("pymatching")

from breakwater_qec import operations as ops  # noqa: E402
from breakwater_qec.hold import policy as P  # noqa: E402
from breakwater_qec.hold.recover import erasure_test  # noqa: E402
from breakwater_qec.open_model.compile import compile_operation  # noqa: E402
from breakwater_qec.open_model.noise import Burst, add_noise  # noqa: E402


def distance(d, basis, link=True, **kw):
    op = ops.cnot(d, pre=d + 1, post=d, **kw)
    co = compile_operation(op, basis, prep=P.PREP, measure=P.MEASURE, link_merges=link)
    dem = add_noise(co, 1e-3).detector_error_model(decompose_errors=True)
    return co, len(dem.shortest_graphlike_error())


@pytest.mark.parametrize("basis", ["Z", "X"])
def test_second_merge_keeps_the_circuit_distance(basis):
    co, dist = distance(5, basis, gap=3, merge_again=3)
    assert dist == 5
    assert co.report["merge_links"] == 1
    assert len(co.observables) == 2
    if basis == "Z":  # the frame uses the second outcome, never the first
        assert "outcome_zz_again" in co.observables[1]


def test_short_second_merge_needs_the_link():
    """On its own, a second merge of 3 rounds protects the parity against only 2 report errors."""
    assert distance(5, "Z", link=False, gap=3, merge_again=3)[1] == 3


def test_second_merge_needs_a_gap_and_survives_json():
    with pytest.raises(ValueError, match="gap"):
        ops.cnot(3, gap=0, merge_again=2)
    op = ops.cnot(3, gap=2, merge_again=2)
    back = ops.Operation.from_json(op.to_json())
    assert [m.in_frame for m in back.merges] == [False, True, True]
    assert back.merges[1].rounds[1] == back.merges[2].rounds[0]


def test_erased_parity_comes_back_only_with_new_joint_rounds():
    r = {(x.way, x.rounds): x.rate for x in erasure_test(3, rounds=(4,), wait=6, shots=4000)}
    assert r[("wait", 6)] == pytest.approx(0.5, abs=0.04)
    assert max(r[(w, 4)] for w in ("hold", "again", "again, linked")) < 0.04


def test_phase_errors_can_outlast_the_relaxation():
    b = Burst(0, 0, 2, tau_rounds=5, duration_rounds=10, p_phase=0.1, tau_phase=1000)
    assert b.phase((0, 0), 1) == 0
    assert b.phase((0, 0), 40) == pytest.approx(np.exp(-38 / 1000))
    assert b.strength((0, 0), 0, 40) == 0
    assert Burst(0, 0, 2, tau_rounds=5).phase((0, 0), 4) == pytest.approx(np.exp(-2 / 5))


@pytest.fixture(scope="module")
def setup():
    return P.Setup(P.Plan(3, delay=12, pause=2), "Z", rates=(0.05,), pause_rate=0.2, quiet_shots=20000)


def test_branches_split_every_shot_once(setup):
    """On burst-free shots the chances of a policy's branches, each from its own circuit, add up to one."""
    names = {"count, pause, hold": 0, "evidence, separate, merge again": 0, "evidence, hold": 0}
    n = 20000
    for name, (_op, co) in setup.circuits.items():
        stats = setup.read(name, add_noise(co, 1e-3).compile_detector_sampler(seed=5).sample(n))
        for policy in names:
            names[policy] += setup.branch(policy, 0.05, name, stats).mean()
    assert all(v == pytest.approx(1, abs=0.02) for v in names.values()), names


def test_false_delays_stay_within_the_rate(setup):
    assert all(q["delayed"] <= 0.05 for q in setup.quiet.values())
    co = setup.circuits["pause"][1]
    stats = setup.read("pause", add_noise(co, 1e-3).compile_detector_sampler(seed=99).sample(20000))
    # fresh shots; 0.05 plus five standard errors of both samples
    assert setup.branch("evidence, hold", 0.05, "hold", stats).mean() < 0.061


def test_decisions_use_no_data_from_after_them(setup):
    for name, (op, co) in setup.circuits.items():
        coords = co.circuit.get_detector_coordinates()
        assert max(coords[i][2] for i in setup.prefix1[name].index) <= setup.plan.first_round
        assert (setup.first.follow(op, co).coords == setup.first.prefix.coords).all()
    assert setup.plan.first_round == 2 * 3 - 2


def test_evidence_sees_relaxation_and_ignores_phase_errors(setup):
    co = setup.circuits["pause"][1]
    read = lambda b: np.median(  # noqa: E731
        setup.read("pause", add_noise(co, 1e-3, b).compile_detector_sampler(seed=3).sample(2000))[2][
            "evidence"
        ]
    )
    y = 7 * 1.15 / 2
    quiet = read(None)
    assert read(P._burst(1.5, y, 2, 0.8, 30, 1.4)) > quiet + 5
    assert abs(read(P._burst(1.5, y, 2, 0.0, 30, 1.4, phase=0.2)) - quiet) < 0.5


def test_predicted_detector_rates_match_samples(setup):
    """The bank's weights come from predicted rates; they must agree with sampling the burst itself."""
    op, co = setup.circuits["go"]
    b = P._burst(1.5, 7 * 1.15 / 2, 1, 0.5, 30, 1.4)
    w = P.Watcher(op, co, setup.plan.first_round, 1e-3, [b], quiet_shots=100_000)
    use = w.prefix.index[w.prefix.parity]
    p0 = add_noise(co, 1e-3).compile_detector_sampler(seed=1).sample(100_000)[:, use].mean(0)
    p1 = add_noise(co, 1e-3, b).compile_detector_sampler(seed=2).sample(100_000)[:, use].mean(0)
    seen = p0 > 1e-3
    odds = np.exp(w.weights[0][seen]) * p0[seen] / (1 - p0[seen])
    assert np.abs(odds / (1 + odds) - p1[seen]).max() < 0.012


def test_study_reports_every_policy(setup):
    r = P.study(setup.plan, P.Population(), impacts=3, shots=64, setups={"Z": setup})
    s = P.summarise(r, reps=200)
    assert {"never", "always hold", "always merge again", "alert, evidence, pause, hold @0.05"} <= set(s)
    assert "hold benefit kept" in P.table(r)


def test_plan_refuses_a_delay_too_short_for_the_second_merge():
    with pytest.raises(ValueError, match="delay"):
        P.Plan(9, delay=12)


def test_controller_pauses_and_waits_for_bursts_only():
    c = P.Controller(P.Plan(3, delay=12, pause=2), rate=0.01, pause_rate=0.1, quiet_shots=20000)
    assert c.first_detectors[:, 2].max() <= c.plan.first_round < c.second_detectors[:, 2].max()

    def decide(burst, seed):
        det = add_noise(c.compiled, 1e-3, burst).compile_detector_sampler(seed=seed).sample(5000)
        one = c.first(det[:, c._first.prefix.index])
        two = c.second(det[:, c._second.prefix.index])
        return (one == "pause").mean(), ((one == "pause") & (two == "wait")).mean()

    paused, waited = decide(None, 11)
    assert paused < 0.12 and waited < 0.015
    paused, waited = decide(P._burst(1.5, 7 * 1.15 / 2, 1, 2.5, 30, 1.4), 12)
    assert paused > 0.6 and waited > 0.5
    n = len(c.first_detectors)
    assert list(c.first(np.zeros((1, n), bool), alert=True)) == ["pause"]
    with pytest.raises(ValueError, match="detection events per shot"):
        c.first(np.zeros((1, n + 1), bool))
    with pytest.raises(ValueError, match="needs at least 1000 gates"):
        c.recalibrate(np.zeros((50, n), bool), np.zeros((50, len(c.second_detectors)), bool))
