import json
import runpy
from dataclasses import replace
from pathlib import Path

import pytest

import breakwater_qec as bw
from breakwater_qec.joint import Budget, Outcome, Policy, Scenario

demo = runpy.run_path(str(Path(__file__).resolve().parents[1] / "examples" / "09_joint.py"))
base = Policy("a")
row = Outcome("a", "s", 0.01, 0.1, "fixture", 0.01, 0.2, 0.02, 0.2)


def search(policies=(base,), rows=(row,), **kwargs):
    return bw.optimize_joint(
        workload="fixture",
        policies=policies,
        scenarios=[Scenario("s", 0.1)],
        outcomes=rows,
        constraints=Budget(1, 0.03, 1, 1),
        target_failure=0.04,
        **kwargs,
    )


def test_bounds_cost_and_bundle(tmp_path):
    result = search()
    assert result.best.risk == pytest.approx(0.038)
    assert result.best.overhead == pytest.approx(0.029)
    result.save(tmp_path / "result.json")
    assert json.loads((tmp_path / "result.json").read_text())["outcomes"][0]["source"] == "fixture"
    assert search(mode="estimate").best.risk == pytest.approx(0.019)
    assert search(rows=[replace(row, burst_upper=0.3)]).best is None


@pytest.mark.parametrize(
    "change",
    [
        dict(latency=2),
        dict(extra_qubits=2),
        dict(protected=(1, 2)),
        dict(schedule_input="future"),
        dict(decoder_input="oracle"),
        dict(schedule_input="sensor"),
    ],
)
def test_resources_and_information(change):
    assert "a" in search([replace(base, **change)]).excluded


def test_missing_and_over_budget():
    for rows in [[], [replace(row, quiet_upper=None)], [replace(row, quiet_overhead=0.04)]]:
        assert search(rows=rows).best is None
        assert "a" in search(rows=rows).excluded


def test_malformed():
    for call in [
        lambda: search(rows=[row, row]),
        lambda: search(rows=[replace(row, policy="other")]),
        lambda: replace(row, quiet=float("nan")),
        lambda: replace(row, burst_upper=0.01),
        lambda: Scenario("s", 1.2),
        lambda: Policy("a", (0, 0)),
        lambda: search(mode="unknown"),
    ]:
        with pytest.raises(ValueError):
            call()


def test_frontier_and_objective():
    policies = [base, Policy("b", (1,)), Policy("c", (2,))]
    rows = [row, replace(row, policy="b", burst_upper=0.1), replace(row, policy="c", burst_upper=0.3)]
    result = search(policies, rows)
    assert result.best.policy == base
    assert {s.policy.name for s in result.frontier} == {"a", "b"}


def test_no_scenario_specific_switching():
    policies = [base, Policy("b"), Policy("c")]
    rows = [
        row,
        replace(row, policy="b", burst_upper=0.9),
        replace(row, scenario="t", burst_upper=0.9),
        replace(row, scenario="t", policy="b"),
        replace(row, policy="c"),
    ]
    result = bw.optimize_joint(
        workload="fixture",
        policies=policies,
        scenarios=[Scenario("s", 0.1), Scenario("t", 0.1)],
        outcomes=rows,
        constraints=Budget(1, 0.03, 1),
        target_failure=0.04,
    )
    assert result.best is None
    assert result.excluded == {"c": "missing scenario t"}


def test_joint_enumeration():
    result = demo["synthetic"]()
    assert len(result.scores) == 40
    assert len(result.best.policy.protected) == 1
    assert result.best.policy.decoder == "flagged"
    assert result.best.risk == pytest.approx(5.913057e-5)
    assert (
        len(result.restrict([p.name for p in result.policies if p.sensor == "none"]).best.policy.protected)
        == 2
    )
    assert (
        result.restrict([p.name for p in result.policies if p.decoder == "majority"]).best.policy.schedule
        == "defer"
    )
    assert result.restrict([p.name for p in result.policies], constraints=Budget(0, 0.008, 1, 0)).best is None


def test_pacer_replay():
    result = demo["pacer"]()
    assert result.mode == "estimate"
    assert result.best.policy.name == "hold50"
    assert result.best.risk == pytest.approx(0.98 * 512 / 4000000 + 0.02 * 1830 / 640000)
    assert result.restrict(["standard", "hold50"], constraints=Budget(0, 0.02, 0)).best is None
