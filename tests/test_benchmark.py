import pytest

pytest.importorskip("stim")


def corner_policy(op, budget):
    """Protect the budget's worth of protectable ancillas with the smallest ids (a deliberately naive policy)."""
    return sorted(op.protectable)[:budget]


def test_benchmark_quick(tmp_path, monkeypatch):
    from breakwater_qec.open_model import benchmark

    monkeypatch.setitem(
        benchmark.TIERS, "quick", {"d": 3, "w": 1, "events": 4, "shots": 64, "quiet_shots": 2000}
    )
    r = benchmark.run("tests.test_benchmark:corner_policy", tmp_path, "quick", "dev", ["cnot_central"])
    s = r["scenarios"]["cnot_central"]["score"]
    assert set(s) == {"submission", "typed", "shallow", "submission_minus_typed"}
    assert "| tests.test_benchmark:corner_policy |" in benchmark.table([tmp_path])


def test_budget_enforced(tmp_path, monkeypatch):
    from breakwater_qec.open_model import benchmark

    monkeypatch.setitem(
        benchmark.TIERS, "quick", {"d": 3, "w": 1, "events": 1, "shots": 16, "quiet_shots": 100}
    )
    monkeypatch.setattr(benchmark, "load_policy", lambda spec: lambda op, b: op.protectable)
    with pytest.raises(ValueError):
        benchmark.run("x:y", tmp_path, "quick", "dev", ["cnot_central"])


def test_validate_and_leaderboard(tmp_path, monkeypatch):
    import json

    from breakwater_qec.open_model import benchmark

    monkeypatch.setitem(
        benchmark.TIERS, "quick", {"d": 3, "w": 1, "events": 4, "shots": 64, "quiet_shots": 2000}
    )
    run = tmp_path / "r1"
    benchmark.run("builtin:shallow", run, "quick", "dev", ["cnot_central"])
    v = benchmark.validate(run)
    assert v["valid"] and not v["complete"] and v["track"] == "layout"
    b = json.loads((run / "bench.json").read_text())
    assert b["source_sha256"] and b["scenarios"]["cnot_central"]["layout"]
    b["scenarios"]["cnot_central"]["per_event"]["submission"][0] += 0.25
    (run / "bench.json").write_text(json.dumps(b))
    assert not benchmark.validate(run)["valid"]
    board = benchmark.leaderboard([run])
    assert "Not ranked: r1 (invalid)" in board


def test_decoder_track(tmp_path, monkeypatch):
    from breakwater_qec.open_model import benchmark

    monkeypatch.setitem(
        benchmark.TIERS, "quick", {"d": 3, "w": 1, "events": 3, "shots": 200, "quiet_shots": 2000}
    )
    r = benchmark.run_decoder("builtin:D0", tmp_path, "quick", "dev", ["cnot_central"])
    s = r["scenarios"]["cnot_central"]["score"]
    # D0 scored against itself closes nothing; with 3 events the gap may be unresolved, never a clamped ratio
    assert s["gap_closed"] is None or abs(s["gap_closed"]) < 1e-12
    assert benchmark.validate(tmp_path)["valid"] and benchmark.validate(tmp_path)["track"] == "decoder"


def test_unresolved_instead_of_clamped():
    import numpy as np

    from breakwater_qec.open_model import benchmark

    z = np.zeros(20)
    fails = {"none": z + 0.01, "typed": z + 0.01, "shallow": z + 0.01, "submission": z + 0.005}
    s = benchmark.score(fails, quiet=0.01)  # no burst excess at all
    assert s["submission"]["resolved"] is False and s["submission"]["removed"] is None
    fails["none"] = z + 0.05
    s = benchmark.score(fails, quiet=0.01)
    assert s["submission"]["resolved"] and abs(s["submission"]["removed"] - (0.045 / 0.04)) < 1e-12
    d = benchmark.decoder_score({"D0": z + 0.02, "F": z + 0.02, "submission": z + 0.01})
    assert d["gap_closed"] is None and d["resolved"] is False


def test_validator_and_leaderboard_recompute_everything(tmp_path, monkeypatch):
    import json

    from breakwater_qec.open_model import benchmark

    monkeypatch.setitem(
        benchmark.TIERS, "quick", {"d": 3, "w": 1, "events": 4, "shots": 64, "quiet_shots": 2000}
    )
    run = tmp_path / "r"
    benchmark.run("builtin:typed", run, "quick", "dev", ["cnot_central"])
    assert benchmark.validate(run)["valid"]
    b = json.loads((run / "bench.json").read_text())
    for tamper in ("interval", "budget", "events", "headline"):
        t = json.loads(json.dumps(b))
        sc = t["scenarios"]["cnot_central"]
        if tamper == "interval":
            sc["score"]["typed"]["hi"] = 0.99
        elif tamper == "budget":
            sc["budget"] += 1
        elif tamper == "events":
            for k in sc["per_event"]:
                sc["per_event"][k] = sc["per_event"][k][:-1]
        else:
            t["headline"] = {"submission": 123.0}
        (run / "bench.json").write_text(json.dumps(t))
        v = benchmark.validate(run)
        if tamper == "headline":
            assert v["valid"] and v["headline"]["submission"] != 123.0  # stored headline ignored
        else:
            assert not v["valid"], tamper
