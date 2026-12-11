"""Tests of the pre-registered Lambda confirmation (no simulator, no network)."""

from __future__ import annotations

import hashlib
import json

import numpy as np
import pytest

from breakwater_qec.hold import confirm as hc

RULE = "hold_lower_ge_3_and_ratio_above_1"


@pytest.fixture
def ruled(monkeypatch):
    """The protocol with a chosen decision rule (the shipped file may still say PENDING)."""
    p = hc.protocol()
    p["analysis"]["decision_rule"] = RULE
    raw = json.dumps(p).encode()
    monkeypatch.setattr(hc, "protocol_bytes", lambda: raw)
    return p, raw


def _fetch(raw: bytes, status: str = "ahead", date: str = "2026-12-11T00:00:00Z"):
    def fetch(url: str) -> bytes:
        if url.startswith("https://raw.githubusercontent.com/"):
            return raw
        if "/compare/" in url:
            return json.dumps({"status": status}).encode()
        return json.dumps({"sha": "c" * 40, "commit": {"committer": {"date": date}}}).encode()

    return fetch


def test_protocol_is_well_formed():
    p = hc.protocol()
    assert p["circuit"]["distances"] == [9, 11, 13, 15, 17]
    assert set(p["selection"]["pools"]) == {"9", "11", "13", "15", "17"}
    seeds = [s["seed"] for v in p["selection"]["pools"].values() for s in v]
    seeds += [p["logical_sampling"]["trajectory_seed_base"], p["analysis"]["bootstrap_seed"]]
    assert len(set(seeds)) == len(seeds)
    assert hc.protocol_sha256() == hashlib.sha256(hc.protocol_bytes()).hexdigest()


def test_a_pending_rule_cannot_be_registered(monkeypatch):
    p = hc.protocol()
    p["analysis"]["decision_rule"] = "PENDING OWNER CHOICE"
    raw = json.dumps(p).encode()
    monkeypatch.setattr(hc, "protocol_bytes", lambda: raw)
    with pytest.raises(hc.NotRegistered, match="pending"):
        hc.check_registration("abc", fetch=_fetch(raw))


def test_registration_checks_bytes_and_main(ruled):
    _p, raw = ruled
    reg = hc.check_registration("abc", fetch=_fetch(raw))
    assert reg["committed_at"] == "2026-12-11T00:00:00Z"
    assert reg["protocol_sha256"] == hc.protocol_sha256()
    with pytest.raises(hc.NotRegistered, match="differs"):
        hc.check_registration("abc", fetch=_fetch(raw + b" "))
    with pytest.raises(hc.NotRegistered, match="not on main"):
        hc.check_registration("abc", fetch=_fetch(raw, status="diverged"))


def test_choose_matches_pooled_quantiles():
    rng = np.random.default_rng(1)
    logdose = {9: rng.normal(0, 1, 40), 11: rng.normal(0.2, 1, 40)}
    r = hc.choose(logdose, 8)
    for d in ("9", "11"):
        ch = r["per_distance"][d]["chosen_indices"]
        assert len(set(ch)) == 8
        assert np.allclose(r["per_distance"][d]["chosen_log10_peak_dose"], logdose[int(d)][ch])
    assert r["target_log10_peak_dose"] == sorted(r["target_log10_peak_dose"])


class FakeSim:
    """Doses from a seeded generator; failures fall with d only for the held schedule."""

    def __init__(self):
        self.calls = 0

    def pool(self, d, specs):
        xs = np.concatenate(
            [np.random.default_rng(s["seed"]).lognormal(0, 1, (s["events"], 5)) for s in specs]
        )
        return xs, "h"

    def models(self, d):
        return {(b, a): (b, a) for b in ("Z", "X") for a in ("base", "hold50")}

    def failures(self, model, x0, d, tau, q_phi, shots, seed):
        self.calls += 1
        rate = 0.002 if model[1] == "base" else 0.002 * 6.0 ** (-(d - 9) / 2)
        return int(np.random.default_rng(seed).binomial(shots, rate))

    def task_seed(self, *parts):
        return int.from_bytes(hashlib.sha256(repr(parts).encode()).digest()[:4], "little")


def _small(monkeypatch, ruled, distances=(9, 11, 13)):
    p, _ = ruled
    p["circuit"]["distances"] = list(distances)
    p["selection"]["pools"] = {str(d): [{"events": 12, "seed": 100 + d}] for d in distances}
    p["selection"]["events_per_distance"] = 4
    p["logical_sampling"]["shots_per_event_basis_action"] = {str(d): 3000 for d in distances}
    p["analysis"]["bootstrap_replicates"] = 500
    raw = json.dumps(p).encode()
    monkeypatch.setattr(hc, "protocol_bytes", lambda: raw)
    return {"commit": "c" * 40, "committed_at": "2000-01-01T00:00:00+00:00"}


def test_end_to_end_resumable_and_refusing(tmp_path, monkeypatch, ruled):
    reg = _small(monkeypatch, ruled)
    sim = FakeSim()
    hc.select(tmp_path, reg, sim)
    with pytest.raises(RuntimeError, match="refusing"):
        hc.select(tmp_path, reg, sim)
    st = hc.run(tmp_path, reg, sim, 9, 0, 2, max_minutes=-1)  # stops before the first impact
    assert st["rows"] == [] and not st["complete"]
    for d in (9, 11, 13):
        for k in range(2):
            assert hc.run(tmp_path, reg, sim, d, k, 2)["complete"]
    n = sim.calls
    hc.run(tmp_path, reg, sim, 9, 0, 2)  # finished shard: nothing re-sampled
    assert sim.calls == n
    r = hc.analyze(tmp_path)
    assert r["lambda"]["held"]["lambda"] > 3 > r["lambda"]["normal"]["lambda"]
    assert r["verdict"] == "CONFIRMED"
    with pytest.raises(RuntimeError, match="refusing"):
        hc.analyze(tmp_path)


def test_run_refuses_changed_doses_and_early_start(tmp_path, monkeypatch, ruled):
    reg = _small(monkeypatch, ruled)
    sim = FakeSim()
    hc.select(tmp_path, reg, sim)
    sel = json.loads((tmp_path / "selection.json").read_text())
    sel["per_distance"]["9"]["chosen_log10_peak_dose"][0] += 1e-6
    (tmp_path / "selection.json").write_text(json.dumps(sel))
    with pytest.raises(RuntimeError, match="doses"):
        hc.run(tmp_path, reg, sim, 9)
    with pytest.raises(hc.NotRegistered, match="before"):
        hc.run(tmp_path, reg | {"committed_at": "2999-01-01"}, sim, 11)


def test_decide_rules():
    lam = {
        "held": {"lambda": 6.0, "lambda_95pct": [3.5, 9.0]},
        "normal": {"lambda": 1.5, "lambda_95pct": [1.0, 2.5]},
        "held_over_normal": {"ratio": 4.0, "ratio_95pct": [1.8, 7.0]},
    }
    assert hc.decide("hold_lower_ge_3_and_ratio_above_1", lam) == "CONFIRMED"
    assert hc.decide("hold_lower_ge_3_and_normal_upper_lt_2", lam) == "NOT CONFIRMED"
    assert hc.decide("points_hold_ge_3_and_normal_lt_2", lam) == "CONFIRMED"
    with pytest.raises(ValueError):
        hc.decide("PENDING OWNER CHOICE", lam)


def test_timing_uses_no_study_seed():
    t = hc.timing(FakeSim(), 9, shots=100)
    assert t["distance"] == 9 and t["impact_minutes"] >= 0
    with pytest.raises(ValueError):
        hc.timing(FakeSim(), 9, seed=hc.protocol()["selection"]["pools"]["9"][0]["seed"])


def test_resume_mid_impact_gives_the_same_counts(tmp_path, monkeypatch, ruled):
    reg = _small(monkeypatch, ruled, distances=(9, 11))
    p = json.loads(hc.protocol_bytes())
    p["logical_sampling"]["chunk_shots"] = 1000  # 3 chunks per impact, basis and schedule
    raw = json.dumps(p).encode()
    monkeypatch.setattr(hc, "protocol_bytes", lambda: raw)
    whole, pieces = tmp_path / "whole", tmp_path / "pieces"
    for out in (whole, pieces):
        hc.select(out, reg, FakeSim())
    ref = hc.run(whole, reg, FakeSim(), 9)

    clock = [0.0]

    class SlowSim(FakeSim):
        def failures(self, *a):
            clock[0] += 60  # one minute per chunk
            return super().failures(*a)

    monkeypatch.setattr(hc.time, "time", lambda: clock[0])
    runs = 0
    while True:
        runs += 1
        clock[0] = 0.0
        st = hc.run(pieces, reg, SlowSim(), 9, max_minutes=4.5)  # stops mid-impact
        if st["complete"]:
            break
    assert runs > 4
    assert st["rows"] == ref["rows"] and st["partial"] is None
